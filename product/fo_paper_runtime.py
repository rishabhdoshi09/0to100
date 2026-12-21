"""Durable paper-cycle orchestration for NSE long-premium option candidates."""
from __future__ import annotations

import os

from pathlib import Path

from contextlib import ExitStack
from dataclasses import fields
from datetime import datetime, timedelta
from math import isfinite
from typing import Any, Callable, Mapping

from data.nfo_market import (
    LIVE_QUOTE_MAX_SKEW_SECONDS,
    option_quote_implied_iv_pct,
    quote_provenance,
    quote_timestamp_skew_seconds,
    quote_to_option_paper_mark,
    read_market_quotes,
    read_nfo_quotes,
    read_option_intraday_bars,
)
from product.fo_paper import (
    expired_unsettled_positions,
    ENTRY_MINUTE_AMBIGUOUS,
    ENTRY_MINUTE_CLEAR,
    ENTRY_MINUTE_EVIDENCE_OK,
    ENTRY_MINUTE_FULLY_OBSERVED,
    ENTRY_MINUTE_PENDING,
    ENTRY_MINUTE_UNAVAILABLE,
    FoPaperBook,
    FoPaperPosition,
)
from product.fo_paper_store import FoPaperStore
from product.fno_evidence import fno_context_key, record_fno_settlement
from product.fno_contract_evidence import (
    classify_contract_outcome,
    contract_context_key,
    contract_context_modifiers,
    contract_selection_context,
    record_contract_settlement,
)


DEFAULT_FO_PAPER_CAPITAL = 100_000.0


def account_paper_capital() -> float:
    """The account capital the F&O paper book sizes on (settings.trading_capital).

    Owner 2026-12-03: every paper test runs on one account capital (Rs 1 crore).
    The F&O book used a hard-coded Rs 1 lakh while the shared 5% ceiling already
    read settings.trading_capital, so the two disagreed. An unreadable or
    non-positive setting falls back to DEFAULT_FO_PAPER_CAPITAL.
    """
    try:
        from config import settings
        value = float(settings.trading_capital)
    except Exception:
        return DEFAULT_FO_PAPER_CAPITAL
    return value if isfinite(value) and value > 0 else DEFAULT_FO_PAPER_CAPITAL


def _restore_position(payload: Mapping[str, Any]) -> FoPaperPosition | None:
    allowed = {field.name for field in fields(FoPaperPosition)}
    kwargs = {key: payload[key] for key in allowed if key in payload}
    try:
        pos = FoPaperPosition(**kwargs)
        integer_fields = (pos.lot_size, pos.lots, pos.quantity, pos.max_holding_sessions)
        numerical_fields = (
            pos.entry_price, pos.stop_price, pos.target_price,
            pos.risk_amount, pos.premium_loss_exposure,
        )
        if (
            not isinstance(pos.trade_id, str) or not pos.trade_id
            or not isinstance(pos.underlying, str) or not pos.underlying
            or not isinstance(pos.option_symbol, str) or not pos.option_symbol
            or pos.option_type not in {"CE", "PE"}
            or any(type(value) is not int or value <= 0 for value in integer_fields)
            or pos.quantity != pos.lots * pos.lot_size
            or any(
                type(value) not in (int, float) or not isfinite(value)
                for value in numerical_fields
            )
            or not 0 < pos.stop_price < pos.entry_price < pos.target_price
            or pos.risk_amount < 0
            or pos.premium_loss_exposure < 0
        ):
            return None
        return pos
    except (TypeError, ValueError, OverflowError):
        return None


def _opened_at_datetime(opened_at: str, now_ist: datetime) -> datetime | None:
    try:
        opened = datetime.fromisoformat(str(opened_at))
    except (TypeError, ValueError):
        return None
    if opened.tzinfo is None and now_ist.tzinfo is not None:
        opened = opened.replace(tzinfo=now_ist.tzinfo)
    if opened.tzinfo is not None and now_ist.tzinfo is not None:
        opened = opened.astimezone(now_ist.tzinfo)
    return opened


def _post_entry_intraday_start(opened_at: str, now_ist: datetime) -> datetime | None:
    """First full minute that cannot contain time before the paper entry."""
    opened = _opened_at_datetime(opened_at, now_ist)
    if opened is None:
        return None
    start = opened.replace(second=0, microsecond=0)
    if opened.second or opened.microsecond:
        start += timedelta(minutes=1)
    return start if start < now_ist else None


def _audit_entry_minute(pos: FoPaperPosition, *, client, now_ist: datetime) -> str:
    """Prove whether the excluded partial entry minute could hide an exit.

    We never replay a partial minute because its extrema include time before the
    paper entry. Instead, its full range is used only as a proof test:
    - no stop/target touch anywhere => the post-entry slice also could not touch;
    - any boundary touch => timing is unknowable, so the outcome stays research-only;
    - an exact minute-boundary entry is fully observable and may be replayed.
    """
    current = str(pos.entry_minute_status or ENTRY_MINUTE_PENDING).upper()
    if current in ENTRY_MINUTE_EVIDENCE_OK or current == ENTRY_MINUTE_AMBIGUOUS:
        return current

    opened = _opened_at_datetime(pos.opened_at, now_ist)
    token = int(pos.instrument_token or 0)
    if opened is None or token <= 0:
        return ENTRY_MINUTE_UNAVAILABLE

    minute_start = opened.replace(second=0, microsecond=0)
    minute_end = minute_start + timedelta(minutes=1)
    if now_ist < minute_end:
        return ENTRY_MINUTE_PENDING

    try:
        bars = read_option_intraday_bars(
            token,
            from_dt=minute_start,
            to_dt=minute_end - timedelta(seconds=1),
            client=client,
            interval="minute",
        )
    except Exception:
        return ENTRY_MINUTE_UNAVAILABLE
    if not bars:
        return ENTRY_MINUTE_UNAVAILABLE

    # If the paper fill occurred exactly on the minute boundary, this entire
    # minute is post-entry and chronological replay can observe it directly.
    if opened.second == 0 and opened.microsecond == 0:
        return ENTRY_MINUTE_FULLY_OBSERVED

    bar = bars[0]
    close = float(bar.get("close") or 0.0)
    high = float(bar.get("high") or close)
    low = float(bar.get("low") or close)
    if close <= 0 or high <= 0 or low <= 0:
        return ENTRY_MINUTE_UNAVAILABLE
    if low <= float(pos.stop_price) or high >= float(pos.target_price):
        return ENTRY_MINUTE_AMBIGUOUS
    return ENTRY_MINUTE_CLEAR


def _intraday_replay_start(pos: FoPaperPosition, now_ist: datetime) -> datetime | None:
    """Where the minute-bar replay must start so that no observed-market interval is skipped.

    New position: the first full minute after entry. Overnight position: today's open, unless the position's last
    observation is from an earlier session (an outage): then the replay resumes from that observation, so the rest of
    that session and any fully missed session are settled from their real bars (22 Dec 2026: it used to restart at
    today's open; GMRAIRPORT 93PE crossed its stop at 13:55 on 21 Dec while the desk was down and would have been
    judged on 22 Dec quotes only). A position saved before ``last_observed_at`` existed resumes from the start of its
    last marked session: bars it already survived cannot settle it, so replaying them again is harmless."""
    today = now_ist.date().isoformat()
    if str(pos.opened_at)[:10] == today:
        return _post_entry_intraday_start(pos.opened_at, now_ist)
    session_open = now_ist.replace(hour=9, minute=15, second=0, microsecond=0)
    start = session_open
    last = _opened_at_datetime(pos.last_observed_at, now_ist) if pos.last_observed_at else None
    if last is not None and last.date().isoformat() < today:
        start = last.replace(second=0, microsecond=0) + timedelta(minutes=1)
    elif not pos.last_observed_at and pos.last_mark_session and pos.last_mark_session < today:
        if pos.last_mark_session == str(pos.opened_at)[:10]:
            start = _post_entry_intraday_start(pos.opened_at, now_ist) or session_open
        else:
            try:
                day = datetime.fromisoformat(pos.last_mark_session)
                start = now_ist.replace(year=day.year, month=day.month, day=day.day, hour=9, minute=15, second=0, microsecond=0)
            except ValueError:
                start = session_open
    return start if start < now_ist else None


def _bar_day(bar: Mapping[str, Any], now_ist: datetime) -> str:
    return str(bar.get("timestamp") or now_ist.isoformat())[:10]


FNO_ENTRY_START_HOUR = 9
FNO_ENTRY_START_MINUTE = 30
FNO_EOD_EXIT_HOUR = 15
FNO_EOD_EXIT_MINUTE = 30
FNO_MARKET_CLOSE_HOUR = 15
FNO_MARKET_CLOSE_MINUTE = 40
IV_CRUSH_RATIO = 0.75


def _eod_exit_due(now_ist: datetime) -> bool:
    return (now_ist.hour, now_ist.minute) >= (FNO_EOD_EXIT_HOUR, FNO_EOD_EXIT_MINUTE)


def _market_closed(now_ist: datetime) -> bool:
    return (now_ist.hour, now_ist.minute) >= (
        FNO_MARKET_CLOSE_HOUR,
        FNO_MARKET_CLOSE_MINUTE,
    )


def _historical_bar_reaches_eod(raw_timestamp: str, now_ist: datetime) -> bool:
    try:
        stamp = datetime.fromisoformat(str(raw_timestamp or ""))
    except ValueError:
        return False
    if stamp.tzinfo is None and now_ist.tzinfo is not None:
        stamp = stamp.replace(tzinfo=now_ist.tzinfo)
    elif stamp.tzinfo is not None and now_ist.tzinfo is not None:
        stamp = stamp.astimezone(now_ist.tzinfo)
    return (
        stamp.date() == now_ist.date()
        and (stamp.hour, stamp.minute) >= (FNO_EOD_EXIT_HOUR, FNO_EOD_EXIT_MINUTE)
    )


def _iv_crush_state(
    *,
    pos: FoPaperPosition,
    option_quote: Mapping[str, Any] | None,
    underlying_quote: Mapping[str, Any] | None,
    now_ist: datetime,
) -> tuple[bool, str, float | None]:
    """Current-quote IV-crush guard; never infers from stale or incoherent data."""
    if (
        pos.entry_iv_pct <= 0
        or pos.strike <= 0
        or not pos.expiry
        or not isinstance(option_quote, Mapping)
        or not isinstance(underlying_quote, Mapping)
    ):
        return False, "IV_CRUSH_PROVENANCE_UNAVAILABLE", None
    as_of = now_ist.date()
    option_state = quote_provenance(option_quote, as_of=as_of, now=now_ist)
    underlying_state = quote_provenance(underlying_quote, as_of=as_of, now=now_ist)
    if not option_state.get("ok") or not underlying_state.get("ok"):
        return False, "IV_CRUSH_QUOTE_UNTRUSTED", None
    skew = quote_timestamp_skew_seconds(option_quote, underlying_quote)
    if skew is None or skew > LIVE_QUOTE_MAX_SKEW_SECONDS:
        return False, "IV_CRUSH_QUOTE_SKEW_TOO_WIDE", None
    spot = float(underlying_quote.get("last_price") or 0.0)
    if spot <= 0:
        return False, "IV_CRUSH_SPOT_UNAVAILABLE", None
    current_iv = option_quote_implied_iv_pct(
        option_quote,
        spot=spot,
        strike=pos.strike,
        expiry=pos.expiry,
        as_of=as_of,
        option_type=pos.option_type,
    )
    if current_iv <= 0:
        return False, "IV_CRUSH_CURRENT_IV_UNAVAILABLE", None
    mark = quote_to_option_paper_mark(option_quote)
    last = float(mark.get("last_price") or mark.get("close") or 0.0)
    triggered = (
        current_iv <= pos.entry_iv_pct * IV_CRUSH_RATIO
        and last > 0
        and last < pos.entry_price
    )
    return triggered, "IV_CRUSH_TRIGGERED" if triggered else "IV_CRUSH_CLEAR", current_iv


def fno_paper_underlyings() -> frozenset[str] | None:
    """Underlyings the F&O paper book may trade (QT_FNO_PAPER_UNDERLYINGS). Default: Nifty and Bank Nifty.

    Stock F&O is analysis only in this release; "*" lifts the restriction (None = every underlying).
    """
    raw = os.environ.get("QT_FNO_PAPER_UNDERLYINGS", "NIFTY,BANKNIFTY").strip()
    if raw == "*":
        return None
    return frozenset(x.strip().upper() for x in raw.split(",") if x.strip())


def fno_paper_underlying_allowed(underlying: str) -> bool:
    allowed = fno_paper_underlyings()
    return allowed is None or str(underlying or "").upper() in allowed


def _reserve_exploration_slot(day: str, key: str) -> bool:
    """One slot of the shared daily exploration cap; False when the cap is reached or cannot be recorded."""
    from product.paper_autopilot import _exploration_taken, _record_exploration, exploration_max_per_day

    if len(_exploration_taken(day)) >= exploration_max_per_day():
        return False
    return _record_exploration(day, key)


def _candidate_rows(directional: Mapping[str, Any]) -> list[dict[str, Any]]:
    from product.fno_ranking import rank_fno_candidates

    rows = [
        dict(row)
        for row in list(directional.get("candidates") or [])
        if isinstance(row, Mapping)
    ]
    return rank_fno_candidates(rows)


def run_fo_paper_cycle(
    directional: Mapping[str, Any],
    *,
    client,
    now_ist: datetime,
    allow_new_entries: bool,
    store: FoPaperStore | None = None,
    capital: float = 100_000.0,
    cost_model: Callable[[float, float, int], float] | None = None,
    cost_model_name: str = "",
) -> dict[str, Any]:
    """Settle existing paper options, then open fresh eligible paper candidates.

    The whole read → modify → commit of the F&O book runs under ONE
    cross-process cycle lock, management-only cycles included: two lanes
    (FNO_REFRESH, DATA_PREPARE) could otherwise each load the book and the
    staler commit would erase the other's position from exposure and exit
    supervision (broker audit QT-B04). Lock order: this lock, then the account
    lock (entries); no equity path takes this one. Not re-entrant.
    """
    import fcntl

    owned_store = store is None
    store = store or FoPaperStore()
    lock_path = Path(store.path).with_name(Path(store.path).name + ".cycle.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            return _run_fo_paper_cycle_locked(
                directional, client=client, now_ist=now_ist, allow_new_entries=allow_new_entries,
                store=store, owned_store=owned_store, capital=capital, cost_model=cost_model,
                cost_model_name=cost_model_name)
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def _run_fo_paper_cycle_locked(
    directional: Mapping[str, Any],
    *,
    client,
    now_ist: datetime,
    allow_new_entries: bool,
    store: FoPaperStore,
    owned_store: bool,
    capital: float = 100_000.0,
    cost_model: Callable[[float, float, int], float] | None = None,
    cost_model_name: str = "",
) -> dict[str, Any]:
    account_lock = ExitStack()
    try:
        session = now_ist.date().isoformat()
        premium_ledger_error = ""
        try:
            premium_deployed_today = store.premium_deployed_on_session(session)
        except (ValueError, TypeError, OverflowError) as exc:
            # A damaged settled-trade journal must stop NEW spending, but
            # existing option positions still need stop/target supervision.
            premium_ledger_error = str(exc)[:240]
            premium_deployed_today = 0.0
        allow_new_entries = bool(allow_new_entries and not premium_ledger_error)
        data_gate_reason = ""
        if allow_new_entries:
            # Missing/stale/unknown/provisional prices block NEW option entries; existing positions are still settled.
            from product.paper_autopilot import previous_close_gate
            _gate = previous_close_gate(directional)
            if not _gate["entries_allowed"]:
                allow_new_entries, data_gate_reason = False, _gate["reason"]
        book = FoPaperBook(
            capital=capital,
            risk_per_trade_pct=0.01,
            max_loss_per_trade_pct=0.01,
            max_premium_pct=0.10,
            max_daily_premium_pct=0.10,
            premium_deployed_today=premium_deployed_today,
            max_positions=5,
            max_total_risk_pct=0.05,
            slippage_bps=5.0,
            cost_model=cost_model,
            cost_model_name=cost_model_name,
        )
        # Closed-trade P&L is durable and must survive process restarts; otherwise
        # every cycle silently sizes from the original capital again.
        book.realized_pnl = float(store.realized_pnl())
        for raw in store.load_positions():
            pos = _restore_position(raw)
            if pos is None or not pos.trade_id or not pos.option_symbol or not pos.underlying:
                raise ValueError("F&O paper position could not be restored safely")
            if pos.option_symbol in book.open:
                raise ValueError("duplicate F&O option identity in persisted paper positions")
            book.open[pos.option_symbol] = pos

        settled_rows: list[dict[str, Any]] = []
        settled_underlyings: set[str] = set()
        evolution_contract_shadow_graded: list[dict[str, Any]] = []

        intraday_marks_used = 0
        intraday_marks_fallback = 0
        intraday_bars_replayed = 0
        overnight_intraday_marks_used = 0
        overnight_intraday_marks_fallback = 0
        overnight_intraday_bars_replayed = 0
        entry_minute_clear = 0
        entry_minute_ambiguous = 0
        entry_minute_unavailable = 0
        entry_minute_pending = 0
        partial_exit_interval_holdouts = 0
        iv_crush_evaluated = 0
        iv_crush_triggered = 0
        iv_crush_unavailable = 0
        eod_exit_due = _eod_exit_due(now_ist)
        raw_quotes: Mapping[str, Any] = {}
        # Contract Challenger grading is deliberately deferred until the
        # non-entry/EOD side of the cycle so research never delays the
        # execution-critical window. Each shadow is resolved from its own
        # post-freeze option bars; failures are isolated and leave it pending.
        if eod_exit_due:
            try:
                from product.evolution.grading import grade_pending_contract_decisions

                evolution_contract_shadow_graded = grade_pending_contract_decisions(
                    client=client,
                    now_ist=now_ist,
                    limit=24,
                )
            except Exception:
                evolution_contract_shadow_graded = []
        if book.open:
            raw_quotes = read_nfo_quotes(list(book.open), client=client)
            underlying_quotes = read_market_quotes(
                sorted({f"NSE:{pos.underlying}" for pos in book.open.values()}),
                client=client,
            )
            iv_crush_symbols: set[str] = set()
            greek_marks: dict[str, dict[str, Any]] = {}
            for symbol, pos in list(book.open.items()):
                triggered, iv_reason, current_iv = _iv_crush_state(
                    pos=pos,
                    option_quote=raw_quotes.get(symbol),
                    underlying_quote=underlying_quotes.get(f"NSE:{pos.underlying}"),
                    now_ist=now_ist,
                )
                if current_iv is None:
                    iv_crush_unavailable += 1
                else:
                    iv_crush_evaluated += 1
                    greek_marks[pos.trade_id] = {
                        "spot": float((underlying_quotes.get(f"NSE:{pos.underlying}") or {}).get("last_price") or 0.0),
                        "iv_pct": float(current_iv), "at": now_ist.isoformat(),
                    }
                if triggered:
                    iv_crush_triggered += 1
                    iv_crush_symbols.add(symbol)
            if greek_marks:
                from product.book_risk import record_marks
                record_marks(greek_marks)             # display only: the desk's Greeks panel
            marks: dict[str, dict[str, float]] = {}
            settled = []
            for symbol, pos in list(book.open.items()):
                pos.entry_minute_status = _audit_entry_minute(
                    pos,
                    client=client,
                    now_ist=now_ist,
                )
                if pos.entry_minute_status in ENTRY_MINUTE_EVIDENCE_OK:
                    entry_minute_clear += 1
                elif pos.entry_minute_status == ENTRY_MINUTE_AMBIGUOUS:
                    entry_minute_ambiguous += 1
                elif pos.entry_minute_status == ENTRY_MINUTE_UNAVAILABLE:
                    entry_minute_unavailable += 1
                else:
                    entry_minute_pending += 1

                quote = raw_quotes.get(symbol)
                if not isinstance(quote, Mapping):
                    continue
                mark = quote_to_option_paper_mark(quote)
                last = float(mark.get("last_price") or mark.get("close") or 0.0)
                same_day = str(pos.opened_at)[:10] == session
                bars: list[dict[str, Any]] = []
                start_at = _intraday_replay_start(pos, now_ist)
                if int(pos.instrument_token or 0) > 0 and start_at is not None:
                    try:
                        bars = read_option_intraday_bars(
                            int(pos.instrument_token),
                            from_dt=start_at,
                            to_dt=now_ist,
                            client=client,
                            interval="minute",
                        )
                    except Exception:
                        bars = []

                if bars:
                    if same_day:
                        intraday_marks_used += 1
                    else:
                        overnight_intraday_marks_used += 1
                    today = session
                    for bi, bar in enumerate(bars):
                        if symbol not in book.open:
                            break
                        bar_day = _bar_day(bar, now_ist)
                        past = bar_day < today
                        # A past session is replayed as it happened: its first bar ages the position one exchange
                        # session (MAX_HOLD can fire there) and its last bar is that session's close (an EOD-policy
                        # position exits there). Today's bars keep the live rule: only the live mark ages it.
                        session_close = past and (bi + 1 == len(bars) or _bar_day(bars[bi + 1], now_ist) != bar_day)
                        replay = {
                            "open": float(bar.get("open") or bar.get("close") or 0.0),
                            "high": float(bar.get("high") or bar.get("close") or 0.0),
                            "low": float(bar.get("low") or bar.get("close") or 0.0),
                            "close": float(bar.get("close") or 0.0),
                            "last_price": float(bar.get("close") or 0.0),
                            # Never use today's current bid for a historical
                            # minute exit. STOP/TARGET/GAP fills come from the bar.
                            "bid": 0.0,
                        }
                        # Same-day replay begins at the first complete minute
                        # that cannot contain pre-entry time. Its observed open is
                        # therefore genuine post-entry evidence; preserve it so
                        # gap-through-stop/target fills are not fabricated away.
                        bar_session = str(bar.get("timestamp") or now_ist.isoformat())
                        bar_settled = book.mark(
                            {symbol: replay},
                            session=bar_session,
                            advance_session=past and bar_day != pos.last_mark_session,
                            force_eod=(
                                str(pos.exit_policy or "").upper() == "EOD"
                                and (_historical_bar_reaches_eod(bar_session, now_ist) or session_close)
                            ),
                            # No per-bar historical underlying spot is fetched
                            # here (same limitation the STOP/TARGET bar fills
                            # already have); the current underlying quote is
                            # the best honest evidence available for a bar
                            # replay settlement, never fabricated further.
                            underlying_quotes=underlying_quotes,
                        )
                        if same_day:
                            intraday_bars_replayed += 1
                        else:
                            overnight_intraday_bars_replayed += 1
                        if symbol in book.open:
                            book.open[symbol].last_observed_at = bar_session
                        if bar_settled:
                            for trade in bar_settled:
                                trade.monitoring_gap_reconciled = bool(past)
                            settled.extend(bar_settled)
                            break
                    if symbol in book.open:
                        book.open[symbol].monitoring_gap_unresolved = False

                    # Replay reconstructed historical path first. Only the live
                    # partial interval advances holding-session age / MAX_HOLD.
                    if symbol in book.open and last > 0:
                        ltp_mark = {
                            "open": last,
                            "high": last,
                            "low": last,
                            "close": last,
                            "last_price": last,
                            "bid": float(mark.get("bid") or 0.0),
                        }
                        settled.extend(
                            book.mark(
                                {symbol: ltp_mark},
                                session=now_ist.isoformat(),
                                advance_session=True,
                                observation_complete=False,
                                force_eod=eod_exit_due,
                                iv_crush_symbols=iv_crush_symbols,
                                underlying_quotes=underlying_quotes,
                            )
                        )
                    continue

                last_seen = pos.last_observed_at[:10] if pos.last_observed_at else pos.last_mark_session
                if last_seen and last_seen < session:
                    # A past-session interval could not be replayed (no minute history): today's quote cannot tell
                    # whether a stop or target was hit while QuantTerm was down. Keep the position, flag it, and keep
                    # any exit out of evidence until a later replay resolves it.
                    pos.monitoring_gap_unresolved = True
                if same_day:
                    # Full-day OHLC contains time before entry, so missing minute
                    # history must fail closed to current LTP only.
                    mark["open"] = last
                    mark["high"] = last
                    mark["low"] = last
                    mark["close"] = last
                    intraday_marks_fallback += 1
                else:
                    # The position existed from session open, so today's full-day
                    # range is valid evidence. Without ordered minute history we
                    # retain the conservative aggregated STOP-first semantics.
                    overnight_intraday_marks_fallback += 1
                marks[symbol] = mark

            if marks:
                settled.extend(
                    book.mark(
                        marks,
                        session=now_ist.isoformat(),
                        observation_complete=False,
                        force_eod=eod_exit_due,
                        iv_crush_symbols=iv_crush_symbols,
                        underlying_quotes=underlying_quotes,
                    )
                )
            for symbol, pos in book.open.items():
                if symbol in raw_quotes:
                    pos.last_observed_at = now_ist.isoformat()
            for trade in settled:
                settled_underlyings.add(trade.underlying)
                row = trade.as_dict()
                row["production_evidence_eligible"] = bool(
                    book.fully_costed and trade.path_observation_complete
                )
                if trade.monitoring_gap_unresolved:
                    row["production_evidence_eligible"] = False
                    row["evidence_exclusion_reason"] = "MONITORING_GAP_UNRESOLVED"
                elif not book.fully_costed:
                    row["evidence_exclusion_reason"] = "COST_MODEL_UNCONFIGURED"
                elif not trade.path_observation_complete:
                    row["evidence_exclusion_reason"] = (
                        trade.path_observation_reason
                        or f"ENTRY_MINUTE_{trade.entry_minute_status or ENTRY_MINUTE_PENDING}"
                    )
                if not trade.exit_observation_complete:
                    partial_exit_interval_holdouts += 1
                settled_rows.append(row)
                # Fold a fully-costed, fully-observed settled trade into the
                # same conditional-evidence store the equity desk's ranking
                # engine reads (product.decision_ranking.rank). A settlement
                # this loop does not trust as evidence (see
                # evidence_exclusion_reason above) is never recorded under a
                # different label -- record_fno_settlement enforces that by
                # returning None rather than raising, so one bad row can
                # never interrupt this settlement loop.
                try:
                    record_fno_settlement(
                        row, context_key=str(row.get("ranking_context_key") or "")
                    )
                except Exception:
                    pass
                # Same honesty gate, contract-shape cell: a settlement this
                # loop does not trust as underlying evidence is not trusted
                # as contract evidence either -- record_contract_settlement
                # enforces production_evidence_eligible itself.
                try:
                    record_contract_settlement(
                        row, context_key=str(row.get("contract_context_key") or ""),
                        modifier_keys=row.get("contract_modifier_keys"),
                    )
                except Exception:
                    pass
                row["contract_outcome"] = classify_contract_outcome(row)

        # Supervision above skips a contract past expiry on every cycle (it is
        # no longer quoted). It stays durable and counted as open risk, and new
        # entries wait until an operator reconciles it. See the rule's owner.
        expired_unsettled = expired_unsettled_positions(book.open.values(), session)
        unquoted_open = sorted(
            symbol for symbol in book.open if not isinstance(raw_quotes.get(symbol), Mapping)
        )
        blockers = ["FNO_EXPIRED_POSITION_UNSETTLED"] if expired_unsettled else []
        # Only assess exposure after exits. A legacy position is retained,
        # may be marked and closed, and cannot create new risk capacity.
        from product.book_risk import option_notional
        from product.fo_futures_paper import checked_open_risk, load_book as _load_futures_book
        try:
            for pos in book.open.values():
                option_notional(pos)
            for future in _load_futures_book()["open"]:
                checked_open_risk(future)
        except Exception:
            blockers.append("FNO_NOTIONAL_UNKNOWN")
            allow_new_entries = False
        if premium_ledger_error:
            blockers.append("FNO_DAILY_PREMIUM_LEDGER_UNTRUSTED")
        if data_gate_reason:
            blockers.append(data_gate_reason.split(":", 1)[0])      # PREVIOUS_CLOSE_UNCONFIRMED / MARKET_NOT_READY / ...

        opened: list[dict[str, Any]] = []
        skipped: list[dict[str, str]] = []
        ranked_candidates = _candidate_rows(directional) if bool(directional.get("available")) else []
        account_risk_error = ""
        if premium_ledger_error:
            skipped.extend(
                {"symbol": str(c.get("symbol") or "").upper(),
                 "reason": "DAILY_PREMIUM_LEDGER_UNTRUSTED"}
                for c in ranked_candidates
            )
        elif expired_unsettled:
            skipped.extend(
                {"symbol": str(c.get("symbol") or "").upper(),
                 "reason": "EXPIRED_POSITION_UNSETTLED"}
                for c in ranked_candidates
            )
        elif "FNO_NOTIONAL_UNKNOWN" in blockers:
            skipped.extend({"symbol": str(c.get("symbol") or "").upper(), "reason": "FNO_NOTIONAL_UNKNOWN"}
                           for c in ranked_candidates)
        elif allow_new_entries and ranked_candidates:
            # The 5% open-risk ceiling is shared with both equity paper books.
            # Hold the account lock from this read until the new positions are
            # committed, so no equity engine can open in between.
            from risk.portfolio_risk import (
                AccountRiskUnreadable,
                _capital,
                _max_positions,
                _row_risk,
                account_mutation_lock,
                equity_open_rows,
            )

            account_lock.enter_context(account_mutation_lock())
            try:
                equity_rows = equity_open_rows()
                # equity_open_rows explicitly excludes futures. Use the same
                # locked snapshot for the risk budget and both notional caps.
                try:
                    held_futures = list(_load_futures_book()["open"])
                    futures_risk = sum(checked_open_risk(f) for f in held_futures)
                except Exception as exc:
                    raise AccountRiskUnreadable("Unresolved futures exposure") from exc
                book.external_open_risk = sum(_row_risk(r) for r in equity_rows) + futures_risk
                book.account_capital = _capital()
                # Account-wide slots and underlyings (QT-B03), read under the lock.
                book.external_positions = len(equity_rows)
                book.external_underlyings = {str(r.get("symbol") or "").upper() for r in equity_rows}
                book.max_positions = min(int(book.max_positions), int(_max_positions()))
            except AccountRiskUnreadable as exc:
                account_risk_error = str(exc)
        if expired_unsettled:
            pass
        elif account_risk_error:
            skipped.extend(
                {"symbol": str(c.get("symbol") or "").upper(),
                 "reason": "ACCOUNT_RISK_UNREADABLE"}
                for c in ranked_candidates
            )
        elif allow_new_entries and bool(directional.get("available")):
            for candidate in ranked_candidates:
                underlying = str(candidate.get("symbol") or "").upper()
                if not underlying:
                    skipped.append({"symbol": "", "reason": "MISSING_UNDERLYING"})
                    continue
                if underlying in settled_underlyings:
                    skipped.append({"symbol": underlying, "reason": "SETTLED_THIS_CYCLE"})
                    continue
                setup = candidate.get("setup") if isinstance(candidate.get("setup"), Mapping) else {}
                contract = (
                    candidate.get("selected_contract")
                    if isinstance(candidate.get("selected_contract"), Mapping)
                    else {}
                )
                plan = contract.get("trade_plan") if isinstance(contract.get("trade_plan"), Mapping) else {}
                option_symbol = str(contract.get("symbol") or "")
                entry = float(plan.get("entry") or 0.0)
                stop = float(plan.get("stop") or 0.0)
                target = float(plan.get("target") or 0.0)
                lot_size = int(contract.get("lot_size") or 0)
                if (
                    candidate.get("decision") != "PAPER_OPTION_CANDIDATE"
                    or not option_symbol
                    or not bool(contract.get("eligible"))
                    or entry <= 0
                    or stop <= 0
                    or target <= entry
                    or lot_size <= 0
                ):
                    skipped.append({"symbol": underlying, "reason": "CANDIDATE_NOT_EXECUTABLE"})
                    continue
                expected = setup.get("expected_move") if isinstance(setup.get("expected_move"), Mapping) else {}
                if not fno_paper_underlying_allowed(underlying):
                    skipped.append({"symbol": underlying, "reason": "STOCK_FNO_ANALYSIS_ONLY"})
                    continue
                if (now_ist.hour, now_ist.minute) < (
                    FNO_ENTRY_START_HOUR,
                    FNO_ENTRY_START_MINUTE,
                ):
                    skipped.append({"symbol": underlying, "reason": "FNO_ENTRY_WINDOW_NOT_OPEN"})
                    continue
                if _market_closed(now_ist):
                    skipped.append({"symbol": underlying, "reason": "FNO_MARKET_CLOSED"})
                    continue
                if eod_exit_due:
                    reason = (
                        "INTRADAY_EOD_CUTOFF_REACHED"
                        if str(expected.get("exit_policy") or "").upper() == "EOD"
                        else "FNO_LATE_ENTRY_CUTOFF_REACHED"
                    )
                    skipped.append({"symbol": underlying, "reason": reason})
                    continue
                # Every option entry counts at full underlying value against the F&O notional caps
                # (25% of capital per index, 50% gross with futures), checked before a slot is spent.
                try:
                    from product.book_risk import option_lots_allowed, option_level
                    notional_lots, notional_reason = option_lots_allowed(
                        underlying,
                        level=option_level({"strike": contract.get("strike"),
                                            "entry_underlying_spot": (setup.get("underlying_trade_plan") or {}).get("entry")}),
                        lot_size=lot_size, capital=float(getattr(book, "account_capital", 0.0) or capital),
                        option_positions=list(book.open.values()),
                        futures_positions=held_futures,
                    )
                except Exception:
                    notional_lots, notional_reason = 0, "FNO_NOTIONAL_UNKNOWN"
                if notional_lots < 1:
                    skipped.append({"symbol": underlying, "reason": notional_reason})
                    continue
                if book.external_open_risk >= min(book.account_capital, capital) * book.max_total_risk_pct:
                    skipped.append({"symbol": underlying, "reason": "ACCOUNT_OPEN_RISK_LIMIT"})
                    continue
                # F&O entries are exploration-lane trades: they draw on the same
                # daily exploration cap as equities (reserved under the account lock).
                if not _reserve_exploration_slot(now_ist.date().isoformat(), f"FNO:{underlying}"):
                    skipped.append({"symbol": underlying, "reason": "EXPLORATION_DAILY_CAP_REACHED"})
                    continue
                pos = book.open_position(
                    underlying=underlying,
                    option_symbol=option_symbol,
                    option_type=str(contract.get("option_type") or ""),
                    entry=entry,
                    stop=stop,
                    target=target,
                    lot_size=lot_size,
                    opened_at=now_ist.isoformat(),
                    max_holding_sessions=max(1, int(expected.get("holding_days") or 1)),
                    requested_lots=notional_lots,
                    # context_key here is fo_evidence.py's legacy FOCTX_V1
                    # contract-level bucketing -- fo_snapshot_engine
                    # .evaluate_fo_snapshot sets this on every real candidate
                    # (never empty in production); the fallback only matters
                    # for synthetic candidates in tests. It feeds the
                    # existing "Forward evidence" UI panel
                    # (_fo_forward_evidence_overlay) and must keep that exact
                    # format. It is NOT the key product.fno_ranking reads --
                    # ranking_context_key below is computed fresh from
                    # `setup` every time specifically because this field
                    # cannot be repurposed for that without breaking the
                    # existing panel.
                    context_key=(
                        str(contract.get("context_key") or "")
                        or fno_context_key(setup)
                    ),
                    # The ONLY key product.fno_ranking.rank_fno_candidates /
                    # product.conditional_evidence.ranking_evidence ever look
                    # up (product.fno_evidence.fno_context_key, the same
                    # underlying-setup bucketing used at ranking time).
                    # Always computed fresh from `setup`, never read from
                    # `contract` -- conflating it with context_key above
                    # silently disconnects every real settled trade from
                    # ranking evidence, since the two bucketing schemes never
                    # produce the same string.
                    ranking_context_key=fno_context_key(setup),
                    setup_score=float(setup.get("score") or 0.0),
                    option_score=float(contract.get("score") or 0.0),
                    instrument_token=int(contract.get("instrument_token") or 0),
                    horizon=str(expected.get("horizon") or ""),
                    exit_policy=str(expected.get("exit_policy") or "SESSION_HOLD"),
                    strike=float(contract.get("strike") or 0.0),
                    expiry=str(contract.get("expiry") or ""),
                    entry_iv_pct=float(contract.get("iv") or 0.0),
                    entry_underlying_spot=float(
                        (setup.get("underlying_trade_plan") or {}).get("entry") or 0.0
                    ),
                    ask=float(contract.get("ask") or 0.0),
                    # Contract-shape evidence fields (product.fno_contract_evidence),
                    # captured from the REAL selected contract at open time --
                    # never derived from the setup, never invented at
                    # settlement. Empty/zero when the field genuinely was not
                    # available on this contract (e.g. no IV percentile yet).
                    contract_context_key=contract_context_key(contract),
                    entry_delta=float(contract.get("delta") or 0.0),
                    entry_spread_pct=(
                        float(contract["spread_pct"])
                        if contract.get("spread_pct") is not None else None
                    ),
                    entry_iv_percentile=(
                        float(contract["iv_percentile"])
                        if contract.get("iv_percentile") is not None else None
                    ),
                    entry_theta_per_day=float(contract.get("theta_per_day") or 0.0),
                    entry_dte=int(contract.get("dte") or 0),
                    entry_oi=int(contract.get("oi") or 0),
                    entry_volume=int(contract.get("volume") or 0),
                    # The SAME modifier keys product.fo_options_pipeline used
                    # to rank this exact contract (same setup -> same
                    # contract_selection_context), so settlement learns into
                    # exactly the cells that decided the selection.
                    contract_modifier_keys=contract_context_modifiers(
                        contract, **contract_selection_context(setup)
                    ),
                )
                if pos is None:
                    reason = book.refusals[-1][1] if book.refusals else "PAPER_BOOK_REJECTED"
                    skipped.append({"symbol": underlying, "reason": reason})
                    continue
                opened.append(pos.as_dict())

        if ranked_candidates:
            try:
                from product.fno_exposure_tracking import record_scan_exposure

                record_scan_exposure(
                    ranked_candidates,
                    opened_underlyings={str(pos.get("underlying") or "").upper() for pos in opened},
                    now_iso=now_ist.isoformat(),
                )
            except Exception:
                # Diagnostic-only instrumentation must never interrupt the
                # real paper cycle.
                pass

        store.commit_cycle(
            settled_rows,
            (pos.as_dict() for pos in book.open.values()),
        )
        account_lock.close()
        status = store.status()
        return {
            "available": True,
            "paper_only": True,
            "live_execution_allowed": False,
            "session": session,
            "new_entries_allowed": bool(allow_new_entries),
            "opened_count": len(opened),
            "settled_count": len(settled_rows),
            "open_count": len(book.open),
            "opened": opened,
            "settled": settled_rows,
            "skipped": skipped,
            "open_positions": [pos.as_dict() for pos in book.open.values()],
            "expired_unsettled_positions": expired_unsettled,
            "unquoted_open_positions": unquoted_open,
            "blockers": blockers,
            "operator_action_required": bool(blockers),
            "store": status,
            "realized_pnl": round(book.realized_pnl, 2),
            "equity_for_sizing": round(max(0.0, book.capital + book.realized_pnl), 2),
            "daily_premium_cap_pct": round(book.max_daily_premium_pct * 100.0, 2),
            "premium_deployed_today": (
                None if premium_ledger_error else round(book.premium_deployed_today, 2)
            ),
            "daily_premium_ledger_error": premium_ledger_error or None,
            "daily_premium_budget": (
                None if premium_ledger_error else round(
                    max(0.0, book.capital + book.realized_pnl) * book.max_daily_premium_pct,
                    2,
                )
            ),
            "daily_premium_remaining": (
                None if premium_ledger_error else round(
                    max(
                        0.0,
                        max(0.0, book.capital + book.realized_pnl) * book.max_daily_premium_pct
                        - book.premium_deployed_today,
                    ),
                    2,
                )
            ),
            "production_evidence_enabled": book.fully_costed,
            "same_day_intraday_marks_used": intraday_marks_used,
            "same_day_intraday_marks_fallback": intraday_marks_fallback,
            "same_day_intraday_bars_replayed": intraday_bars_replayed,
            "overnight_intraday_marks_used": overnight_intraday_marks_used,
            "overnight_intraday_marks_fallback": overnight_intraday_marks_fallback,
            "overnight_intraday_bars_replayed": overnight_intraday_bars_replayed,
            "entry_minute_clear_count": entry_minute_clear,
            "entry_minute_ambiguous_count": entry_minute_ambiguous,
            "entry_minute_unavailable_count": entry_minute_unavailable,
            "entry_minute_pending_count": entry_minute_pending,
            "partial_exit_interval_holdout_count": partial_exit_interval_holdouts,
            "iv_crush_evaluated_count": iv_crush_evaluated,
            "iv_crush_triggered_count": iv_crush_triggered,
            "iv_crush_unavailable_count": iv_crush_unavailable,
            "iv_crush_trigger_ratio": IV_CRUSH_RATIO,
            "evolution_contract_shadow_graded_count": len(
                evolution_contract_shadow_graded
            ),
            "trail_activation_r": book.trail_activation_r,
            "trail_distance_r": book.trail_distance_r,
            "eod_exit_due": eod_exit_due,
            "entry_window_start_ist": f"{FNO_ENTRY_START_HOUR:02d}:{FNO_ENTRY_START_MINUTE:02d}",
            "entry_window_end_ist": f"{FNO_EOD_EXIT_HOUR:02d}:{FNO_EOD_EXIT_MINUTE:02d}",
            "eod_exit_cutoff_ist": f"{FNO_EOD_EXIT_HOUR:02d}:{FNO_EOD_EXIT_MINUTE:02d}",
            "fno_market_close_ist": f"{FNO_MARKET_CLOSE_HOUR:02d}:{FNO_MARKET_CLOSE_MINUTE:02d}",
            "evidence_cost_status": (
                f"CONFIGURED:{cost_model_name}" if book.fully_costed
                else "UNCONFIGURED_GROSS_ONLY"
            ),
        }
    finally:
        account_lock.close()
        if owned_store:
            store.close()
