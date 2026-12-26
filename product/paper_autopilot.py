"""Recommendation-driven paper autopilot.

This is the missing money-path handoff:

  saved recommendations → selection authority → evidence policies →
  portfolio / entry gates → TradeIntent → PaperBook / PaperExecutionPipeline

It does not scan the market and does not invent a BUY. Watch/Avoid never auto-enter.
Every skip has a machine-readable reason_code. Live money stays locked.
"""
from __future__ import annotations

import contextvars
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

from core.evaluation_spec import HORIZON_SESSIONS
from product.breakout_quality import MIN_VOLUME_RATIO
from product.reco_ensemble import TIER_GOOD, TIER_HIGH, TIER_WATCH
from product.strategy_catalog import ENSEMBLE_ID, ensemble_identity

# ── machine-readable rejection / wait codes ──────────────────────────────────
PAPER_TRADING_DISABLED = "PAPER_TRADING_DISABLED"
MARKET_NOT_READY = "MARKET_NOT_READY"
OUTSIDE_ENTRY_WINDOW = "OUTSIDE_ENTRY_WINDOW"
STALE_RECOMMENDATION = "STALE_RECOMMENDATION"
#: Participation governor (opt-in, QT_PARTICIPATION_GOVERNOR=1; PR-2026-12-26-PARTICIPATION-GOVERNOR) does not
#: authorise new entries today. Never set while the flag is off.
PARTICIPATION_ABSTAIN = "PARTICIPATION_ABSTAIN"
#: dual-stage EOD (owner directive 20 Dec 2026): provisional evening prices rank, confirmed closes trade
PREVIOUS_CLOSE_UNCONFIRMED = "PREVIOUS_CLOSE_UNCONFIRMED"
PRELIMINARY_RANKING = "PRELIMINARY_RANKING"
LOW_QUALITY_SETUP = "LOW_QUALITY_SETUP"
INVALID_SYMBOL = "INVALID_SYMBOL"
DATA_UNAVAILABLE = "DATA_UNAVAILABLE"
ANALYSIS_ERROR = "ANALYSIS_ERROR"
WATCH_ONLY = "WATCH_ONLY"
DD_GATE_FAILED = "DD_GATE_FAILED"
EMPIRICAL_GATE_FAILED = "EMPIRICAL_GATE_FAILED"
EVIDENCE_POLICY_BLOCK = "EVIDENCE_POLICY_BLOCK"
HISTORICAL_EVIDENCE_PENDING = "HISTORICAL_EVIDENCE_PENDING"
ENTRY_TOO_EXTENDED = "ENTRY_TOO_EXTENDED"
NO_VALID_ENTRY = "NO_VALID_ENTRY"
INVALID_STOP = "INVALID_STOP"
DUPLICATE_POSITION = "DUPLICATE_POSITION"
MAX_POSITIONS = "MAX_POSITIONS"
MAX_PORTFOLIO_RISK = "MAX_PORTFOLIO_RISK"
SECTOR_CAP = "SECTOR_CAP"
CORRELATION_CAP = "CORRELATION_CAP"
PER_NAME_CAP = "PER_NAME_CAP"
INSUFFICIENT_CAPITAL = "INSUFFICIENT_CAPITAL"
LIQUIDITY_FAILED = "LIQUIDITY_FAILED"
REGIME_STANDDOWN = "REGIME_STANDDOWN"
PORTFOLIO_GATE_ERROR = "PORTFOLIO_GATE_ERROR"
UNRECONCILED = "UNRECONCILED"
NO_TRADE = "NO_TRADE"
WAIT_FOR_ENTRY = "WAIT_FOR_ENTRY"
NOT_SURFACED = "NOT_SURFACED"
BROKER_LOGIN_REQUIRED = "BROKER_LOGIN_REQUIRED"
DECISION_FINGERPRINT_FAILED = "DECISION_FINGERPRINT_FAILED"

ENTER_NOW = "ENTER_NOW"
WAIT = "WAIT"
WATCH = "WATCH"
BLOCK = "BLOCK"
PORTFOLIO_BLOCK = "PORTFOLIO_BLOCK"

ELIGIBLE_TIERS = {TIER_HIGH, TIER_GOOD}
STALE_MAX_AGE = timedelta(hours=36)
# One rulebook (core.evaluation_spec): paper holds a trade for the same number
# of sessions the backtest and the forward tracker judge it over (was 20).
HOLD_DAYS = HORIZON_SESSIONS
DEFAULT_RISK_PCT = 1.0  # percentage points, matching PaperBook

# Learning lane. When the production thesis admits nothing, one best-ranked
# research candidate a day is taken at half risk through every other gate, so
# the forward book keeps producing evidence (owner, 2026-11-11: "don't stop
# taking paper trades"; the first live cycle saw 107 names and took 0).
EXPLORATION = "EXPLORATION"
#: Paper fills only once the market has traded at the entry (0.1% tick slack).
ENTRY_FILL_TOLERANCE = 0.001

EXPLORATION_RISK_PCT = 0.5
EXPLORATION_MAX_PER_DAY = 1
#: Hard ceiling on the configurable daily quota. Account slots (5) and the 5%
#: open-risk ceiling bind long before this; it only stops a typo (e.g. 500).
EXPLORATION_MAX_PER_DAY_CEILING = 8


def exploration_risk_pct() -> float:
    """Learning-lane risk per trade, % of capital (QT_PAPER_EXPLORATION_RISK_PCT).

    Owner 2026-12-03: "take equity trades in order to learn". Valid values are
    (0, DEFAULT_RISK_PCT]; anything else (unset, junk, above the 1% rule) falls
    back to EXPLORATION_RISK_PCT. _risk_pct_for() still clamps at the 1% rule.
    """
    import os
    raw = os.environ.get("QT_PAPER_EXPLORATION_RISK_PCT", "")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return EXPLORATION_RISK_PCT
    return value if 0.0 < value <= DEFAULT_RISK_PCT else EXPLORATION_RISK_PCT


def exploration_max_per_day() -> int:
    """Learning-lane entries per IST day (QT_PAPER_EXPLORATION_MAX_PER_DAY).

    Legacy settings up to 20 are capped at eight. Invalid settings fall back to
    EXPLORATION_MAX_PER_DAY. Every other gate (slots, 1%/10%/5%) still applies.
    """
    import os
    raw = os.environ.get("QT_PAPER_EXPLORATION_MAX_PER_DAY", "").strip()
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return EXPLORATION_MAX_PER_DAY
    return min(value, EXPLORATION_MAX_PER_DAY_CEILING) if 0 <= value <= 20 else EXPLORATION_MAX_PER_DAY


def _exploration_path():
    from core.runtime_paths import logs_dir
    return logs_dir() / "product" / "paper_exploration.json"


#: Returned for a quota file that exists but cannot be read: the day counts as full.
_QUOTA_UNREADABLE = ["<quota unreadable>"] * 99


def _quota_data(target):
    import json
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except FileNotFoundError:
        if target.is_symlink():
            raise
        return {}
    if not isinstance(data, dict) or any(
        not isinstance(entries, list) or any(not isinstance(s, str) or not s.strip() for s in entries)
        for entries in data.values()
    ):
        raise ValueError("Invalid exploration ledger")
    return data


def _exploration_taken(day: str, *, path=None) -> list[str]:
    """An unreadable quota fails closed across equity, option and futures entries."""
    try:
        return list(_quota_data(path or _exploration_path()).get(str(day), []))
    except (ValueError, OSError):
        return list(_QUOTA_UNREADABLE)


def _record_exploration(day: str, symbol: str, *, path=None, bucket: str = "") -> bool:
    """Reserve one exploration slot durably. False when it could not be written.

    The slot is reserved under the account lock BEFORE the fill, so a failed
    write blocks the probe and a restart after the fill cannot lose the slot
    (GPT cross-review C-12). A probe that then fails to fill keeps its slot:
    conservative, never a second probe.
    """
    import json
    target = path or _exploration_path()
    try:
        data = _quota_data(target)
    except (ValueError, OSError):
        return False
    if not str(symbol or "").strip() or len(data.get(str(day), [])) >= exploration_max_per_day():
        return False
    data = {k: v for k, v in data.items() if str(k) >= str(day)[:7]}   # keep this month
    data.setdefault(str(day), []).append(str(symbol).upper() + (f"|{bucket}" if bucket else ""))
    try:
        from core.atomic_io import atomic_write_text
        atomic_write_text(target, json.dumps(data, indent=1, sort_keys=True))
    except Exception:
        return False
    return True


# Only these refusals may be explored (owner decision 2026-11-11: "allow 1
# learning trade/day"): the production tier, or the history-first gate (no
# setup proven in replay yet -- forward evidence is exactly what the lane
# gathers). The gate still holds for every production entry. Due-diligence,
# empirical, data, risk and entry-state refusals are never bypassed.
_EXPLORABLE_REASONS = ("HISTORICAL_EVIDENCE_PENDING", "LOW_QUALITY_SETUP")
# Evidence merely absent or unproven. HISTORICAL_GENERATION_MISMATCH and
# HISTORICAL_GATE_ERROR are integrity failures and stay blocked for every lane.
_EXPLORABLE_HISTORY_STAGES = ("HISTORICAL_UNPROVEN", "HISTORICAL_BOOTSTRAP")


def _adaptive_lane(payload) -> dict | None:
    """The adaptive service's frozen order for the scan in hand, or None (the fixed order then applies)."""
    try:
        from product.adaptive import service as adaptive_service
        scan = dict(payload or {})
        session = str((scan.get("provenance") or {}).get("market_session_date") or scan.get("as_of_session") or "")[:10]
        lane = adaptive_service.lane_for(session) if session else None
        return lane if lane and lane.get("available") else None
    except Exception:
        return None


#: The exploration lane runs on its own (22 Dec 2026). Before, it ran only when the production ranking took nothing,
#: took at most one name a cycle and only names the scan had already marked "ready"; on 21 Dec 2026 all 90 candidates
#: were watch-tier and none was "ready", so lifetime equity participation stayed at one trade.
#:
#: Within the SHARED daily exploration budget (one quota ledger for equity, options and futures; the configured
#: QT_PAPER_EXPLORATION_MAX_PER_DAY, never above EXPLORATION_MAX_PER_DAY_CEILING = 8) the equity lane allows at most
#: this many entries per bucket and day. They are maxima, never quotas; unused capacity moves down the list.
EXPLORATION_ALLOCATION = (("BEST_AVAILABLE", 4), ("NEW_STRATEGY", 2), ("TRIGGERED_REJECTION", 2))
#: A learned block resting on fewer independent outcomes than this is an unproven preference, not an established
#: restriction (the desk's own "<30 trades = no claim" rule); the exploration lane may test it.
POLICY_UNPROVEN_N = 30


def _bucket_counts(day: str, *, path=None) -> dict[str, int]:
    counts: dict[str, int] = {}
    for entry in _exploration_taken(day, path=path):
        if "|" in entry:
            counts[entry.rsplit("|", 1)[1]] = counts.get(entry.rsplit("|", 1)[1], 0) + 1
    return counts


def _policy_sample(decision) -> int | None:
    import re
    for part in (decision.breakdown or {}).get("parts") or []:
        if isinstance(part, Mapping) and part.get("key") == "empirical_policy":
            m = re.search(r"n=(\d+)", str(part.get("source") or ""))
            return int(m.group(1)) if m else None
    return None


def _explorable(decision) -> bool:
    """Only unproven preferences may be challenged; data, execution, portfolio and established blocks never."""
    from product.restriction_taxonomy import UNPROVEN_PREFERENCE, classify
    card = dict(decision.card or {})
    if card.get("evidence_withdrawn") or card.get("chase_risk") or str(card.get("entry_state") or "") in ("extended", "broken"):
        return False
    if (decision.breakdown or {}).get("historical_integrity_block"):
        return False
    if decision.reason_code == HISTORICAL_EVIDENCE_PENDING and not any(
            stage in str(decision.detail or "") for stage in _EXPLORABLE_HISTORY_STAGES):
        return False      # mismatch / gate error is an integrity problem, never explored
    if decision.reason_code == EVIDENCE_POLICY_BLOCK:
        n = _policy_sample(decision)
        return n is not None and n < POLICY_UNPROVEN_N
    return classify(decision.reason_code) == UNPROVEN_PREFERENCE


def _trigger_crossed(card: Mapping[str, Any]) -> bool:
    """The market itself traded through the plan's buy-stop: last >= entry, within the fill tolerance above it."""
    entry, last = _f(card.get("entry") or card.get("entry_price")), _f(card.get("cmp") or card.get("price"))
    stop, target = _f(card.get("stop") or card.get("stop_price")), _f(card.get("target") or card.get("target_price"))
    if None in (entry, last, stop, target) or not (0 < stop < entry < target):
        return False
    return entry <= last <= entry * (1.0 + ENTRY_FILL_TOLERANCE)


#: Armed buy-stops (22 Dec 2026): a 15-minute cycle sees a near-setup name's buy-stop crossed only if the scan price
#: happens to sit inside the fill tolerance at that instant. An armed order reads the name's minute bars instead. It
#: was armed when the scan that produced the plan ran; a bar after that, inside the last ARMED_WINDOW_MIN minutes,
#: whose high reached the entry without opening above it fills the resting order at the entry. If the stop has been
#: touched since that bar the trade is skipped and counted (``armed_skipped_stop_touched``): opening it now would
#: invent survival. At most ARMED_MAX_PROBES minute-history reads a cycle (broker rate limits).
ARMED_WINDOW_MIN = 20
ARMED_MAX_PROBES = 10
ARMED_STATS: dict[str, int] = {}


def _parse_bar_ts(raw, tz):
    from datetime import datetime as _dt
    try:
        ts = _dt.fromisoformat(str(raw))
    except (TypeError, ValueError):
        return None
    return ts.replace(tzinfo=tz) if ts.tzinfo is None and tz is not None else ts


def _armed_cross(card: Mapping[str, Any], *, bars: Sequence[Mapping[str, Any]], arm_at, now) -> dict | None:
    """The resting buy-stop's fill from observed minute bars, or None (see ARMED_WINDOW_MIN)."""
    from datetime import timedelta
    entry, stop = _f(card.get("entry") or card.get("entry_price")), _f(card.get("stop") or card.get("stop_price"))
    target = _f(card.get("target") or card.get("target_price"))
    if None in (entry, stop, target) or not (0 < stop < entry < target) or arm_at is None or now is None:
        return None
    start = max(arm_at, now - timedelta(minutes=ARMED_WINDOW_MIN))
    seq = [b for b in bars if (t := _parse_bar_ts(b.get("timestamp"), now.tzinfo)) is not None and start < t <= now]
    for i, bar in enumerate(seq):
        if float(bar.get("high") or 0.0) >= entry:
            if float(bar.get("open") or 0.0) > entry * (1.0 + ENTRY_FILL_TOLERANCE):
                ARMED_STATS["armed_skipped_gap_through"] = ARMED_STATS.get("armed_skipped_gap_through", 0) + 1
                return None
            if any(float(b.get("low") or 0.0) <= stop for b in seq[i:]):
                ARMED_STATS["armed_skipped_stop_touched"] = ARMED_STATS.get("armed_skipped_stop_touched", 0) + 1
                return None
            return {"filled_bar": str(bar.get("timestamp")), "fill": entry}
    return None


#: Randomised, logged selection inside a bucket (22 Dec 2026). The desk's ranking has shown no measurable skill
#: (calibration audit 18 Dec: top-5 by predicted R no better than all), so the lane draws without replacement with
#: Plackett-Luce weights exp(-rank / EXPLORATION_TEMPERATURE) and records, for every probe, the conditional
#: probability of that draw, the candidates available and the seed. Delayed rewards can then be evaluated off-policy
#: (inverse propensity) without claiming counterfactual precision the data does not have. The seed is a hash of the
#: day, the bucket and the available set, so a replay of the same inputs draws the same order.
EXPLORATION_TEMPERATURE = 3.0
SELECTION_POLICY = "plackett_luce_rank_v1"


def _logged_draws(pool: Sequence[tuple], *, day: str, bucket: str):
    import hashlib
    import math
    import random
    items = list(pool)
    if not items:
        return
    avail = [t[3] for t in items]
    seed = int(hashlib.sha256(f"{day}|{bucket}|{'|'.join(avail)}".encode()).hexdigest()[:16], 16)
    rng = random.Random(seed)
    weights = [math.exp(-rank / EXPLORATION_TEMPERATURE) for rank in range(len(items))]
    remaining = list(range(len(items)))
    step = 0
    while remaining:
        total = sum(weights[i] for i in remaining)
        r, acc, pick = rng.random() * total, 0.0, remaining[-1]
        for i in remaining:
            acc += weights[i]
            if r <= acc:
                pick = i
                break
        yield {"item": items[pick], "log": {"policy": SELECTION_POLICY, "temperature": EXPLORATION_TEMPERATURE,
                                            "seed": seed, "draw": step, "rank": pick,
                                            "propensity": round(weights[pick] / total, 6),
                                            "available": [avail[i] for i in remaining]}}
        remaining.remove(pick)
        step += 1


def _exploration_picks(decisions, *, day: str, evaluate, path=None, lane=None, exclude=(), armed=None) -> list:
    """The exploration lane's entries for this cycle (possibly several), each re-run through every gate.

    Buckets (EXPLORATION_ALLOCATION): BEST_AVAILABLE = technically ready names (or evidence-gated setups that would be
    ready); NEW_STRATEGY = candidates carrying a registered discovered-strategy id; TRIGGERED_REJECTION = watch or
    near-setup names whose buy-stop the observed price has just traded through. A candidate is explored only when every
    block on it is an unproven preference (product.restriction_taxonomy); the probe still applies entry-state,
    due-diligence, empirical, liquidity, portfolio-risk, sizing and execution gates. ``lane`` is the adaptive
    exploration order: it reorders candidates of equal standing, drops those whose every setup is suspended and yields
    nothing while the lane is suspended; it never adds a candidate. QT_PAPER_EXPLORATION=0 disables the lane.
    Never relabels a card: the probe carries lane=EXPLORATION and the exploration risk, and the card's verdict stays."""
    import os
    if os.environ.get("QT_PAPER_EXPLORATION", "1") == "0":
        return []
    if lane and lane.get("lane_suspended"):
        return []
    capacity = exploration_max_per_day() - len(_exploration_taken(day, path=path))
    if capacity <= 0:
        return []
    risk_pct = exploration_risk_pct()
    used = _bucket_counts(day, path=path)
    order = {str(s).upper(): i for i, s in enumerate((lane or {}).get("order") or [])}
    held_back = {str(s).upper() for s in ((lane or {}).get("blocked") or {})}
    skip = {str(s).upper() for s in exclude}
    from product.reco_ensemble import ENTRY_READY, TIER_GOOD
    from product.reco_ensemble import entry_state as _entry_state
    pools: dict[str, list] = {name: [] for name, _ in EXPLORATION_ALLOCATION}
    # Walk candidates in the lane's own order (adaptive order, then score) so the limited armed buy-stop probes
    # are spent on the best-ranked names first.
    decisions = sorted(decisions, key=lambda d: (order.get(str(d.symbol or "").upper(), len(order)),
                                                 -float(_f((d.card or {}).get("score")) or 0.0), str(d.symbol or "")))
    for decision in decisions:
        sym = str(decision.symbol or "").upper()
        if sym in held_back or sym in skip or not _explorable(decision):
            continue
        card = dict(decision.card or {})
        state = str(card.get("entry_state") or "")
        bucket = ""
        if state == "ready":
            bucket = "BEST_AVAILABLE"
        elif card.get("edge_gated") and _entry_state({**card, "status": "Ready to trade", "verdict": "BUY"}) == ENTRY_READY:
            # The evidence gate turns technically-ready BUYs into WATCH; a gated setup is explored as the BUY it would
            # have been, through every other gate, at exploration risk.
            card = {**card, "entry_state": ENTRY_READY, "exploration_source": "EDGE_GATED"}
            bucket = "BEST_AVAILABLE"
        elif state in ("near_setup", "watch") and _trigger_crossed(card):
            card = {**card, "entry_state": ENTRY_READY, "exploration_source": "TRIGGER_CROSSED"}
            bucket = "TRIGGERED_REJECTION"
        elif state in ("near_setup", "watch") and armed is not None and (hit := armed(card)):
            # the resting buy-stop filled at the entry on an observed bar: the probe sees the market at the entry
            card = {**card, "entry_state": ENTRY_READY, "exploration_source": "ARMED_BUY_STOP", "cmp": hit["fill"],
                    "armed_fill_bar": hit["filled_bar"]}
            bucket = "TRIGGERED_REJECTION"
        if bucket and card.get("discovered_strategy"):
            bucket = "NEW_STRATEGY"
        if not bucket:
            continue
        priority = 0 if decision.reason_code == HISTORICAL_EVIDENCE_PENDING else 1
        pools[bucket].append((priority, order.get(sym, len(order)), -float(_f(card.get("score")) or 0.0), sym, card))
    picks, chosen = [], set()
    for bucket, cap in EXPLORATION_ALLOCATION:
        room = max(0, cap - used.get(bucket, 0))
        ranked_pool = [t for t in sorted(pools[bucket], key=lambda t: t[:4]) if t[3] not in chosen]
        for draw in _logged_draws(ranked_pool, day=day, bucket=bucket):
            _p, _a, _s, sym, card = draw["item"]
            if len(picks) >= capacity or room <= 0:
                break
            if sym in chosen:
                continue
            probe = {**card, "reco_tier": TIER_GOOD, "lane": EXPLORATION, "exploration_risk_pct": risk_pct,
                     "exploration_bucket": bucket, "exploration_selection": draw["log"]}
            candidate = evaluate(probe)
            if candidate.decision != ENTER_NOW:
                continue
            candidate.policy_effect = EXPLORATION
            candidate.detail = (f"learning lane ({bucket.lower().replace('_', ' ')}): {risk_pct:g}% risk; "
                                f"{candidate.detail}").strip()
            picks.append(candidate)
            chosen.add(sym)
            room -= 1
    return picks


def _armed_reader(payload, *, now, client=None, tokens=None):
    """Callback for armed buy-stops: minute bars from the broker's read-only history, or None (lane falls back)."""
    try:
        from datetime import timedelta
        if now is None or getattr(now, "tzinfo", None) is None:
            return None
        if client is None:
            from data.nfo_market import NfoMarketDataClient
            client = NfoMarketDataClient.from_config()
        if tokens is None:
            from data.instruments import InstrumentMap
            tokens = InstrumentMap()
        scanned = str((payload or {}).get("scanned_at") or (payload or {}).get("generated_at") or "")
    except Exception:
        return None
    budget = {"left": ARMED_MAX_PROBES}

    def read(card):
        if budget["left"] <= 0:
            return None
        arm_at = _parse_bar_ts(card.get("scan_scanned_at") or scanned, now.tzinfo)
        if arm_at is not None and arm_at.tzinfo is not None:
            arm_at = arm_at.astimezone(now.tzinfo)
        try:
            token = tokens.token(str(card.get("symbol") or ""))
        except Exception:
            token = None
        if not token or arm_at is None:
            return None
        budget["left"] -= 1
        try:
            from data.nfo_market import read_option_intraday_bars
            from datetime import timezone as _tz
            ist = _tz(timedelta(hours=5, minutes=30))        # the broker reads wall-clock times as IST
            bars = read_option_intraday_bars(
                int(token), from_dt=max(arm_at, now - timedelta(minutes=ARMED_WINDOW_MIN + 1)).astimezone(ist),
                to_dt=now.astimezone(ist), client=client, interval="minute")
        except Exception:
            return None
        return _armed_cross(card, bars=bars, arm_at=arm_at, now=now)
    return read


def _exploration_pick(decisions, *, day: str, evaluate, path=None, lane=None):
    """Compatibility: the first entry the exploration lane would take this cycle, or None."""
    picks = _exploration_picks(decisions, day=day, evaluate=evaluate, path=path, lane=lane)
    return picks[0] if picks else None


EVIDENCE_WITHDRAWN = "EVIDENCE_WITHDRAWN"


def _current_scan_certificate(payload: Mapping[str, Any] | None) -> set[str]:
    """Symbols the authoritative scan read certifies as BUY now (product.scan_store.current_buy_certificate).

    Every production entry must be in it; fail closed on an unreadable scan or
    another scan generation (cross-review A-1/C-8, QT-01).
    """
    from product.scan_store import current_buy_certificate
    return current_buy_certificate(str((payload or {}).get("scan_scanned_at") or ""))


def _withdraw_uncertified(card: dict[str, Any], certified: set[str] | None) -> dict[str, Any]:
    """A production-tier card whose BUY is not certified becomes a gated WATCH card (scan_store)."""
    from product.scan_store import _withdraw_uncertified as withdraw
    return withdraw(card, certified)


def _durable_save(save) -> bool:
    try:
        return save() is not False
    except Exception:
        return False


def _rollback_open(book, pos) -> bool:
    """Undo an in-memory open on a plain PaperBook (True), or report that it cannot be undone (False)."""
    try:
        from research.auto_research.paper_book import PaperBook
    except Exception:
        return False
    if type(book) is not PaperBook or pos is None:
        return False
    for key, held in list(getattr(book, "open", {}).items()):
        if held is pos:
            del book.open[key]
            return True
    return False


#: Exposure multiplier of the participation governor for the cycle in progress. 1.0 (the default, and always while
#: QT_PARTICIPATION_GOVERNOR is off) leaves every requested risk exactly as before; below 1.0 it can only shrink it.
_PARTICIPATION_MULTIPLIER: contextvars.ContextVar[float] = contextvars.ContextVar("qt_participation_multiplier", default=1.0)


def _risk_pct_for(card: Mapping[str, Any] | None) -> float:
    """Requested risk for this card; an exploration card may only ask for less (and the participation governor,
    when enabled, may only scale it down)."""
    try:
        value = float((card or {}).get("exploration_risk_pct") or 0.0)
    except (TypeError, ValueError):
        value = 0.0
    base = value if 0.0 < value < DEFAULT_RISK_PCT else DEFAULT_RISK_PCT
    mult = _PARTICIPATION_MULTIPLIER.get()
    return base if mult >= 1.0 else base * max(0.0, mult)


def _participation_multiplier(day: str) -> float:
    """1.0 while the governor flag is off (production unchanged). Never raises; a failure with the flag ON is not
    permission for full exposure, so it falls back to the governor's fresh-state exposure."""
    try:
        from product import participation
        if not participation.enabled():
            return 1.0
        return float(participation.risk_multiplier(day))
    except Exception:
        return 0.5


def _f(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if out != out:
        return None
    return out


def _parse_ts(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None


@dataclass
class AutopilotDecision:
    symbol: str
    decision: str
    reason_code: str
    detail: str = ""
    card: dict[str, Any] = field(default_factory=dict)
    selection_score: float | None = None
    policy_effect: str = "NEUTRAL"
    intent: Any = None
    context: dict[str, Any] = field(default_factory=dict)
    breakdown: dict[str, Any] = field(default_factory=dict)
    why: dict[str, Any] = field(default_factory=dict)
    group: str = ""
    portfolio: dict[str, Any] = field(default_factory=dict)
    freeze_id: str = ""
    evidence_fingerprint: str = ""
    # The canonical decision id whose feature observation this decision froze
    # (evidence_intelligence.enrich): the only id a later research outcome may
    # label, kept apart from the forward-ledger row id (QT-06).
    feature_decision_id: str = ""
    feature_scan_id: str = ""          # the scan the canonical decision (and its feature row) was built from
    evolution_policy_id: str = ""
    evolution_policy_version: int = 0
    evolution_policy_status: str = ""
    evolution_policy_fingerprint: str = ""

    def as_dict(self) -> dict[str, Any]:
        from product.forward_evidence import prediction_snapshot
        prediction = prediction_snapshot({"card": self.card})
        return {
            "prediction": prediction,
            "symbol": self.symbol,
            "decision": self.decision,
            "reason_code": self.reason_code,
            "detail": self.detail,
            "tier": self.card.get("reco_tier"),
            "entry_state": self.card.get("entry_state"),
            "setup_label": self.card.get("setup_label"),
            "sector": self.card.get("sector"),
            "primary_thesis": self.card.get("primary_thesis"),
            "selection_score": self.selection_score,
            "policy_effect": self.policy_effect,
            "entry": self.card.get("entry"),
            "stop": self.card.get("stop"),
            "target": self.card.get("target"),
            "group": self.group,
            "why": self.why,
            "breakdown": self.breakdown,
            "regime": (self.context or {}).get("regime"),
            "dd_status": (self.context or {}).get("dd_status"),
            "entry_quality": (self.context or {}).get("entry_quality"),
            "missing_evidence": (self.context or {}).get("missing_evidence") or [],
            "paper_evidence_mode": self.card.get("paper_evidence_mode"),
            "empirical_conflict_methods": self.card.get("empirical_conflict_methods") or [],
            "portfolio_authority": self.portfolio or None,
            "freeze_id": self.freeze_id,
            "evidence_fingerprint": self.evidence_fingerprint,
            "feature_decision_id": self.feature_decision_id,
            "scan_scanned_at": self.feature_scan_id or self.card.get("scan_scanned_at"),
            "evolution_policy_id": self.evolution_policy_id,
            "evolution_policy_version": self.evolution_policy_version,
            "evolution_policy_status": self.evolution_policy_status,
            "evolution_policy_fingerprint": self.evolution_policy_fingerprint,
            "champion_policy_id": (
                self.evolution_policy_id if self.evolution_policy_status == "CHAMPION" else ""
            ),
        }


def _identity() -> dict[str, Any]:
    try:
        return ensemble_identity()
    except Exception:
        return {"strategy_id": ENSEMBLE_ID, "strategy_version": 1, "rules_hash": "unverified"}


def reco_is_stale(workspace: Mapping[str, Any] | None, *, now: datetime | None = None) -> bool:
    payload = dict(workspace or {})
    if payload.get("point_in_time"):
        # Historical reconstructions are dated to T, not to wall-clock freshness.
        return False
    stamp = (
        _parse_ts(payload.get("generated_at"))
        or _parse_ts(payload.get("scan_scanned_at"))
        or _parse_ts(payload.get("scanned_at"))
    )
    if stamp is None:
        return True
    clock = now or datetime.now(timezone.utc)
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    if clock.tzinfo is None:
        clock = clock.replace(tzinfo=timezone.utc)
    return (clock - stamp) > STALE_MAX_AGE


def _dd_status(card: Mapping[str, Any]) -> str:
    explicit = str(card.get("dd_verdict") or card.get("dd_status") or "").strip().upper()
    if explicit:
        return explicit
    for method in card.get("methods") or []:
        if str(method.get("id") or "") == "funds":
            return str(method.get("status") or "unknown").upper()
    return "UNKNOWN"


def _empirical_failed_methods(card: Mapping[str, Any]) -> tuple[str, ...]:
    failed: list[str] = []
    for method in card.get("methods") or []:
        mid = str(method.get("id") or "")
        if (
            mid in {"ev", "case"}
            and str(method.get("status") or "").lower() == "fail"
            and mid not in failed
        ):
            failed.append(mid)
    return tuple(sorted(failed))


def _empirical_fail(card: Mapping[str, Any]) -> bool:
    """Hard-block only a real empirical consensus failure.

    Forward paper trading is itself an evidence-acquisition lane. A single
    negative historical stream (EV *or* case memory) should reduce selection
    priority, not permanently prevent the system from collecting fresh forward
    evidence. Explicit policy blocks remain authoritative, and agreement from
    both empirical streams remains a hard veto. In the reduced-risk lane a
    proven shared source carries one caution because the two summaries overlap.
    """
    if bool(card.get("empirical_block")):
        return True
    if set(_empirical_failed_methods(card)) != {"ev", "case"}:
        return False
    if card.get("lane") == EXPLORATION:
        shared_source = {
            str(m.get("id")) for m in card.get("methods") or []
            if m.get("status") == "fail" and m.get("outcome_source") == "signal_log"
        }
        if {"case", "ev"} <= shared_source:
            return False
    return True


def selection_score(card: Mapping[str, Any], policy: Mapping[str, Any] | None = None,
                    *, use_challenger: bool = True) -> float:
    """Rank among already-eligible names. The learner can only reorder them."""
    from product.decision_context import score_breakdown
    base = float(score_breakdown(card, policy).get("selection_rank") or 0.0)

    # One negative empirical stream is an exploration warning, not a paper-entry
    # veto. Penalise it so clean-evidence setups rank first while still allowing
    # forward-paper evidence to accumulate when no stronger setup exists.
    empirical_penalty = 15.0 if _empirical_failed_methods(card) else 0.0
    if not use_challenger:
        return base - empirical_penalty
    try:
        from product.challenger_learning import paper_selection_adjustment
        learned = paper_selection_adjustment(card)
        return base - empirical_penalty + float(learned.get("adjustment") or 0.0)
    except Exception:
        return base - empirical_penalty


def carried_sector_risk(book) -> tuple[dict[str, float], dict[str, float]]:
    """Risk already carried by the persisted paper book, keyed by sector.

    Both the family and current correlation-cluster fallback use sector until a
    stronger persisted cluster identity is available. Keeping this calculation
    in one seam prevents discovery, present paper and historical paper from
    disagreeing after restart.
    """
    family: dict[str, float] = {}
    cluster: dict[str, float] = {}
    if book is None:
        return family, cluster
    cap = float(getattr(book, "capital", 0.0) or 0.0)
    for pos in (getattr(book, "open", {}) or {}).values():
        sector = str(getattr(pos, "sector", "") or "")
        if not sector:
            continue
        approved = _f(getattr(pos, "approved_risk_pct", None))
        if approved is None and cap > 0:
            approved = float(getattr(pos, "risk_amount", 0.0) or 0.0) / cap * 100.0
        risk_pct = float(approved or 0.0)
        family[sector] = family.get(sector, 0.0) + risk_pct
        cluster[sector] = cluster.get(sector, 0.0) + risk_pct
    return family, cluster


def _correlation_cards_from_canonical_eligibility(
    decisions: Sequence[AutopilotDecision],
) -> list[dict[str, Any]]:
    """Freeze PIT correlation coverage from canonical pre-Evolution eligibility.

    A Champion-specific overlay may conservatively BLOCK a candidate that another
    Challenger is allowed to keep.  Correlation inputs therefore cannot be built
    only from the Champion-surviving ranked list: that would give the Challenger
    incomplete portfolio context.  Use the decision-time pre-Evolution verdict
    captured in each breakdown so every canonically eligible candidate has the
    same frozen correlation opportunity set.
    """
    rows: list[dict[str, Any]] = []
    for decision in decisions:
        breakdown = dict(getattr(decision, "breakdown", None) or {})
        baseline = dict(breakdown.get("pre_evolution_decision") or {})
        if str(baseline.get("decision") or "") != ENTER_NOW:
            continue
        rows.append(dict(getattr(decision, "card", None) or {}))
    return rows


def _group_for(decision: str) -> str:
    if decision == ENTER_NOW:
        return "TAKEN"
    if decision == WAIT:
        return "RECOMMENDED_BUT_NOT_FILLED"
    if decision == WATCH:
        return "REJECTED"
    if decision in {BLOCK, PORTFOLIO_BLOCK, NO_TRADE}:
        return "REJECTED"
    return "REJECTED"


def _decorate(
    decision: AutopilotDecision,
    *,
    policy: Mapping[str, Any] | None,
    context: Mapping[str, Any] | None,
    evolution_policy: Mapping[str, Any] | None = None,
    use_challenger: bool = True,
) -> AutopilotDecision:
    from product.decision_context import explain, score_breakdown

    decision.context = dict(context or {})
    decision.policy_effect = str((policy or {}).get("final_effect") or decision.policy_effect or "NEUTRAL")
    base_breakdown = score_breakdown(decision.card, policy, context)
    pre_evolution_decision = {
        "decision": str(decision.decision or ""),
        "reason_code": str(decision.reason_code or ""),
        "detail": str(decision.detail or ""),
    }

    evo = dict(evolution_policy or {})
    if evo:
        from product.evolution.policy_eval import apply_policy_weights
        from product.evolution.policy_registry import policy_manifest_fingerprint

        # Evolution policies may add conservative gates but can never remove
        # canonical hard blockers. This sample-floor hypothesis is evaluated
        # only after the production evaluator has already decided eligibility.
        min_sample = (evo.get("weights") or {}).get("min_empirical_sample")
        if min_sample is not None and decision.decision == ENTER_NOW:
            sample_size = int((decision.context.get("empirical") or {}).get("sample_size") or 0)
            if sample_size < int(float(min_sample)):
                decision.decision = BLOCK
                decision.reason_code = "EVOLUTION_MIN_SAMPLE_NOT_MET"
                decision.detail = (
                    f"Evolution policy requires empirical_n>={int(float(min_sample))}; "
                    f"observed {sample_size}"
                )

        decision.breakdown = apply_policy_weights(base_breakdown, decision.context, evo)
        decision.evolution_policy_id = str(evo.get("policy_id") or "")
        decision.evolution_policy_version = int(evo.get("version") or 1)
        decision.evolution_policy_status = str(evo.get("status") or "")
        decision.evolution_policy_fingerprint = policy_manifest_fingerprint(evo)
        decision.breakdown["evolution_policy"] = {
            "policy_id": decision.evolution_policy_id,
            "version": decision.evolution_policy_version,
            "status": decision.evolution_policy_status,
            "manifest_fingerprint": decision.evolution_policy_fingerprint,
        }
    else:
        decision.breakdown = base_breakdown

    # Durable Evolution replay must never recompute this from future evidence.
    # Keep the exact decision-time empirical-policy score inputs alongside the
    # Champion-weighted breakdown.
    decision.breakdown["pre_evolution_breakdown"] = {
        **dict(base_breakdown),
        "parts": [dict(part) for part in base_breakdown.get("parts") or []],
    }
    decision.breakdown["pre_evolution_decision"] = pre_evolution_decision
    history = dict((policy or {}).get("historical_forward_confidence") or {})
    decision.breakdown["historical_integrity_block"] = bool(
        history.get("required") and not history.get("paper_eligible")
        and history.get("confidence_stage") not in _EXPLORABLE_HISTORY_STAGES
    )

    base_rank = float(decision.breakdown.get("selection_rank") or 0.0)
    try:
        if use_challenger:
            from product.challenger_learning import paper_selection_adjustment
            learned = paper_selection_adjustment(decision.card)
        else:
            learned = {"available": False, "affects_selection": False, "adjustment": 0.0}
    except Exception:
        learned = {
            "available": False,
            "affects_selection": False,
            "adjustment": 0.0,
            "live_locked": True,
        }
    decision.breakdown["learning_challenger"] = learned
    decision.selection_score = base_rank + float(learned.get("adjustment") or 0.0)
    decision.why = explain(
        decision=decision.decision,
        reason_code=decision.reason_code,
        card=decision.card,
        context=context,
        policy=policy,
        breakdown=decision.breakdown,
    )
    decision.group = _group_for(decision.decision)
    if decision.decision != ENTER_NOW:
        from product.restriction_taxonomy import classify
        decision.breakdown["restriction_class"] = classify(decision.reason_code, sample_size=_policy_sample(decision))
    return decision


def evaluate_candidate(
    card: Mapping[str, Any],
    *,
    book,
    entries_allowed: bool = True,
    entry_block_reason: str = "",
    paper_enabled: bool = True,
    workspace: Mapping[str, Any] | None = None,
    now: datetime | None = None,
    regime: str = "RISK_ON",
    policy: Mapping[str, Any] | None = None,
    family_risk: dict | None = None,
    cluster_risk: dict | None = None,
    isolated_book: bool = False,
) -> AutopilotDecision:
    """Gate one recommendation card. First hard-block wins. No silent skip."""
    symbol = str(card.get("symbol") or "").strip().upper()
    row = dict(card)
    row["symbol"] = symbol
    try:
        from data.nse_universe import _is_valid_symbol
        plausible = bool(symbol) and _is_valid_symbol(symbol)
    except Exception:
        plausible = bool(symbol) and len(symbol) <= 15 and " " not in symbol
    if not symbol or not plausible:
        return AutopilotDecision(
            symbol, BLOCK, INVALID_SYMBOL,
            "not a valid NSE equity ticker" if symbol else "symbol missing",
            row,
        )
    status = str(row.get("status") or row.get("data_status") or "").upper()
    if status in {DATA_UNAVAILABLE, INVALID_SYMBOL, ANALYSIS_ERROR}:
        return AutopilotDecision(symbol, BLOCK, status, str(row.get("reason") or status), row)
    if not paper_enabled:
        return AutopilotDecision(symbol, BLOCK, PAPER_TRADING_DISABLED, "paper auto is off", row)
    if not entries_allowed:
        code = str(entry_block_reason or OUTSIDE_ENTRY_WINDOW).upper()
        if code in {"ENTRY_WINDOW_CLOSED", "OUTSIDE_ENTRY_WINDOW"}:
            code = OUTSIDE_ENTRY_WINDOW
        if code in {"CAPABILITY_BLOCKED", "MARKET_NOT_READY"}:
            code = MARKET_NOT_READY if "DATA" in str(entry_block_reason).upper() else code
        return AutopilotDecision(symbol, BLOCK, code or OUTSIDE_ENTRY_WINDOW, entry_block_reason, row)
    if regime == "RISK_OFF":
        return AutopilotDecision(symbol, BLOCK, REGIME_STANDDOWN, "regime is RISK_OFF", row)
    if workspace is not None and reco_is_stale(workspace, now=now):
        return AutopilotDecision(symbol, BLOCK, STALE_RECOMMENDATION, "recommendation file is stale", row)

    tier = str(row.get("reco_tier") or TIER_WATCH)
    if tier not in ELIGIBLE_TIERS:
        return AutopilotDecision(symbol, WATCH, LOW_QUALITY_SETUP, f"tier={tier} is not auto-enter", row)

    entry_state = str(row.get("entry_state") or "")
    if bool(row.get("chase_risk")) or entry_state == "extended":
        return AutopilotDecision(symbol, WAIT, ENTRY_TOO_EXTENDED, "chase/extension block", row)
    if entry_state in {"near_setup", "watch"}:
        return AutopilotDecision(symbol, WAIT, WAIT_FOR_ENTRY, f"entry_state={entry_state}", row)
    if entry_state == "broken":
        return AutopilotDecision(symbol, BLOCK, NO_VALID_ENTRY, "structure broken", row)

    dd = _dd_status(row)
    if dd in {"FAIL", "FAILED", "BLOCK", "AVOID"}:
        return AutopilotDecision(symbol, BLOCK, DD_GATE_FAILED, f"dd={dd}", row)

    failed_empirical = _empirical_failed_methods(row)
    if _empirical_fail(row):
        detail = (
            "explicit empirical policy block"
            if bool(row.get("empirical_block"))
            else "empirical consensus failed: " + "+".join(failed_empirical)
        )
        return AutopilotDecision(symbol, BLOCK, EMPIRICAL_GATE_FAILED, detail, row)
    if failed_empirical:
        row["paper_evidence_mode"] = "EXPLORATORY_EMPIRICAL_CONFLICT"
        row["empirical_conflict_methods"] = list(failed_empirical)

    policy = dict(policy or {})
    if str(policy.get("final_effect") or "") == "BLOCK":
        historical = dict(policy.get("historical_forward_confidence") or {})
        if historical.get("required") and not historical.get("paper_eligible"):
            stage = str(historical.get("confidence_stage") or "HISTORICAL_EVIDENCE")
            ready = int(historical.get("paper_ready_setups") or 0)
            return AutopilotDecision(
                symbol, BLOCK, HISTORICAL_EVIDENCE_PENDING,
                f"history-first paper gate pending · {stage} · paper_ready_setups={ready}",
                row, policy_effect="BLOCK",
            )
        return AutopilotDecision(
            symbol, BLOCK, EVIDENCE_POLICY_BLOCK,
            "active learning policy blocks this setup", row, policy_effect="BLOCK",
        )

    entry = _f(row.get("entry") or row.get("entry_price") or row.get("cmp"))
    stop = _f(row.get("stop") or row.get("stop_price"))
    target = _f(row.get("target") or row.get("target_price"))
    if entry is None or entry <= 0:
        return AutopilotDecision(symbol, BLOCK, NO_VALID_ENTRY, "missing entry", row)
    if stop is None or stop <= 0:
        return AutopilotDecision(symbol, BLOCK, INVALID_STOP, "missing stop", row)
    if stop >= entry:
        return AutopilotDecision(symbol, BLOCK, INVALID_STOP, f"stop {stop} >= entry {entry}", row)
    if target is None or target <= entry:
        return AutopilotDecision(symbol, WAIT, NO_VALID_ENTRY, "missing/invalid target", row)
    # A breakout entry is a buy-stop above the market. Opening the paper
    # position at a price the market has not traded is a fill that never
    # happened (the backtest and forward tracker both require the high to
    # reach entry). Wait for a later cycle in which price has crossed it.
    last = _f(row.get("cmp") or row.get("price"))
    # TradeContract PAPER_PRODUCTION_EOD (25 Dec): every lane fills only at a price the market offers, inside
    # [entry, entry * (1 + ENTRY_FILL_TOLERANCE)]. Without a usable price there is no fill to record, and a
    # market already above the band would have been an entry at the card price the market no longer offered.
    if last is None or not 0 < last < float("inf"):
        return AutopilotDecision(symbol, WAIT, WAIT_FOR_ENTRY, "no usable market price for paper entry", row)
    if entry > last * (1.0 + ENTRY_FILL_TOLERANCE):
        return AutopilotDecision(
            symbol, WAIT, WAIT_FOR_ENTRY,
            f"entry {entry:.2f} not traded yet (last {last:.2f}); buy-stop pending", row,
        )
    if last > entry * (1.0 + ENTRY_FILL_TOLERANCE):
        return AutopilotDecision(
            symbol, WAIT, ENTRY_TOO_EXTENDED,
            f"market {last:.2f} above the entry band {entry:.2f}..{entry * (1.0 + ENTRY_FILL_TOLERANCE):.2f};"
            " no fill at the card entry", row,
        )
    fill_px = max(entry, last)   # the executable price (see executable_entry): sizing and the fill use it

    vol = _f(row.get("volume_ratio"))
    if vol is not None and vol < MIN_VOLUME_RATIO:
        return AutopilotDecision(
            symbol,
            BLOCK,
            LIQUIDITY_FAILED,
            f"volume_ratio={vol} < floor={MIN_VOLUME_RATIO}",
            row,
        )

    if book is not None:
        # ONE shared account-level exposure authority (not this book's own
        # `open` dict alone): execution.autopilot keeps a separate book
        # (trades.db) this engine has never seen. Checking only `book.open`
        # here let this engine double up a symbol, blow the combined
        # position cap, or ignore combined sector concentration whenever the
        # legacy engine held positions of its own. This is an early probe
        # (qty not sized yet); the final re-check happens under
        # account_mutation_lock() right before the position is actually
        # opened in run_reco_paper_cycle().
        from risk.portfolio_risk import account_exposure_gate
        if not isolated_book:
            gate = account_exposure_gate(symbol, sector=str(row.get("sector") or ""))
            if not gate["ok"]:
                kind = BLOCK if gate["reason_code"] == DUPLICATE_POSITION else PORTFOLIO_BLOCK
                return AutopilotDecision(symbol, kind, gate["reason_code"], gate["detail"], row)

        from research.intelligence.schemas import TradeIntent
        ident = _identity()
        probe = TradeIntent(
            strategy_id=ident["strategy_id"],
            strategy_version=int(ident.get("strategy_version") or 1),
            rules_hash=str(ident.get("rules_hash") or ""),
            data_snapshot_id=str((workspace or {}).get("scan_scanned_at") or "reco"),
            source="selection_authority",
            event_ts=(now or datetime.now(timezone.utc)).isoformat(),
            symbol=symbol,
            intended_entry=entry,
            intended_risk_pct=_risk_pct_for(card),
            stop_price=stop,
            target_price=target,
            holding_horizon_days=HOLD_DAYS,
        )
        try:
            from research.intelligence.runtime import portfolio_gate as PG
            cfg = SimpleNamespace(
                max_family_risk_pct=2.5,
                max_cluster_risk_pct=3.0,
            )
            gate = PG.check(
                probe,
                family=str(row.get("sector") or ""),
                book=book,
                family_risk=dict(family_risk or {}),
                cluster_risk=dict(cluster_risk or {}),
                cluster_of=str(row.get("sector") or ""),
                cfg=cfg,
                regime=regime,
                data_ok=True,
                reconciled=True,
            )
            if not gate.ok:
                mapped = {
                    "DUPLICATE_SYMBOL": DUPLICATE_POSITION,
                    "FAMILY_CAP": SECTOR_CAP,
                    "CLUSTER_CAP": CORRELATION_CAP,
                    "MAX_POSITIONS": MAX_POSITIONS,
                    "REGIME_STANDDOWN": REGIME_STANDDOWN,
                    "NO_DATA": MARKET_NOT_READY,
                    "UNRECONCILED": UNRECONCILED,
                }.get(gate.reason_code, gate.reason_code or PORTFOLIO_BLOCK)
                kind = PORTFOLIO_BLOCK if mapped in {
                    SECTOR_CAP, CORRELATION_CAP, MAX_POSITIONS, MAX_PORTFOLIO_RISK,
                    UNRECONCILED, PORTFOLIO_GATE_ERROR,
                } else BLOCK
                return AutopilotDecision(symbol, kind, mapped, gate.detail, row)
        except Exception as exc:
            return AutopilotDecision(
                symbol, PORTFOLIO_BLOCK, PORTFOLIO_GATE_ERROR,
                str(exc)[:200], row,
            )

        from research.intelligence.runtime.position_sizing import size_long_cash
        from risk.portfolio_risk import _max_position_pct as _account_position_pct
        from risk.portfolio_risk import _risk_per_trade_pct as _account_risk_pct
        risk_capital = getattr(book, "risk_capital", None)
        risk_fraction = float(getattr(book, "risk_per_trade_pct", 0.01) or 0.01)
        position_fraction = float(getattr(book, "max_position_pct", 0.10) or 0.10)
        if not isolated_book:
            risk_fraction = min(risk_fraction, _account_risk_pct())
            position_fraction = min(position_fraction, _account_position_pct())
        # Size INSIDE the account's configured caps, never only the book's: a
        # stricter account setting must shrink the trade, not let the shared
        # gate refuse a quantity the engine could have reduced (QT-C2-10).
        sizing = size_long_cash(
            capital=float(
                risk_capital() if callable(risk_capital)
                else getattr(book, "capital", 0.0) or 0.0
            ),
            entry=fill_px,
            stop=stop,
            requested_risk_pct=_risk_pct_for(card),
            max_risk_fraction=risk_fraction,
            max_position_fraction=position_fraction,
            slippage_bps=float(getattr(book, "slippage_bps", 0.0) or 0.0),
        )
        if not sizing.ok:
            code = {
                "INVALID_ENTRY_STOP": INVALID_STOP,
                "INVALID_EFFECTIVE_RISK": INVALID_STOP,
                "NON_POSITIVE_CAPITAL": INSUFFICIENT_CAPITAL,
                "RISK_BUDGET_TOO_SMALL": INSUFFICIENT_CAPITAL,
                "POSITION_CAP_TOO_SMALL": PER_NAME_CAP,
                "QUANTITY_EXCEEDS_APPROVED_LIMIT": PER_NAME_CAP,
            }.get(sizing.reason_code, INSUFFICIENT_CAPITAL)
            return AutopilotDecision(symbol, PORTFOLIO_BLOCK, code, sizing.reason_code, row)
        # Combined (not just-this-book) open-risk-cap check, now that the
        # real sized quantity is known. Same account_exposure_gate() used
        # above -- the final, race-closing re-check happens again under
        # account_mutation_lock() in run_reco_paper_cycle() right before the
        # position is actually opened.
        try:
            book_capital = float(book.risk_capital()) if hasattr(book, "risk_capital") else None
        except Exception:
            book_capital = None
        if not isolated_book:
            gate = account_exposure_gate(
                symbol, qty=int(sizing.quantity), entry=float(sizing.effective_entry),
                stop=float(stop), sector=str(row.get("sector") or ""), capital_base=book_capital,
            )
            if not gate["ok"]:
                kind = BLOCK if gate["reason_code"] == DUPLICATE_POSITION else PORTFOLIO_BLOCK
                return AutopilotDecision(symbol, kind, gate["reason_code"], gate["detail"], row)
        cap = float(getattr(book, "capital", 0.0) or 0.0)
        cash = cap + float(getattr(book, "realized_pnl", 0.0) or 0.0)
        notional = sizing.effective_entry * sizing.quantity
        if notional > cash + 1e-6:
            return AutopilotDecision(
                symbol, PORTFOLIO_BLOCK, INSUFFICIENT_CAPITAL,
                f"need {notional:.0f} have {cash:.0f}", row,
            )
        row["approved_quantity"] = int(sizing.quantity)
        row["approved_risk_pct"] = float(sizing.actual_risk_pct)

    row["entry"] = entry
    row["stop"] = stop
    row["target"] = target
    score = selection_score(row, policy, use_challenger=False) if isolated_book else selection_score(row, policy)
    return AutopilotDecision(
        symbol, ENTER_NOW, "ELIGIBLE", "passed all gates", row,
        selection_score=score,
        policy_effect=str(policy.get("final_effect") or "NEUTRAL"),
    )


def evaluate_selection_candidate(
    card: Mapping[str, Any],
    *,
    book=None,
    workspace: Mapping[str, Any] | None = None,
    now: datetime | None = None,
    entries_allowed: bool = True,
    entry_block_reason: str = "",
    paper_enabled: bool = True,
    regime: str = "RISK_ON",
    policy_path=None,
    policies: Sequence[Mapping[str, Any]] | None = None,
    enforce_history: bool | None = None,
    family_risk: dict | None = None,
    cluster_risk: dict | None = None,
    evolution_policy: Mapping[str, Any] | None = None,
    isolated_book: bool = False,
) -> AutopilotDecision:
    """Canonical selection-thesis evaluation without execution.

    Current best-trade discovery, historical PIT replay and present paper
    trading all call this seam. enforce_history=False is reserved for
    discovery/replay because those lanes produce the prerequisite historical
    evidence; PAPER_FORWARD uses the production default (history gate on).
    """
    from product.decision_context import snapshot
    from product.evidence_policy_engine import evaluate_policies

    ctx = snapshot(card, book=book, regime=regime)
    merged = dict(card)
    for key, value in ctx.items():
        if key == "methods":
            continue
        merged.setdefault(key, value)
    policy = evaluate_policies(
        merged,
        policies=policies,
        path=policy_path,
        regime=regime,
        book=book,
        enforce_history=enforce_history,
        **({"isolated_historical_comparison": True} if isolated_book else {}),
    )
    decision = evaluate_candidate(
        merged,
        book=book,
        entries_allowed=entries_allowed,
        entry_block_reason=entry_block_reason,
        paper_enabled=paper_enabled,
        workspace=workspace,
        now=now,
        regime=regime,
        policy=policy,
        family_risk=family_risk,
        cluster_risk=cluster_risk,
        **({"isolated_book": True} if isolated_book else {}),
    )
    return _decorate(decision, policy=policy, context=ctx, evolution_policy=evolution_policy,
                     use_challenger=not isolated_book)


def _canonical_decision(decision: AutopilotDecision, *, as_of: str, snapshot_id: str):
    """The canonical Decision behind this autopilot decision.

    Built through the one adapter rather than re-reading card keys here, so the
    decision the paper book records is the same object the desk published and
    the UI explained. Never raises: a paper cycle must not stop because a
    decision could not be canonicalised, it simply records no linkage and its
    outcome cannot become conditional evidence.
    """
    try:
        from product.decision_adapter import decision_from_card
        from product.decision_ranking import decision_context_key
        from product.evidence_class import PAPER_FORWARD

        canonical = decision_from_card(
            decision.card,
            source_scan_id=str(snapshot_id or ""),
            market_state=str(decision.card.get("market_state") or ""),
            sector_state=str(decision.card.get("sector_state") or ""),
            evidence_class=PAPER_FORWARD,
            generated_at=str(snapshot_id or as_of or ""),
        )
        try:
            from dataclasses import replace
            from product.trading_thesis import manifest as thesis_manifest
            canonical = replace(
                canonical,
                provenance={
                    **dict(canonical.provenance or {}),
                    "thesis_hash": str(thesis_manifest().get("thesis_hash") or ""),
                },
            )
        except Exception:
            pass
        try:
            from product.evidence_intelligence import enrich
            canonical = enrich(canonical)
        except Exception:
            pass
        return canonical.decision_id, decision_context_key(canonical)
    except Exception:
        return "", ""


def _decision_fingerprint_evidence(
    decision: AutopilotDecision,
    *,
    as_of: str,
    snapshot_id: str,
    regime: str,
    thesis_hash: str = "",
) -> dict[str, Any]:
    canonical_id, context_key = _canonical_decision(
        decision,
        as_of=as_of,
        snapshot_id=snapshot_id,
    )
    try:
        from product.pit_versions import current_versions
        versions = current_versions().as_dict()
    except Exception:
        versions = {}
    try:
        from product.evidence_class import PAPER_FORWARD
        evidence_class = PAPER_FORWARD
    except Exception:
        evidence_class = "PAPER_FORWARD"
    ctx = dict(decision.context or {})
    card = dict(decision.card or {})
    return {
        **ctx,
        "decision_id": canonical_id,
        "context_key": context_key,
        "symbol": decision.symbol,
        "decision": decision.decision,
        "reason_code": decision.reason_code,
        "entry": _f(card.get("entry") or card.get("entry_price") or card.get("cmp")),
        "stop": _f(card.get("stop") or card.get("stop_price")),
        "target": _f(card.get("target") or card.get("target_price")),
        "setup_label": card.get("setup_label") or card.get("primary_thesis"),
        "sector": card.get("sector"),
        "regime": regime,
        "selection_score": decision.selection_score,
        "policy_effect": decision.policy_effect,
        "portfolio": decision.portfolio or ctx.get("portfolio"),
        "rules_hash": _identity().get("rules_hash"),
        "thesis_hash": str(thesis_hash or card.get("thesis_hash") or ""),
        "calibration_snapshot_id": str(
            card.get("calibration_snapshot_id")
            or ctx.get("calibration_snapshot_id")
            or ""
        ),
        "data_snapshot_id": str(snapshot_id or ""),
        "source_scan_id": str(snapshot_id or ""),
        "evidence_class": evidence_class,
        "versions": versions,
        "evolution_policy_id": decision.evolution_policy_id,
        "evolution_policy_version": decision.evolution_policy_version,
        "evolution_policy_status": decision.evolution_policy_status,
        "evolution_policy_fingerprint": decision.evolution_policy_fingerprint,
        "champion_policy_id": (
            decision.evolution_policy_id
            if decision.evolution_policy_status == "CHAMPION"
            else ""
        ),
    }



def _freeze_taken_decision(
    decision: AutopilotDecision,
    *,
    as_of: str,
    snapshot_id: str,
    regime: str,
    thesis_hash: str = "",
) -> dict[str, Any]:
    from product.decision_freeze import freeze

    evidence = _decision_fingerprint_evidence(
        decision,
        as_of=as_of,
        snapshot_id=snapshot_id,
        regime=regime,
        thesis_hash=thesis_hash,
    )
    frozen = freeze(evidence)
    decision.freeze_id = str(frozen.get("freeze_id") or "")
    decision.evidence_fingerprint = str(frozen.get("fingerprint") or "")
    return frozen



def executable_entry(card: dict) -> float:
    """The paper fill price: max(card entry, last traded price) — a buy-stop fills at the trigger or worse, never
    better than the market offered (TradeContract PAPER_PRODUCTION_EOD). decide() already refused a price outside
    the band, so this is at most ENTRY_FILL_TOLERANCE above the entry."""
    entry = _f(card.get("entry")) or _f(card.get("entry_price"))
    last = _f(card.get("cmp")) or _f(card.get("price"))
    if entry is None or entry <= 0:
        return float(last or 0.0)
    if last is not None and 0 < last < float("inf") and last <= entry * (1.0 + ENTRY_FILL_TOLERANCE):
        return float(max(entry, last))
    return float(entry)


def _intent_for(decision: AutopilotDecision, *, as_of: str, snapshot_id: str):
    from research.intelligence.schemas import TradeIntent
    ident = _identity()
    card = decision.card
    decision_id, context_key = _canonical_decision(
        decision, as_of=as_of, snapshot_id=snapshot_id
    )
    return TradeIntent(
        strategy_id=ident["strategy_id"],
        strategy_version=int(ident.get("strategy_version") or 1),
        rules_hash=str(ident.get("rules_hash") or ""),
        data_snapshot_id=snapshot_id or "reco",
        source="selection_authority",
        event_ts=as_of,
        cycle_id=f"reco:{as_of}",
        symbol=decision.symbol,
        intended_entry=executable_entry(card),
        intended_risk_pct=_risk_pct_for(card),
        stop_price=float(_f(card.get("stop")) or 0.0),
        target_price=float(_f(card.get("target")) or 0.0),
        holding_horizon_days=HOLD_DAYS,
        target_portfolio_id=f"reco-portfolio:{snapshot_id}",
        target_position_id=f"reco-position:{decision.symbol}:{snapshot_id}",
        current_quantity=0,
        desired_quantity=int(_f(card.get("approved_quantity")) or 0),
        required_quantity=int(_f(card.get("approved_quantity")) or 0),
        entry_rule="recommendation_entry",
        stop_rule="recommendation_stop",
        exit_rule="recommendation_target",
        reasons=(decision.reason_code, str(card.get("primary_thesis") or "")),
        decision_id=decision_id,
        context_key=context_key,
    )


def execute_paper_decision(decision: AutopilotDecision, *, book, as_of: str, snapshot_id: str, runtime_state=None):
    """Paper venue only. Live adapter is a separate class and stays locked."""
    intent = _intent_for(decision, as_of=as_of, snapshot_id=snapshot_id)
    decision.intent = intent
    store = getattr(getattr(book, "_pipeline", None), "events", None)
    if store is not None and hasattr(store, "append"):
        try:
            store.append(intent)
        except Exception:
            pass
    if hasattr(book, "open_intent"):
        return book.open_intent(intent, date=as_of)
    return book.open_position(
        intent.strategy_id,
        intent.symbol,
        float(intent.intended_entry),
        float(intent.stop_price),
        float(intent.target_price),
        as_of,
        int(intent.holding_horizon_days),
        risk_pct_of_capital=float(intent.intended_risk_pct),
        decision_id=str(getattr(intent, "decision_id", "") or ""),
        paper_intent_id=str(getattr(intent, "record_id", "") or ""),
        context_key=str(getattr(intent, "context_key", "") or ""),
    )


def _execute(decision: AutopilotDecision, *, book, as_of: str, snapshot_id: str, runtime_state=None):
    from product.execution_adapter import default_adapter
    return default_adapter(live=False).submit(
        decision, book=book, as_of=as_of, snapshot_id=snapshot_id,
    )


def run_reco_paper_cycle(*args, **kwargs):
    """One paper cycle inside ONE evidence-read batch (8 Dec perf).

    Each frozen decision reads the prior analogue corpus with its own point-in-time cutoff. Without a
    batch every decision re-loaded and JSON-decoded the whole settled corpus (offline profile of 7 Dec:
    93 decisions, 474 s of a 519 s cycle). Inside the batch the corpus is decoded once and each cutoff
    takes its exact SQL prefix (``product.evidence_intelligence._batch_full_corpus``); results are
    identical, and the batch is discarded when the cycle ends so the next cycle sees new evidence.
    """
    from product.evidence_intelligence import evidence_read_batch
    now = kwargs.get("now")
    day = str(kwargs.get("as_of") or (now or datetime.now(timezone.utc)).date().isoformat())
    token = _PARTICIPATION_MULTIPLIER.set(_participation_multiplier(day))
    try:
        with evidence_read_batch():
            return _run_reco_paper_cycle(*args, **kwargs)
    finally:
        _PARTICIPATION_MULTIPLIER.reset(token)


def previous_close_gate(payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Price-data gate for every NEW risk-increasing paper entry: equities, options and futures (owner 20-21 Dec).

    Blocks when the history level cannot be read (UNKNOWN), when history exists but is not usable for the
    current session (STALE), when the latest session is a permitted-source session still VENDOR_PROVISIONAL or
    REJECTED (its close is not the exchange's official close), or when the scan behind these recommendations was
    ranked on provisional closes (PRELIMINARY_RANKING). A runtime with no history at all is blocked upstream
    (PAPER_CYCLE: NO_DATA_SNAPSHOT; scans need current history). Exits, monitoring and reconciliation are never
    gated here."""
    try:
        from data.bhavcopy_runtime import official_history_freshness
        fresh = official_history_freshness(require_store=False)
    except Exception as exc:
        return {"entries_allowed": False, "level": "UNKNOWN",
                "reason": f"{MARKET_NOT_READY}: price-data state UNKNOWN ({type(exc).__name__}); new entries wait"}
    level = str(fresh.get("level") or "")
    if level in ("VENDOR_PROVISIONAL", "REJECTED"):
        return {"entries_allowed": False, "level": level,
                "reason": f"{PREVIOUS_CLOSE_UNCONFIRMED}: the previous session's close is {level}; "
                          "new entries wait for the confirmed close (after 09:20 IST)"}
    if level not in ("", "MISSING") and fresh.get("usable_for_scan") is False:
        return {"entries_allowed": False, "level": "STALE",
                "reason": f"{MARKET_NOT_READY}: price history is STALE "
                          f"({fresh.get('available_session')} < {fresh.get('expected_latest_completed_session')})"}
    scan_level = str(((payload or {}).get("provenance") or {}).get("history_level") or "")
    if scan_level in ("VENDOR_PROVISIONAL", "UNKNOWN"):
        return {"entries_allowed": False, "level": scan_level,
                "reason": f"{PRELIMINARY_RANKING}: these recommendations were ranked on {scan_level} closes; "
                          "a scan on confirmed closes is required before new entries"}
    return {"entries_allowed": True, "level": level or "UNKNOWN", "reason": ""}


def _run_reco_paper_cycle(
    *,
    book,
    workspace: Mapping[str, Any] | None = None,
    cards: Sequence[Mapping[str, Any]] | None = None,
    as_of: str = "",
    now: datetime | None = None,
    entries_allowed: bool = True,
    entry_block_reason: str = "",
    session_phase: str = "",
    paper_enabled: bool = True,
    regime: str = "RISK_ON",
    persist_journal: bool = True,
    max_new: int = 3,
    policy_path=None,
    policies: Sequence[Mapping[str, Any]] | None = None,
    enforce_history: bool | None = None,
    scan_records: Sequence[Mapping[str, Any]] | None = None,
    durable_book_save=None,
) -> dict[str, Any]:
    """Consume saved recommendations and open paper positions for ENTER_NOW names.

    Does not mock or bypass risk. Returns a cycle dict the supervisor can merge.
    """
    from product.autopilot_journal import flatten_cards, record_cycle

    clock = now or datetime.now(timezone.utc)
    day = as_of or clock.date().isoformat()
    ident = _identity()
    try:
        from product.trading_thesis import manifest as thesis_manifest
        thesis = thesis_manifest()
    except Exception:
        thesis = {}
    payload = dict(workspace or {})
    if cards is None:
        if not payload:
            # load_recommendations() already fails closed to None for the normal
            # "no file yet" / corrupt-JSON / schema-mismatch cases -- it never
            # raises for those. Do NOT also swallow a genuine exception here
            # (e.g. a broken import, a real code bug): callers of
            # run_reco_paper_cycle (research/autonomy/jobs.py,
            # research/autonomy/paper_cycle_truth.py) are specifically built to
            # catch that and classify it as a system/execution failure rather
            # than a quiet no-opportunity day. Catching it here first used to
            # turn a provider/code failure into an indistinguishable
            # NO_ELIGIBLE_TRADE cycle with an empty card_list -- exactly the
            # "system failure disguised as a valid decision" this pipeline is
            # supposed to prevent.
            from product.recommendations_store import load_recommendations
            payload = load_recommendations() or {}
        card_list = flatten_cards(payload)
    else:
        card_list = [dict(c) for c in cards if isinstance(c, Mapping)]
    try:            # registered discovered strategies: tag desk cards a lead picked (the desk's plan is kept)
        from product.discovered_strategies import load_condition_leads, load_leads, tag_cards, tag_condition_cards
        tag_cards(card_list, load_leads(day))
        cond_leads = load_condition_leads()
        if cond_leads:
            from data import bhavcopy_store as _store
            tag_condition_cards(card_list, cond_leads, lambda sym: _store.get_ohlcv(sym, tradable_only=False), session=day)
    except Exception:
        pass

    evolution_population: dict[str, Any] = {}
    evolution_champion: dict[str, Any] | None = None
    evolution_error = ""
    try:
        from product.evolution import policy_registry as evolution_registry

        evolution_population = evolution_registry.ensure_seed_population(
            evolution_registry.EQUITY
        )
        evolution_champion = dict(evolution_population.get("champion") or {})
    except Exception as exc:
        # Evolution may never become a new failure mode for the existing PAPER
        # engine. Falling back to neutral production scoring is safe; surface
        # the failure explicitly in the cycle instead of silently pretending a
        # promoted policy controlled the decision.
        evolution_error = f"{type(exc).__name__}: {exc}"[:240]
        evolution_champion = None

    decisions: list[AutopilotDecision] = []
    taken: list[dict[str, Any]] = []
    rejections: list[dict[str, Any]] = []
    waits: list[dict[str, Any]] = []
    not_surfaced: list[dict[str, Any]] = []
    opened: list[Any] = []
    family_risk, cluster_risk = carried_sector_risk(book)
    cycle_reasons: list[str] = []

    if not paper_enabled:
        cycle_reasons.append(PAPER_TRADING_DISABLED)
    close_gate = previous_close_gate(payload)
    if entries_allowed and not close_gate["entries_allowed"]:
        # New entries wait for confirmed closes; open positions keep their monitoring and exits unchanged.
        entries_allowed, entry_block_reason = False, close_gate["reason"]
    if entries_allowed and _PARTICIPATION_MULTIPLIER.get() <= 0.0:
        # Opt-in participation governor: the absolute evidence does not authorise new entries (exits unchanged).
        entries_allowed, entry_block_reason = False, PARTICIPATION_ABSTAIN
    if not entries_allowed:
        cycle_reasons.append(str(entry_block_reason or OUTSIDE_ENTRY_WINDOW))
    if payload and reco_is_stale(payload, now=clock):
        cycle_reasons.append(STALE_RECOMMENDATION)
    if not card_list and not cycle_reasons:
        cycle_reasons.append(NOT_SURFACED)

    def _freeze(decision: AutopilotDecision, *, group: str = "") -> None:
        try:
            from product.decision_taxonomy import is_non_judgment
            from product.counterfactual_learning import freeze_decision
            if is_non_judgment(decision.decision, decision.reason_code):
                return
            evidence = _decision_fingerprint_evidence(
                decision,
                as_of=day,
                snapshot_id=str(payload.get("scan_scanned_at") or day),
                regime=regime,
                thesis_hash=str(thesis.get("thesis_hash") or ""),
            )
            evidence.update({
                "group": group or decision.group,
                "detail": decision.detail,
                "why": decision.why,
            })
            frozen = freeze_decision(
                symbol=decision.symbol,
                reason_code=decision.reason_code,
                decision=decision.decision,
                entry=_f(decision.card.get("entry")),
                stop=_f(decision.card.get("stop")),
                target=_f(decision.card.get("target")),
                as_of=day,
                evidence=evidence,
            )
            decision.freeze_id = str(
                frozen.get("canonical_freeze_id")
                or frozen.get("counterfactual_id")
                or ""
            )
            decision.evidence_fingerprint = str(frozen.get("decision_fingerprint") or "")
            # _decision_fingerprint_evidence built (and enrich() froze) the
            # canonical Decision: its id names that feature observation (QT-06).
            decision.feature_decision_id = str(evidence.get("decision_id") or "")
            decision.feature_scan_id = str(payload.get("scan_scanned_at") or day)
        except Exception as exc:
            from product.counterfactual_learning import note_recording_failure
            note_recording_failure("decision freeze", str(getattr(decision, "symbol", "") or ""), exc)

    ranked: list[tuple[float, AutopilotDecision]] = []
    certified = _current_scan_certificate(payload) if cards is None else None
    for card in card_list:
        card = _withdraw_uncertified(dict(card), certified)
        card.pop("lane", None)
        card.pop("exploration_risk_pct", None)
        decision = evaluate_selection_candidate(
            card,
            book=book,
            workspace=payload or None,
            now=clock,
            entries_allowed=entries_allowed,
            entry_block_reason=entry_block_reason,
            paper_enabled=paper_enabled,
            regime=regime,
            policy_path=policy_path,
            policies=policies,
            enforce_history=enforce_history,
            family_risk=family_risk,
            cluster_risk=cluster_risk,
            evolution_policy=evolution_champion,
        )
        decisions.append(decision)
        from product.decision_taxonomy import is_non_judgment
        if is_non_judgment(decision.decision, decision.reason_code):
            continue
        if decision.decision == ENTER_NOW:
            ranked.append((float(decision.selection_score or 0.0), decision))
        elif decision.decision == WAIT:
            _freeze(decision, group="RECOMMENDED_BUT_NOT_FILLED")
            waits.append(decision.as_dict())
        else:
            _freeze(decision, group="REJECTED")
            rejections.append(decision.as_dict())

    explorers: list = []
    if entries_allowed and paper_enabled:
        # An independent lane: it no longer waits for the production ranking to come up empty.
        explorers = _exploration_picks(
            decisions, day=day, lane=_adaptive_lane(payload), exclude=[d.symbol for _, d in ranked],
            armed=_armed_reader(payload, now=clock),
            evaluate=lambda c: evaluate_selection_candidate(
                c, book=book, workspace=payload or None, now=clock,
                entries_allowed=entries_allowed, entry_block_reason=entry_block_reason,
                paper_enabled=paper_enabled, regime=regime, policy_path=policy_path,
                # The tagged probe alone skips the history-first gate (see
                # _EXPLORABLE_REASONS); every other gate still runs.
                policies=policies, enforce_history=False,
                family_risk=family_risk, cluster_risk=cluster_risk,
                evolution_policy=evolution_champion,
            ),
        )
        ranked.extend((float(e.selection_score or 0.0), e) for e in explorers)

    # Validated entries keep priority for slots and risk; exploration entries follow.
    ranked.sort(key=lambda item: (str((item[1].card or {}).get("lane") or "") == EXPLORATION, -item[0], item[1].symbol))
    individual_decisions_by_symbol = {
        decision.symbol: decision.as_dict() for decision in decisions
    }

    # Compute the point-in-time correlation matrix once and use the SAME
    # matrix for the Champion portfolio authority and the deferred Challenger
    # replay. This avoids a later research worker re-reading newer bars.
    frozen_correlations: dict[str, float] = {}
    try:
        from product.pit_correlation import correlations_for_candidates

        held_symbols = [
            str(getattr(pos, "symbol", "") or "").upper()
            for pos in (getattr(book, "open", {}) or {}).values()
            if str(getattr(pos, "symbol", "") or "").strip()
        ]
        correlation_cards = _correlation_cards_from_canonical_eligibility(decisions)
        for explorer in explorers:
            correlation_cards.append(explorer.card)
        corr_meta = correlations_for_candidates(
            correlation_cards,
            held_symbols=held_symbols,
        )
        frozen_correlations = {
            str(k): float(v)
            for k, v in dict(corr_meta.get("correlations") or {}).items()
        }
    except Exception:
        frozen_correlations = {}

    try:
        from product.portfolio_selection_authority import apply_portfolio_authority
        ranked, diverted = apply_portfolio_authority(
            ranked, book=book, max_new=max_new, regime=regime,
            correlations=frozen_correlations,
        )
        for decision in diverted:
            if str(getattr(decision, "decision", "")) == WAIT:
                _freeze(decision, group="RECOMMENDED_BUT_NOT_FILLED")
                row = decision.as_dict() if hasattr(decision, "as_dict") else dict(decision)
                waits.append(row)
            else:
                _freeze(decision, group="REJECTED")
                row = decision.as_dict() if hasattr(decision, "as_dict") else dict(decision)
                rejections.append(row)
    except Exception as exc:
        # Portfolio authority is part of the execution gate, not optional
        # enrichment. Never fall through to opening positions if it fails.
        raise RuntimeError(f"portfolio selection authority failed: {exc}") from exc
    # Evolution research is now fully detached from the PAPER transaction.
    # Before mutation we only freeze/persist immutable inputs. No Challenger
    # evaluator is invoked here. The work item remains PREPARED until the
    # outer PAPER owner durably saves the book after this function returns.
    evolution_bundle: dict[str, Any] | None = None
    evolution_deferred_work_id = ""
    if evolution_champion and card_list:
        try:
            from product.evolution import policy_registry as evolution_registry
            from product.evolution import tournament as evolution_tournament_engine
            from product.evolution.deferred_work import prepare_work

            champion_decisions_by_symbol = {
                decision.symbol: decision.as_dict() for decision in decisions
            }
            evolution_bundle = evolution_tournament_engine.freeze_premutation_bundle(
                card_list,
                champion_decisions_by_symbol,
                champion_policy_id=str(evolution_champion.get("policy_id") or ""),
                domain=evolution_registry.EQUITY,
                book=book,
                regime=regime,
                as_of=day,
            )
            challenger_manifests = evolution_registry.active_challengers(
                evolution_registry.EQUITY
            )
            pre_book_snapshot = (
                dict(book.snapshot())
                if book is not None and hasattr(book, "snapshot")
                else {}
            )
            held_sector_by_symbol = {
                str(getattr(pos, "symbol", "") or "").upper(): str(
                    getattr(pos, "sector", "") or ""
                )
                for pos in (getattr(book, "open", {}) or {}).values()
                if str(getattr(pos, "symbol", "") or "").strip()
            }
            prepared = prepare_work(
                bundle=evolution_bundle,
                champion_policy_fingerprint=evolution_registry.policy_manifest_fingerprint(
                    evolution_champion
                ),
                challenger_policies=challenger_manifests,
                individual_decisions_by_symbol=individual_decisions_by_symbol,
                pre_mutation_book_snapshot=pre_book_snapshot,
                held_sector_by_symbol=held_sector_by_symbol,
                correlations=frozen_correlations,
                max_new=max_new,
                regime=regime,
            )
            evolution_deferred_work_id = str(prepared.get("work_id") or "")
        except Exception as exc:
            # Research preparation failure is visible but can never block the
            # already-decided Champion PAPER path.
            evolution_error = f"{type(exc).__name__}: {exc}"[:240]
            evolution_bundle = None
            evolution_deferred_work_id = ""

    snapshot_id = str(payload.get("scan_scanned_at") or day)
    entered = 0
    for _score, decision in ranked:
        if entered >= int(max_new):
            decision.decision = NO_TRADE
            decision.reason_code = NO_TRADE
            decision.detail = "not top-of-the-top this cycle"
            _freeze(decision, group="REJECTED")
            leftover = dict(decision.as_dict())
            leftover["group"] = "REJECTED"
            rejections.append(leftover)
            continue

        # Every BUY must have a durable immutable fingerprint before the
        # PaperBook can be mutated. Identity/provenance failure is therefore a
        # real safety block, not a warning attached after the fill.
        try:
            _freeze_taken_decision(
                decision,
                as_of=day,
                snapshot_id=snapshot_id,
                regime=regime,
                thesis_hash=str(thesis.get("thesis_hash") or ""),
            )
        except Exception as exc:
            if DECISION_FINGERPRINT_FAILED not in cycle_reasons:
                cycle_reasons.append(DECISION_FINGERPRINT_FAILED)
            fail = decision.as_dict()
            fail["decision"] = BLOCK
            fail["reason_code"] = DECISION_FINGERPRINT_FAILED
            fail["detail"] = f"{type(exc).__name__}: {exc}"[:200]
            fail["group"] = "REJECTED"
            rejections.append(fail)
            continue

        # Final cross-process re-check + mutation, under ONE lock shared with
        # execution.autopilot. evaluate_candidate()'s account_exposure_gate()
        # probes above ran before this trade's slot in the cycle was decided
        # and without any mutual exclusion -- the legacy engine could still
        # have opened this exact symbol (or pushed the account to its
        # position/risk cap) in the gap since then. Re-validating with the
        # real approved qty/entry/stop WHILE holding the lock is what
        # actually closes the race, not the earlier unlocked probes.
        from risk.portfolio_risk import account_exposure_gate, account_mutation_lock
        in_lock_saved = True
        with account_mutation_lock():
            if (certified is not None
                    and str((decision.card or {}).get("lane") or "") != EXPLORATION
                    and str(decision.symbol or "").upper() not in _current_scan_certificate(payload)):
                # The certificate read before ranking can be superseded by a scan
                # published mid-cycle. Re-read it here, at the linearization point
                # of the entry: a production open happens only while the CURRENT
                # authoritative scan still certifies this BUY (overnight review E-02).
                fail = decision.as_dict()
                fail["decision"] = BLOCK
                fail["reason_code"] = EVIDENCE_WITHDRAWN
                fail["detail"] = "the current scan no longer certifies this BUY at execution time"
                fail["group"] = "REJECTED"
                rejections.append(fail)
                continue
            # Sector and correlated-pair concentration on the sized entry (product.book_risk), checked before the
            # exploration slot is reserved so a refused trade never spends one.
            try:
                from product.book_risk import concentration_gate
                conc = concentration_gate(
                    decision.card or {}, list((getattr(book, "open", {}) or {}).values()),
                    capital=float(book.risk_capital() if hasattr(book, "risk_capital") else getattr(book, "capital", 0.0) or 0.0),
                    correlations=frozen_correlations,
                )
            except Exception as exc:
                conc = {"ok": False, "reason_code": PORTFOLIO_GATE_ERROR, "detail": f"{type(exc).__name__}: {exc}"[:200]}
            if not conc["ok"]:
                fail = decision.as_dict()
                fail["decision"] = PORTFOLIO_BLOCK
                fail["reason_code"] = conc["reason_code"]
                fail["detail"] = conc["detail"]
                fail["group"] = "REJECTED"
                rejections.append(fail)
                continue
            try:
                book_capital = float(book.risk_capital()) if hasattr(book, "risk_capital") else None
            except Exception:
                book_capital = None
            gate = account_exposure_gate(
                decision.symbol,
                qty=int(_f(decision.card.get("approved_quantity")) or 0),
                entry=float(_f(decision.card.get("entry")) or 0.0),
                stop=float(_f(decision.card.get("stop")) or 0.0),
                sector=str(decision.card.get("sector") or ""),
                capital_base=book_capital,
            )
            if not gate["ok"]:
                fail = decision.as_dict()
                fail["reason_code"] = gate["reason_code"]
                fail["detail"] = gate["detail"]
                fail["group"] = "REJECTED"
                rejections.append(fail)
                continue
            if str((decision.card or {}).get("lane") or "") == EXPLORATION:
                # Re-check and reserve the day's exploration slot under the lock,
                # before the fill: the quota can neither be raced nor lost.
                bucket = str((decision.card or {}).get("exploration_bucket") or "")
                cap = dict(EXPLORATION_ALLOCATION).get(bucket)
                if (len(_exploration_taken(day)) >= exploration_max_per_day()
                        or (cap is not None and _bucket_counts(day).get(bucket, 0) >= cap)
                        or not _record_exploration(day, decision.symbol, bucket=bucket)):
                    fail = decision.as_dict()
                    fail["decision"] = BLOCK
                    fail["reason_code"] = "EXPLORATION_QUOTA_UNAVAILABLE"
                    fail["detail"] = "exploration slot already used today, or the quota could not be recorded"
                    fail["group"] = "REJECTED"
                    rejections.append(fail)
                    continue
            try:
                pos = _execute(decision, book=book, as_of=day, snapshot_id=snapshot_id)
            except Exception as exc:
                # Adapter/book mutation may already have partially happened. Abort
                # the slot so the outer exactly-once job boundary can retire it
                # fail-closed instead of continuing or replaying an uncertain state.
                raise RuntimeError(
                    f"paper execution mutation failed for {decision.symbol}: {exc}"
                ) from exc
            # Other engines (legacy equity, F&O lane in the market-ops process)
            # read this book from disk for the shared account risk ceiling, so
            # the open must be durable before the lock is released.
            if pos is not None and durable_book_save is not None:
                try:
                    pos.sector = str(decision.card.get("sector") or "")
                except Exception:
                    pass
                in_lock_saved = _durable_save(durable_book_save) or _durable_save(durable_book_save)
                if not in_lock_saved:
                    # Never release the lock with exposure that exists only in
                    # memory: the other books' risk read is the disk book
                    # (cross-review verification QT-04). A plain PaperBook is
                    # rolled back so memory equals disk; any other book (the
                    # OMS adapter) is retired fail-closed by the job boundary.
                    if not _rollback_open(book, pos):
                        raise RuntimeError(
                            f"paper book durable save failed under the account lock for {decision.symbol}"
                        )
                    fail = decision.as_dict()
                    fail["decision"] = BLOCK
                    fail["reason_code"] = "PAPER_BOOK_PERSISTENCE_FAILED"
                    fail["detail"] = "the open could not be persisted; rolled back before the lock was released"
                    fail["group"] = "REJECTED"
                    rejections.append(fail)
                    break
        if pos is None:
            reason = ""
            refusals = list(getattr(book, "refusals", []) or [])
            if refusals:
                last = refusals[-1]
                reason = last[1] if isinstance(last, (list, tuple)) and len(last) > 1 else str(last)
            mapped = DUPLICATE_POSITION if "already" in reason.lower() else (
                MAX_PORTFOLIO_RISK if "risk" in reason.lower() else (
                    INSUFFICIENT_CAPITAL if "capital" in reason.lower() or "qty" in reason.lower()
                    else "BOOK_REFUSED"
                )
            )
            fail = decision.as_dict()
            fail["reason_code"] = mapped
            fail["detail"] = reason or "book refused"
            rejections.append(fail)
            continue
        entered += 1
        sector = str(decision.card.get("sector") or "")
        try:
            pos.sector = sector
        except Exception:
            pass
        family_risk[sector] = family_risk.get(sector, 0.0) + _risk_pct_for(decision.card)
        cluster_risk[sector] = cluster_risk.get(sector, 0.0) + _risk_pct_for(decision.card)
        opened.append((ENSEMBLE_ID, decision.symbol))
        lane = str((decision.card or {}).get("lane") or "PRODUCTION")
        taken_row = {
            **decision.as_dict(),
            "lane": lane,
            "thesis_hash": str(thesis.get("thesis_hash") or ""),
            "qty": getattr(pos, "qty", None),
            "entry_fill": getattr(pos, "entry_price", None),
            # The paper position's own decision id: the join key from its close
            # back to this entry (forward_soak.attach_closed_trades).
            "paper_decision_id": str(getattr(pos, "decision_id", "") or ""),
            "paper_intent_id": str(getattr(pos, "paper_intent_id", "") or ""),
            "entry_date": str(getattr(pos, "entry_date", "") or day),
            "status": "TAKEN",
            "group": "TAKEN",
        }
        try:
            from product.execution_reality import shadow_for_paper_fill
            shadow = shadow_for_paper_fill(
                qty=taken_row.get("qty"),
                entry=taken_row.get("entry_fill") or taken_row.get("entry"),
                target=taken_row.get("target"),
                stop=taken_row.get("stop"),
            )
            if shadow:
                # Nested analytics only — qty / entry_fill stay the book fill.
                taken_row["execution_reality_shadow"] = shadow
        except Exception:
            pass
        taken.append(taken_row)
        try:
            from product.paper_learning_loop import note_later_entry
            note_later_entry(decision.symbol, path=policy_path, as_of=day)
        except Exception as exc:
            from product.counterfactual_learning import note_recording_failure
            note_recording_failure("later-entry credit", str(decision.symbol), exc)
        if not in_lock_saved:
            # Undurable exposure is invisible to the other books' risk read;
            # open nothing more. The boundary below re-saves and reports.
            break

    # Durability boundary: production supplies brain._save_intel_book here so
    # the real PAPER mutation reaches disk immediately after the mutation loop,
    # before journaling, counterfactual bookkeeping, or any research work.
    # Direct/test callers may omit the callback and retain the old in-memory
    # behavior; their deferred Evolution work remains PREPARED until explicitly
    # released.
    durable_book_saved: bool | None = None
    if durable_book_save is not None:
        try:
            saved = durable_book_save()
            durable_book_saved = saved is not False
        except Exception:
            durable_book_saved = False

        if not durable_book_saved:
            if evolution_deferred_work_id:
                try:
                    from product.evolution.deferred_work import mark_abandoned
                    mark_abandoned(
                        evolution_deferred_work_id,
                        "PAPER_BOOK_PERSISTENCE_FAILED_AFTER_MUTATION",
                    )
                except Exception:
                    pass
            raise RuntimeError(
                "PAPER book durable save failed after recommendation mutation pass"
            )

        if evolution_deferred_work_id:
            from product.evolution.deferred_work import mark_ready
            mark_ready(evolution_deferred_work_id)

    reco_symbols = {str(c.get("symbol") or "").upper() for c in card_list}
    scan_rows = list(scan_records or payload.get("scan_records") or [])
    close_misses = []
    for row in scan_rows:
        if not isinstance(row, Mapping):
            continue
        symbol = str(row.get("symbol") or "").strip().upper()
        if not symbol or symbol in reco_symbols:
            continue
        try:
            score = float(row.get("score") or 0)
        except (TypeError, ValueError):
            score = 0.0
        close_misses.append((score, row, symbol))
    close_misses.sort(key=lambda item: -item[0])
    for _score, row, symbol in close_misses[:20]:
        miss = {
            "symbol": symbol,
            "decision": NOT_SURFACED,
            "reason_code": NOT_SURFACED,
            "group": "NOT_SURFACED",
            "detail": "checked by the scan but not a final recommendation",
            "setup_label": row.get("setup_label") or row.get("classification") or "",
            "sector": row.get("sector") or "",
            "score": row.get("score"),
        }
        not_surfaced.append(miss)
        try:
            from product.counterfactual_learning import freeze_decision
            freeze_decision(
                symbol=symbol,
                reason_code=NOT_SURFACED,
                decision=NOT_SURFACED,
                entry=_f(row.get("price") or row.get("close") or row.get("entry")),
                stop=_f(row.get("stop")),
                target=_f(row.get("target")),
                as_of=day,
                evidence={
                    "group": "NOT_SURFACED",
                    "rules_hash": ident.get("rules_hash"),
                    "regime": regime,
                    "score": row.get("score"),
                    "verdict": row.get("verdict"),
                },
            )
        except Exception as exc:
            from product.counterfactual_learning import note_recording_failure
            note_recording_failure("counterfactual freeze", str(row.get("symbol") or ""), exc)

    final = ENTER_NOW if taken else (WAIT if waits and not rejections else NO_TRADE)
    if not card_list and not taken:
        final = NO_TRADE
    reason_counts: dict[str, int] = {}
    for item in [*rejections, *waits]:
        code = str(item.get("reason_code") or "UNKNOWN")
        reason_counts[code] = reason_counts.get(code, 0) + 1

    summary = (
        f"taken={len(taken)} rejected={len(rejections)} wait={len(waits)} "
        f"seen={len(card_list)} not_surfaced={len(not_surfaced)}"
    )
    from product.live_safety import live_safety_projection

    safety = live_safety_projection()
    cycle = {
        "as_of": day,
        "session_phase": session_phase,
        "paper_enabled": bool(paper_enabled),
        "entries_allowed": bool(entries_allowed),
        "entry_block_reason": entry_block_reason,
        "candidates_seen": len(card_list),
        # Decisions keep ENTER_NOW after a successful paper fill, so adding
        # len(taken) here double-counted every executed candidate in diagnostics.
        "eligible_count": sum(1 for d in decisions if d.decision == ENTER_NOW),
        "taken": taken,
        "rejections": rejections,
        "waits": waits,
        "not_surfaced": not_surfaced,
        "positions_opened": opened,
        "final_decision": final if taken else NO_TRADE,
        "cycle_reasons": cycle_reasons,
        "reason_counts": dict(sorted(reason_counts.items(), key=lambda item: (-item[1], item[0]))),
        "summary": summary,
        "eligibility": "TRADED" if taken else (
            "DATA_UNAVAILABLE" if str(entry_block_reason or "") in {
                "NO_DATA_SNAPSHOT", "DATA_UNAVAILABLE", "MARKET_NOT_READY", "NO_TRUSTED_MARKET_DATA",
            } else
            "BLOCKED_SAFETY" if not entries_allowed or not paper_enabled else "NO_ELIGIBLE_TRADE"
        ),
        "source": "recommendation_selection_authority",
        "adapter": "paper",
        "rules_hash": ident.get("rules_hash"),
        "thesis_hash": str(thesis.get("thesis_hash") or ""),
        "thesis": thesis,
        "execution_reality": {
            "shadow_mode": True,
            "affects_paper_orders": False,
            "engine_version": "1",
            "schema_version": 1,
            "note": "Analytics only. Paper fills remain intended-price until promotion.",
        },
        "regime_intelligence_shadow": None,
        "portfolio_authority": "after_selection_authority",
        "evolution": {
            "champion_policy_id": str((evolution_champion or {}).get("policy_id") or ""),
            "champion_policy_version": int((evolution_champion or {}).get("version") or 0),
            "champion_policy_fingerprint": (
                decisions[0].evolution_policy_fingerprint if decisions else ""
            ),
            "challengers_seeded": len(evolution_population.get("challengers") or []),
            "challengers_evaluated": [],
            "deferred_work_id": evolution_deferred_work_id,
            "deferred_work_status": (
                "READY"
                if evolution_deferred_work_id and durable_book_saved is True
                else "PREPARED"
                if evolution_deferred_work_id
                else "NOT_PREPARED"
            ),
            "paper_book_durable_saved": durable_book_saved,
            "market_snapshot_ids": [
                str((row or {}).get("market_snapshot_id") or "")
                for row in dict((evolution_bundle or {}).get("snapshots") or {}).values()
                if (row or {}).get("market_snapshot_id")
            ],
            "snapshot_state": "PRE_MUTATION_DURABLE_WORK",
            "error": evolution_error,
            "controls_paper_decisions": bool(evolution_champion),
        },
        "cycle_id": f"{day}:{ident.get('rules_hash') or ''}:{clock.isoformat()}",
        **safety,
    }
    try:
        from product.regime_intelligence import shadow_classify
        cycle["regime_intelligence_shadow"] = shadow_classify(
            None, production_regime=str(regime or "RISK_ON"),
        )
    except Exception:
        cycle["regime_intelligence_shadow"] = {"state": "UNKNOWN", "affects_production": False}
    if persist_journal:
        try:
            record_cycle(cycle)
        except Exception:
            pass
        try:
            from product.paper_learning_loop import record_taken_evidence
            record_taken_evidence(taken, as_of=day)
        except Exception:
            pass
        try:
            from product.forward_soak import record_cycle_evidence
            record_cycle_evidence(cycle)
        except Exception:
            pass
    return cycle


def execution_health(
    *,
    autonomy: Mapping[str, Any] | None = None,
    paper: Mapping[str, Any] | None = None,
    workspace: Mapping[str, Any] | None = None,
    journal: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Split health lanes so a green autonomy badge cannot imply paper execution."""
    from product.autopilot_journal import why_no_trade

    autonomy = dict(autonomy or {})
    paper = dict(paper or {})
    workspace = dict(workspace or {})
    why = dict(journal or why_no_trade())
    scheduler_running = bool(autonomy.get("running")) and bool(autonomy.get("process_running", True))
    heartbeat = str(autonomy.get("heartbeat_ist") or "")
    reco_ok = bool(workspace.get("categories") is not None) or bool(workspace.get("available"))
    if "schema_version" in workspace:
        reco_ok = True
    latest = why if why.get("available") else {}
    paper_exec = "UNKNOWN"
    detail = "No autopilot cycle recorded"
    if not paper.get("enabled", True) and "enabled" in paper:
        paper_exec = "BROKEN"
        detail = "Paper trading disabled"
    elif latest:
        if latest.get("taken"):
            paper_exec = "HEALTHY"
            detail = why.get("headline") or "Paper positions opened"
        elif PAPER_TRADING_DISABLED in (latest.get("reasons") or []):
            paper_exec = "BROKEN"
            detail = "Paper auto disabled — eligible recos cannot execute"
        elif not latest.get("entries_allowed", True):
            paper_exec = "WAITING"
            detail = why.get("headline") or "Entries not allowed this session"
        else:
            paper_exec = "WAITING"
            detail = why.get("headline") or "No eligible trade"
    return {
        "why_no_trade": why,
        "lanes": {
            "scanner": "HEALTHY" if workspace.get("scan_scanned_at") or workspace.get("from_saved_market_scan") else "UNKNOWN",
            "recommendations": "HEALTHY" if reco_ok else "MISSING",
            "selection_authority": "HEALTHY" if latest else "WAITING",
            "autonomy_scheduler": "HEALTHY" if scheduler_running else "BROKEN" if heartbeat else "WAITING",
            "paper_execution": paper_exec,
            "exit_supervisor": (
                "HEALTHY" if scheduler_running else "WAITING"
            ),
        },
        "paper_execution_detail": detail,
        "scheduler_running": scheduler_running,
        "heartbeat_ist": heartbeat,
    }
