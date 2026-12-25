"""One canonical, immutable, versioned trade contract and its pure settlement.

Why (25 Dec 2026): the adaptive learner labels a plan with ``core.evaluation_spec.simulate_trade`` over the ten
sessions after the signal, so a buy-stop that first trades on session 2..10 counts as filled, held from the SIGNAL
session (a shorter hold the later it fills). The paper execution that is supposed to take those plans holds an
order for about one session (the scan that produced the plan is replaced by the next scan; an armed buy-stop reads
the last 20 minutes), fills only within 0.1% of the entry, and holds ten sessions from the FILL. A label and an
execution that answer different questions cannot be compared, and a learner taught on one says nothing about the
other.

A :class:`TradeContract` states every rule that decides a result: when the prediction was made, how long the entry
order is valid, the highest acceptable entry, how the fill is priced, what happens on a gap, where the holding
period starts and how long it lasts, stop/target priority, the breakeven trail, costs and sizing. ``settle`` is a
pure function of (contract, bars): no I/O, no clock, no globals beyond the cost model read once when a contract is
built. Each contract carries a stable ``contract_id`` (name/version/hash of every field) so a stored label always
says which rules produced it and labels measured under different contracts are never pooled.

Two named contracts are defined here:

* :data:`RULEBOOK_COUNTERFACTUAL_10D` reproduces ``product.adaptive.service.settle_plan`` exactly (the learner's
  current labels). It is a deliberate counterfactual strategy: "a buy-stop resting ten sessions, held to the tenth
  session after the signal". It stays available, separately identified.
* :data:`PAPER_NEXT_SESSION` matches the paper execution: the order is valid for the next session only, fills at
  the trigger (or the open when it gaps above, up to ``max_entry_pct``), is not placed when the open is already at
  or beyond the target, and is held ``max_hold_sessions`` from the fill.

Nothing here is wired into production; see the integration plan in the report that introduced it.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, replace
from typing import Mapping, Sequence

SCHEMA = "trade-contract/1"

# Outcome statuses. LABEL_STATUSES are real outcomes (a learner may use them); the rest are unknown.
NOT_TRIGGERED = "NOT_TRIGGERED"            # no bar inside the entry validity reached the entry: a real 0R
EXPIRED = "EXPIRED"                        # validity ended unfilled, the price reached the entry only later: a real 0R
GAPPED_PAST_TARGET = "GAPPED_PAST_TARGET"  # the trigger bar opened at/above the target and the policy skips it: 0R
GAPPED_PAST_MAX_ENTRY = "GAPPED_PAST_MAX_ENTRY"  # traded only above the highest acceptable entry: 0R
TARGET, STOP, TIME = "TARGET", "STOP", "TIME"
SCRATCH_AT_FILL = "SCRATCH_AT_FILL"        # filled at/above the target on the fill bar (counterfactual policy only)
MISSING_DATA, INVALID_DATA, INVALID_PLAN = "MISSING_DATA", "INVALID_DATA", "INVALID_PLAN"
NO_FILL_STATUSES = (NOT_TRIGGERED, EXPIRED, GAPPED_PAST_TARGET, GAPPED_PAST_MAX_ENTRY)
FILLED_STATUSES = (TARGET, STOP, TIME, SCRATCH_AT_FILL)
LABEL_STATUSES = NO_FILL_STATUSES + FILLED_STATUSES
UNKNOWN_STATUSES = (MISSING_DATA, INVALID_DATA, INVALID_PLAN)

# Enumerated rule choices.
FILL_STOP_MARKET = "STOP_MARKET"           # fills at max(open, entry) on the first bar whose high reaches the entry
HOLD_FROM_SIGNAL = "SIGNAL"                # the hold window is the n sessions after the prediction session
HOLD_FROM_FILL = "FILL"                    # the hold is n sessions counted from the fill session
GAP_TARGET_SKIP = "SKIP"                   # an order whose fill would be at/above the target is not placed
GAP_TARGET_SCRATCH = "SCRATCH"             # it fills and the target executes at once at the fill (0R gross)


def _round_trip_cost_pct() -> float:
    from core.costs import round_trip_cost_pct
    return float(round_trip_cost_pct("CNC"))


@dataclass(frozen=True)
class TradeContract:
    """Every rule that decides one long buy-stop trade's result. Immutable; build variants with ``derive``."""

    name: str
    version: int
    entry_valid_sessions: int                 # sessions after the prediction session in which the order may fill
    max_entry_pct: float | None               # highest acceptable fill, % above the entry (None = no ceiling)
    fill_rule: str = FILL_STOP_MARKET
    gap_past_target: str = GAP_TARGET_SKIP
    hold_origin: str = HOLD_FROM_FILL
    max_hold_sessions: int = 10
    exits_on_fill_session: bool = True        # False: the fill session is not marked (production paper book)
    stop_before_target: bool = True           # inside one bar the stop is assumed first (conservative)
    gap_aware_exits: bool = True              # an open through the stop/target exits at the open
    breakeven_trigger_pct: float | None = 2.0  # None/0: no trail
    cost_round_trip_pct: float = field(default_factory=_round_trip_cost_pct)
    slippage_pct_per_side: float = 0.0        # extra adverse slippage beyond what the cost model already holds
    risk_pct: float = 0.5                     # sizing: % of capital at risk
    name_cap_pct: float = 10.0                # sizing: max % of capital in one name
    settlement: str = "official_eod_bars"     # which bars settle it (exact exchange sessions, none invented)
    note: str = ""

    def __post_init__(self):
        if not self.name or int(self.version) < 1:
            raise ValueError("a contract needs a name and a version >= 1")
        if int(self.entry_valid_sessions) < 1 or int(self.max_hold_sessions) < 1:
            raise ValueError("entry validity and hold must be at least one session")
        if self.fill_rule != FILL_STOP_MARKET:
            raise ValueError(f"unknown fill rule {self.fill_rule!r}")
        if self.hold_origin not in (HOLD_FROM_SIGNAL, HOLD_FROM_FILL):
            raise ValueError(f"unknown hold origin {self.hold_origin!r}")
        if self.gap_past_target not in (GAP_TARGET_SKIP, GAP_TARGET_SCRATCH):
            raise ValueError(f"unknown gap policy {self.gap_past_target!r}")
        if self.hold_origin == HOLD_FROM_SIGNAL and self.entry_valid_sessions > self.max_hold_sessions:
            raise ValueError("with a signal-origin hold the entry cannot stay valid past the hold window")
        if self.hold_origin == HOLD_FROM_SIGNAL and not self.exits_on_fill_session:
            raise ValueError("a signal-origin hold always judges the fill session")
        for v in (self.cost_round_trip_pct, self.slippage_pct_per_side, self.risk_pct, self.name_cap_pct):
            if not (isinstance(v, (int, float)) and math.isfinite(v) and v >= 0):
                raise ValueError("costs and sizing must be finite and non-negative")
        if self.max_entry_pct is not None and not (math.isfinite(self.max_entry_pct) and self.max_entry_pct >= 0):
            raise ValueError("max_entry_pct must be finite and non-negative")
        if not self.risk_pct > 0:
            raise ValueError("risk_pct must be positive")

    # -- identity ---------------------------------------------------------------------------------------------------
    def as_dict(self) -> dict:
        return {"schema": SCHEMA, **asdict(self)}

    @property
    def rules_hash(self) -> str:
        rules = {k: v for k, v in self.as_dict().items() if k != "note"}
        return hashlib.sha256(json.dumps(rules, sort_keys=True, default=str).encode()).hexdigest()[:12]

    @property
    def contract_id(self) -> str:
        return f"{self.name}/v{self.version}/{self.rules_hash}"

    def derive(self, **changes) -> "TradeContract":
        """A new contract with changed rules. Changing a rule without bumping the version still changes the id."""
        return replace(self, **changes)

    # -- what it needs ----------------------------------------------------------------------------------------------
    @property
    def required_sessions(self) -> int:
        """Sessions after the prediction session needed before the result is final in the worst case."""
        if self.hold_origin == HOLD_FROM_SIGNAL:
            return self.max_hold_sessions
        extra = 0 if self.exits_on_fill_session else 1
        return self.entry_valid_sessions - 1 + self.max_hold_sessions + extra


@dataclass(frozen=True)
class Outcome:
    contract_id: str
    status: str
    filled: bool
    y: float                  # net result per risk budget with the contract's sizing (the learner's unit); NaN unknown
    r: float                  # net R on the risk actually taken (fill - stop); 0 for a no-fill; NaN unknown
    fill_offset: int = -1     # session index after the prediction session (0 = next session), -1 if none
    exit_offset: int = -1
    fill_price: float = 0.0
    exit_price: float = 0.0
    late_touch_offset: int = -1   # EXPIRED only: first session after validity whose high reached the entry
    why: str = ""
    # Excursions over the held bars (fill bar .. exit bar), in R on the risk taken. The fill bar's own low/high are
    # included (intrabar order unknown), so MAE is a conservative bound. NaN for a no-fill or unknown outcome.
    mae_r: float = float("nan")   # maximum adverse excursion: (lowest low - fill) / risk  (<= 0)
    mfe_r: float = float("nan")   # maximum favourable excursion: (highest high - fill) / risk (>= 0)
    holding_sessions: int = 0     # bars held, fill bar to exit bar inclusive (0 for a no-fill)

    @property
    def is_label(self) -> bool:
        return self.status in LABEL_STATUSES

    def as_dict(self) -> dict:
        return asdict(self)


def _unknown(c: TradeContract, status: str, why: str) -> Outcome:
    return Outcome(c.contract_id, status, False, float("nan"), float("nan"), why=why)


def _no_fill(c: TradeContract, status: str, why: str = "", late: int = -1) -> Outcome:
    return Outcome(c.contract_id, status, False, 0.0, 0.0, late_touch_offset=late, why=why)


def _filled(c: TradeContract, status: str, fill: float, exit_px: float, stop: float, fi: int, xi: int,
            rows: Sequence[tuple] | None = None) -> Outcome:
    slip = c.slippage_pct_per_side / 100.0
    fill_px, exit_net = fill * (1 + slip), exit_px * (1 - slip)
    risk = fill_px - stop
    cost = fill_px * c.cost_round_trip_pct / 100.0
    r = ((exit_net - fill_px) - cost) / risk if risk > 0 else float("nan")
    per_budget = min(1.0 / risk, (c.name_cap_pct / c.risk_pct) / fill_px) if risk > 0 and fill_px > 0 else 0.0
    y = float(per_budget * ((exit_net - fill_px) - cost)) if risk > 0 else 0.0
    mae = mfe = float("nan")
    if rows is not None and risk > 0 and 0 <= fi <= xi < len(rows):
        held = rows[fi:xi + 1]
        mae = min(0.0, (min(b[2] for b in held) - fill_px) / risk)
        mfe = max(0.0, (max(b[1] for b in held) - fill_px) / risk)
    return Outcome(c.contract_id, status, True, y, float(r), fi, xi, float(fill_px), float(exit_net),
                   mae_r=float(mae), mfe_r=float(mfe), holding_sessions=int(xi - fi + 1))


def _bars(bars: Mapping[str, Sequence[float]] | None, need: int):
    """The first ``need`` bars as float tuples, or a status. Every bar the contract may read must be real."""
    if not bars:
        return None, MISSING_DATA
    try:
        cols = [[float(x) for x in bars[k]] for k in ("open", "high", "low", "close")]
    except (KeyError, TypeError, ValueError):
        return None, INVALID_DATA
    n = min(len(col) for col in cols)
    if n < need:
        return None, MISSING_DATA
    rows = list(zip(*(col[:need] for col in cols)))
    for o, h, low, cl in rows:
        if not all(math.isfinite(v) for v in (o, h, low, cl)):
            return None, MISSING_DATA
        tol = 1e-9 * max(1.0, abs(h))
        if low <= 0 or low > h + tol or not (low - tol <= cl <= h + tol) or not (low - tol <= o <= h + tol):
            return None, INVALID_DATA
    extra = list(zip(*(col[need:n] for col in cols)))
    return (rows, extra), "COMPLETE"


def settle(contract: TradeContract, plan: Sequence[float], bars: Mapping[str, Sequence[float]] | None) -> Outcome:
    """Settle one long buy-stop plan ``(entry, stop, target)`` under ``contract``.

    ``bars`` holds open/high/low/close for the exact exchange sessions after the prediction session, in order, none
    missing (``product.adaptive.service.bars_window`` builds such a window). At least
    ``contract.required_sessions`` bars are needed; anything fewer, or any unusable bar among them, is an unknown
    outcome (MISSING_DATA / INVALID_DATA), never a zero. Bars beyond the requirement are read only to tell EXPIRED
    from NOT_TRIGGERED (diagnostic; both are 0R).
    """
    c = contract
    try:
        entry, stop, target = (float(x) for x in plan)
    except (TypeError, ValueError):
        return _unknown(c, INVALID_PLAN, "unreadable plan")
    if not all(math.isfinite(v) for v in (entry, stop, target)) or not (0 < stop < entry < target):
        return _unknown(c, INVALID_PLAN, "plan is not 0 < stop < entry < target")
    got, status = _bars(bars, c.required_sessions)
    if got is None:
        return _unknown(c, status, f"need {c.required_sessions} complete sessions")
    rows, extra = got
    max_entry = entry * (1 + c.max_entry_pct / 100.0) if c.max_entry_pct is not None else math.inf

    # 1. the entry: the first bar inside the validity whose high reaches the entry
    fill_i, fill = -1, 0.0
    for i in range(c.entry_valid_sessions):
        o, h, low, _cl = rows[i]
        if h < entry:
            continue
        px = max(o, entry)
        if px > max_entry:
            if low <= max_entry:
                px = entry if o > max_entry else px   # came back into the band from above: the resting stop fills at entry
            else:
                return _no_fill(c, GAPPED_PAST_MAX_ENTRY, f"session {i} traded only above {max_entry:.4f}")
        if px >= target:
            if c.gap_past_target == GAP_TARGET_SKIP:
                return _no_fill(c, GAPPED_PAST_TARGET, f"session {i} opened at/above the target")
            return _filled(c, SCRATCH_AT_FILL, px, px, stop, i, i, rows)
        fill_i, fill = i, px
        break
    if fill_i < 0:
        later = rows[c.entry_valid_sessions:] + extra
        late = next((c.entry_valid_sessions + k for k, (_o, h, _l, _c) in enumerate(later) if h >= entry), -1)
        return _no_fill(c, EXPIRED, "validity ended unfilled", late) if late >= 0 else _no_fill(c, NOT_TRIGGERED)

    # 2. the hold window
    if c.hold_origin == HOLD_FROM_SIGNAL:
        last = c.max_hold_sessions - 1
    else:
        last = fill_i + c.max_hold_sessions - (1 if c.exits_on_fill_session else 0)
    first = fill_i if c.exits_on_fill_session else fill_i + 1
    be = fill * (1 + c.breakeven_trigger_pct / 100.0) if c.breakeven_trigger_pct else None
    cur_stop = stop
    for i in range(first, last + 1):
        o, h, low, _cl = rows[i]
        gap_bar = c.gap_aware_exits and i != fill_i
        if gap_bar and o <= cur_stop:
            return _filled(c, STOP, fill, o, stop, fill_i, i, rows)
        if gap_bar and o >= target:
            return _filled(c, TARGET, fill, o, stop, fill_i, i, rows)
        hit_stop, hit_target = low <= cur_stop, h >= target
        if hit_stop and (c.stop_before_target or not hit_target):
            return _filled(c, STOP, fill, cur_stop, stop, fill_i, i, rows)
        if hit_target:
            return _filled(c, TARGET, fill, target, stop, fill_i, i, rows)
        if be is not None and cur_stop < fill and h >= be:
            cur_stop = fill
    return _filled(c, TIME, fill, rows[last][3], stop, fill_i, last, rows)


#: The learner's current labels (product.adaptive.service.settle_plan == core.evaluation_spec.simulate_trade over
#: the ten sessions after the signal): a buy-stop resting all ten sessions, held to the tenth session after the
#: SIGNAL. A deliberate counterfactual strategy, kept under its own name.
RULEBOOK_COUNTERFACTUAL_10D = TradeContract(
    name="RULEBOOK_COUNTERFACTUAL_10D", version=1, entry_valid_sessions=10, max_entry_pct=None,
    gap_past_target=GAP_TARGET_SCRATCH, hold_origin=HOLD_FROM_SIGNAL, max_hold_sessions=10,
    note="sim:h10:be2:gap counterfactual; the order rests ten sessions; hold ends ten sessions after the signal")

#: What the paper book can take: the order lives for the next session only, is not placed when that session opens
#: at/beyond the target, and is held ten sessions counting the fill session (the synthetic laboratory's book and the
#: daily-bar reading of research.auto_research.paper_book.PaperBook with entry-session marking).
PAPER_NEXT_SESSION = TradeContract(
    name="PAPER_NEXT_SESSION", version=1, entry_valid_sessions=1, max_entry_pct=None,
    gap_past_target=GAP_TARGET_SKIP, hold_origin=HOLD_FROM_FILL, max_hold_sessions=10, exits_on_fill_session=True,
    note="order valid one session; fill max(open, entry); skip when the fill would be at/above the target")

#: The production paper autopilot on daily bars: one-session validity, a fill only within 0.1% above the entry
#: (ENTRY_FILL_TOLERANCE; a gap above it fills only if price comes back into the band), the entry session is not
#: marked (outcome_liveness marks with allow_entry_session=False) and MAX_HOLD fires on the tenth marked session.
PAPER_PRODUCTION_EOD = PAPER_NEXT_SESSION.derive(
    name="PAPER_PRODUCTION_EOD", max_entry_pct=0.1, exits_on_fill_session=False,
    note="production paper autopilot read on daily bars; intraday stop-touch-before-fill skips are not modelled")

CONTRACTS = {c.name: c for c in (RULEBOOK_COUNTERFACTUAL_10D, PAPER_NEXT_SESSION, PAPER_PRODUCTION_EOD)}


# -- absolute net-profitability gate ---------------------------------------------------------------------------------
# Why (25 Dec 2026, simulation package): the adaptive TRUST verdict is RELATIVE to a benchmark, so 12 of 14 losing
# synthetic scenarios still read TRUST. Relative skill is not permission to trade. This gate answers one absolute
# question on real settled outcomes of ONE contract: is the net result per filled trade, after every cost, credibly
# above zero? Outcomes are clustered by prediction session (trades on one day are not independent); the bound is a
# one-sided Student-t lower bound over session means. Too little evidence is UNDERPOWERED, never PASS.

VIABLE, NOT_VIABLE, UNDERPOWERED, MIXED_CONTRACTS = "VIABLE", "NOT_VIABLE", "UNDERPOWERED", "MIXED_CONTRACTS"
MIN_FILLED_TRADES = 30
MIN_SESSIONS = 10
_T_95_ONE_SIDED = {9: 1.833, 10: 1.812, 12: 1.782, 15: 1.753, 20: 1.725, 25: 1.708, 30: 1.697, 40: 1.684,
                   60: 1.671, 120: 1.658}


def _t95(df: int) -> float:
    for k in sorted(_T_95_ONE_SIDED):
        if df <= k:
            return _T_95_ONE_SIDED[k]
    return 1.645


def absolute_viability(rows: Sequence[tuple[str, Outcome]], *, min_trades: int = MIN_FILLED_TRADES,
                       min_sessions: int = MIN_SESSIONS) -> dict:
    """``rows`` = (prediction_session, Outcome) pairs, all settled under one contract.

    VIABLE only when: one contract id; >= ``min_trades`` filled trades over >= ``min_sessions`` sessions; and the
    95% one-sided lower bound of the session-clustered mean net R per filled trade is > 0. Unknown outcomes are
    excluded and counted; no-fills are counted (fill rate) but are not trades. Nothing is imputed.
    """
    ids = {o.contract_id for _s, o in rows}
    if len(ids) > 1:
        return {"verdict": MIXED_CONTRACTS, "contracts": sorted(ids),
                "why": "labels from different contracts are never pooled"}
    unknown = sum(1 for _s, o in rows if not o.is_label)
    labels = [(str(s), o) for s, o in rows if o.is_label]
    filled = [(s, o) for s, o in labels if o.filled and math.isfinite(o.r)]
    by_session: dict[str, list[float]] = {}
    for s, o in filled:
        by_session.setdefault(s, []).append(o.r)
    means = [sum(v) / len(v) for v in by_session.values()]
    out = {
        "contract_id": next(iter(ids), ""), "orders": len(labels), "unknown_excluded": unknown,
        "filled": len(filled), "fill_rate": (len(filled) / len(labels)) if labels else None,
        "sessions": len(means), "mean_net_r": (sum(o.r for _s, o in filled) / len(filled)) if filled else None,
        "win_rate": (sum(1 for _s, o in filled if o.r > 0) / len(filled)) if filled else None,
        "mean_mae_r": None, "lower_95_session_mean_r": None,
        "min_trades": min_trades, "min_sessions": min_sessions,
    }
    maes = [o.mae_r for _s, o in filled if math.isfinite(o.mae_r)]
    if maes:
        out["mean_mae_r"] = sum(maes) / len(maes)
    if len(filled) < min_trades or len(means) < min_sessions:
        out.update(verdict=UNDERPOWERED,
                   why=f"need >= {min_trades} filled trades over >= {min_sessions} sessions")
        return out
    m = sum(means) / len(means)
    var = sum((x - m) ** 2 for x in means) / (len(means) - 1)
    se = math.sqrt(var / len(means))
    lb = m - _t95(len(means) - 1) * se
    out["session_mean_r"] = m
    out["lower_95_session_mean_r"] = lb
    if lb > 0:
        out.update(verdict=VIABLE, why="session-clustered lower bound of net R per trade is above zero")
    else:
        out.update(verdict=NOT_VIABLE, why="net R per trade after costs is not credibly above zero")
    return out
