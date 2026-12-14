"""
🚧 Settled-hypothesis gate (P1 acceptance gap 2).

One question, asked at BOTH boundaries (hypothesis generation in ``research/autonomy/hypotheses.py``
and experiment registration in ``research/registry.py``, plus the production evaluator):

    may this idea be looked at, on this data, at this stage?

It is aware of:
- **dataset identity and lineage.** A record's ``dataset_id`` names the dataset. ``lineage`` names
  the history the evidence is about: every NSE price or event panel (desk store, its copies, the
  Upstox panel, the learning ledger) is ``IN_EQ_MARKET``. Another vendor's prices for the same
  sessions are NOT fresh evidence. Data-vendor evaluations have their own lineage
  (``vendor:<name>``).
- **consumed periods.** Every evaluated, spent, reserved or development window consumes that
  period for its idea. Unknown bounds (``null``) mean the whole lineage: conservative.
- **genuinely fresh evidence.** No overlap with any consuming window of the same idea, on the same
  lineage. A settled idea may be REPLICATED on fresh data, never re-tested on its own.
- **material differences.** The same idea is the same ``signature``; with both definition hashes
  present and different, or when the proposal names the idea in ``related``, it is a material
  variant. A variant may be EXPLORED on consumed data (disclosed; multiplicity counted upstream),
  but a CONFIRMATORY look at a variant needs fresh data.
- **the reserved holdout.** Any window touching 2025-11-01..2026-11-30 is refused unless the
  proposal carries an owner decision reference (``holdout_approval``). Disclosed exposure
  (EXPOSURE records) is reported on every decision that overlaps it.

Records come from the Experiment Registry: rows ingested from the results ledger
(``stage = HISTORICAL_INGEST``) and every row registered through this gate (``data_window.gate``).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

IN_EQ_MARKET = "IN_EQ_MARKET"
RESERVED_HOLDOUT = ("2025-11-01", "2026-11-30")
DISCOVERY, CONFIRMATORY = "DISCOVERY", "CONFIRMATORY"

# decisions
FRESH = "FRESH"
REPLICATION_ON_FRESH_DATA = "REPLICATION_ON_FRESH_DATA"
MATERIAL_VARIANT = "MATERIAL_VARIANT"
SETTLED_ON_THIS_DATA = "SETTLED_ON_THIS_DATA"
CONSUMED_PERIOD = "CONSUMED_PERIOD"
MISSING_IDENTITY = "MISSING_IDENTITY"
HOLDOUT_PROTECTED = "HOLDOUT_PROTECTED"
_REFUSALS = {SETTLED_ON_THIS_DATA, CONSUMED_PERIOD, MISSING_IDENTITY, HOLDOUT_PROTECTED}

_SETTLING_CLASSES = {"REJECTED", "INCONCLUSIVE", "PASSED_DECAYED"}
_NON_CONSUMING_CLASSES = {"BLOCKED", "EXPOSURE"}

# Reviewed links from canonical rule mechanisms to ledger ideas they are VARIANTS of (not equal
# to: the ledger definitions are prose, so a grammar spec is never "the same" as them).
RELATED_IDEAS = {
    "block:breakout_pivot": ("continuation:post_breakout",),
    "rank:ret_252_21": ("portfolio:mom_12_1_prereg_2026_11", "lead:momentum_family_india"),
    "rank:ret_126": ("lead:momentum_family_india",),
    "rank:ret_63": ("lead:momentum_family_india",),
    "rank:rel_ret_126": ("lead:momentum_family_india",),
}


# Catalogue mechanisms -> earlier QuantTerm looks at variants of the same mechanism (ledger signatures).
# A native primitive of a mechanism names these in `related`, so their consumed windows apply to it.
MECHANISM_LINKS = {
    "M-RV-STR": ("discovery:reversal_20_liquid_v1",),
    "M-MS-OVERNIGHT": ("discovery:overnight_vs_intraday_20_v1", "discovery:momentum_next_open_gap_v1"),
    "M-MS-DELIVERY": ("discovery:delivery_participation_3_v1",),
    "M-MO-XS": ("discovery:risk_adjusted_continuation_v1", "portfolio:mom_12_1_prereg_2026_11",
                "lead:momentum_family_india"),
    "M-LIQ-AMIHUD": ("discovery:trailing_turnover_v1",),
    "M-LIQ-VOLSHOCK": ("discovery:trailing_turnover_v1",),
}


class SettledHypothesis(ValueError):
    """Raised at a boundary when the gate refuses; ``decision`` carries the reasons."""

    def __init__(self, decision: "Decision"):
        super().__init__(f"{decision.code}: " + "; ".join(decision.reasons))
        self.decision = decision


@dataclass(frozen=True)
class Proposal:
    signature: str
    stage: str = DISCOVERY
    lineage: str = IN_EQ_MARKET
    dataset_id: str = ""
    start: str | None = None
    end: str | None = None
    definition_hash: str = ""
    related: tuple = ()
    holdout_approval: str = ""

    def as_dict(self) -> dict:
        d = asdict(self)
        d["related"] = list(self.related)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Proposal":
        return cls(signature=str(d.get("signature", "")), stage=str(d.get("stage", DISCOVERY)),
                   lineage=str(d.get("lineage", IN_EQ_MARKET) or IN_EQ_MARKET),
                   dataset_id=str(d.get("dataset_id", "") or ""), start=d.get("start"),
                   end=d.get("end"), definition_hash=str(d.get("definition_hash", "") or ""),
                   related=tuple(d.get("related") or ()),
                   holdout_approval=str(d.get("holdout_approval", "") or ""))


@dataclass
class Decision:
    allowed: bool
    code: str
    reasons: list = field(default_factory=list)
    disclosures: list = field(default_factory=list)
    related_records: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Record:
    key: str
    signature: str
    klass: str
    use: str
    lineage: str
    dataset_id: str
    start: str | None
    end: str | None
    definition_hash: str = ""

    @property
    def consumes(self) -> bool:
        return self.klass not in _NON_CONSUMING_CLASSES and self.use not in ("none", "")


def _overlaps(a0, a1, b0, b1) -> bool:
    lo = max(a0 or "0000-00-00", b0 or "0000-00-00")
    hi = min(a1 or "9999-12-31", b1 or "9999-12-31")
    return lo <= hi


def records() -> list[Record]:
    """Every registry row that carries gate identity (ledger ingest + gated registrations)."""
    from research import registry as REG
    out = []
    for row in REG.list_experiments():
        try:
            w = json.loads(row.get("data_window") or "{}")
        except (TypeError, ValueError):
            continue
        if w.get("stage") == "HISTORICAL_INGEST" and w.get("signature"):
            out.append(Record(key=str(row.get("name")), signature=w["signature"],
                              klass=str(w.get("class", "")), use=str(w.get("use", "consumed")),
                              lineage=str(w.get("lineage", IN_EQ_MARKET) or IN_EQ_MARKET),
                              dataset_id=str(w.get("dataset_id", "")), start=w.get("start"),
                              end=w.get("end"), definition_hash=str(w.get("definition_hash", ""))))
        elif isinstance(w.get("gate"), dict):
            g = w["gate"]
            status = str(row.get("status") or "")
            klass = {"REJECTED": "REJECTED", "PROMOTED": "PASSED"}.get(status, "REGISTERED")
            out.append(Record(key=str(row.get("hypothesis_id")), signature=str(g.get("signature", "")),
                              klass=klass, use="reserved" if klass == "REGISTERED" else "consumed",
                              lineage=str(g.get("lineage", IN_EQ_MARKET) or IN_EQ_MARKET),
                              dataset_id=str(g.get("dataset_id", "")), start=g.get("start"),
                              end=g.get("end"), definition_hash=str(g.get("definition_hash", ""))))
    return out


def check(p: Proposal, recs: list[Record] | None = None) -> Decision:
    recs = records() if recs is None else recs
    reasons, disclosures, related_keys = [], [], []
    if not p.signature:
        return Decision(False, MISSING_IDENTITY, ["proposal has no idea signature"])
    if p.stage == CONFIRMATORY and not (p.lineage and p.dataset_id and p.start and p.end):
        return Decision(False, MISSING_IDENTITY,
                        ["a confirmatory look needs dataset_id, lineage and a bounded period"])
    if p.lineage == IN_EQ_MARKET and _overlaps(p.start, p.end, *RESERVED_HOLDOUT) and not p.holdout_approval:
        return Decision(False, HOLDOUT_PROTECTED,
                        [f"window {p.start}..{p.end} touches the reserved holdout "
                         f"{RESERVED_HOLDOUT[0]}..{RESERVED_HOLDOUT[1]}; opening it is an owner decision"])
    refuse = None
    variant = False
    replication = False
    for r in recs:
        if r.lineage != p.lineage:
            continue
        overlap = _overlaps(p.start, p.end, r.start, r.end)
        if r.klass == "EXPOSURE" and overlap:
            disclosures.append(f"period overlaps disclosed exposure {r.key} ({r.start}..{r.end})")
            continue
        same = r.signature == p.signature
        material = same and bool(r.definition_hash and p.definition_hash
                                 and r.definition_hash != p.definition_hash)
        related = (same and material) or r.signature in p.related
        if not (same or related) or not r.consumes:
            continue
        related_keys.append(r.key)
        if same and not material:
            if overlap:
                code = SETTLED_ON_THIS_DATA if r.klass in _SETTLING_CLASSES else CONSUMED_PERIOD
                reasons.append(f"{r.key} ({r.klass}, {r.use}) already used {r.dataset_id or r.lineage} "
                               f"{r.start or 'start'}..{r.end or 'end'} for this idea")
                refuse = refuse or code
            elif r.klass in _SETTLING_CLASSES or r.klass in ("PASSED", "EXPLORATORY"):
                replication = True
            continue
        # a material variant of a recorded idea
        if overlap:
            if p.stage == CONFIRMATORY:
                reasons.append(f"confirmatory look at a variant of {r.key} on its consumed period "
                               f"{r.start or 'start'}..{r.end or 'end'}; needs fresh data")
                refuse = refuse or CONSUMED_PERIOD
            else:
                variant = True
                disclosures.append(f"exploratory variant of {r.key} ({r.klass}) on data it consumed")
    if refuse:
        return Decision(False, refuse, reasons, disclosures, related_keys)
    if replication:
        return Decision(True, REPLICATION_ON_FRESH_DATA,
                        ["settled idea re-examined on a period it never used"], disclosures, related_keys)
    if variant:
        return Decision(True, MATERIAL_VARIANT, [], disclosures, related_keys)
    return Decision(True, FRESH, [], disclosures, related_keys)


def require(p: Proposal, recs: list[Record] | None = None) -> Decision:
    d = check(p, recs)
    if not d.allowed:
        raise SettledHypothesis(d)
    return d


# ── canonical strategy specs → gate identity ─────────────────────────────────────

def spec_signature(spec) -> str:
    """Idea identity of a grammar spec: its entry mechanisms (and rank key), not its thresholds."""
    from research.strategy_studio import semantics as SEM
    blocks = sorted(SEM._entry_blocks(spec))
    sig = "rules:" + "+".join(blocks)
    if SEM.is_cross_sectional(spec):
        key, _fn = SEM._ranker(spec, blocks)
        sig += f"|rank:{key}"
    return sig


def spec_related(spec) -> tuple:
    from research.strategy_studio import semantics as SEM
    blocks = SEM._entry_blocks(spec)
    keys = [f"block:{b}" for b in blocks]
    if SEM.is_cross_sectional(spec):
        keys.append(f"rank:{SEM._ranker(spec, blocks)[0]}")
    out = []
    for k in keys:
        for sig in RELATED_IDEAS.get(k, ()):
            if sig not in out:
                out.append(sig)
    return tuple(out)


def spec_proposal(spec, *, split: str, snapshot_id: str = "") -> Proposal:
    """The gate proposal for evaluating `spec` on a registered evaluator split."""
    from research.auto_research import canonical_evaluator as CE
    start, end = CE.SPLITS[split]["start"], CE.SPLITS[split]["end"]
    return Proposal(signature=spec_signature(spec),
                    stage=CONFIRMATORY if split == "validation" else DISCOVERY,
                    lineage=IN_EQ_MARKET, dataset_id=snapshot_id or "research_snapshot",
                    start=start or "0000-01-01", end=end, definition_hash=spec.config_hash(),
                    related=spec_related(spec))
