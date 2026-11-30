"""Experiment selection by value of information: refuse what cannot produce a conclusion.

A predictive look is a scarce, unrefundable budget. Before one is requested,
the proposal is graded on stated, pre-outcome inputs only:

* **power**: P(the pre-registered test clears its bound) if the true effect
  equals a stated plausible value, from the design's MDE (normal
  approximation: SE = MDE / (z_alpha + z_beta));
* **data**: whether every required capability has a source that is available
  AND whose automated-access permission is established
  (``data.source_permissions``). With no explicit capability set, the
  registry's current table decides; absent permission evidence is BLOCKED,
  never assumed (review QT-07);
* **incremental information**: a proposal that re-tests a family already
  judged negative needs a NEW information channel, not a new parameter;
* **execution**: an effect smaller than its own cost drag cannot be economic,
  whatever the information test says;
* **budget**: the look must still be available.

Verdicts, first failure wins:
  BLOCKED_DATA, BLOCKED_PERMISSION, REJECT_REPEAT, REJECT_UNDERPOWERED,
  REJECT_UNECONOMIC, NO_BUDGET, CANDIDATE.

A CANDIDATE's priority is P(decisive) = P(ADVANCE at plausible effect) +
P(REJECT under no effect), times the share of the effect that survives costs.
Inputs are stated assumptions recorded with the verdict; nothing here reads an
outcome.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import erf, sqrt

POWER_FLOOR = 0.5          # below this at the PLAUSIBLE effect, a look is wasted
Z_BETA_80 = 0.8416


def _phi(x: float) -> float:
    return 0.5 * (1 + erf(x / sqrt(2)))


def _z(alpha_one_sided: float) -> float:
    lo, hi = 0.0, 10.0                     # inverse normal by bisection (stdlib only)
    for _ in range(80):
        mid = (lo + hi) / 2
        if 1 - _phi(mid) > alpha_one_sided:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


@dataclass(frozen=True)
class Proposal:
    proposal_id: str
    mechanism: str                         # the economic rationale, one sentence
    information_channel: str               # e.g. "accounting surprise", "price pattern"
    mde: float                             # pp/month (or the design's unit) at the gating alpha, 80% power
    alpha_one_sided: float                 # gating level actually applied (programme multiplicity included)
    plausible_effect: float                # stated prior, same unit as mde
    plausible_source: str                  # where the prior comes from
    cost_drag: float                       # same unit: cost the effect must exceed to be economic
    required_capabilities: tuple[str, ...]
    data_available: bool                   # the required history actually held or acquirable
    looks_available: int = 1
    prior_negative_channels: tuple[str, ...] = field(default=())


def registry_permitted_capabilities() -> frozenset[str]:
    """Capabilities with at least one source whose automated access is currently allowed."""
    from data import source_permissions as SP
    return frozenset(row["capability"] for row in SP.capability_table() if row["allowed_sources"])


def assess(p: Proposal, *, permitted_capabilities: frozenset[str] | None = None) -> dict:
    z_a = _z(p.alpha_one_sided)
    se = p.mde / (z_a + Z_BETA_80) if p.mde > 0 else float("inf")
    power = 1 - _phi(z_a - p.plausible_effect / se) if se > 0 else 0.0
    reject_power = 0.5 if se > 0 else 0.0  # P(mean <= 0 | no effect): a clean REJECT is a coin toss
    survives = max(0.0, (p.plausible_effect - p.cost_drag) / p.plausible_effect) if p.plausible_effect > 0 else 0.0
    out = {"proposal": asdict(p), "power_at_plausible_effect": round(power, 3), "se": round(se, 4),
           "z_alpha": round(z_a, 3), "effect_share_after_costs": round(survives, 3)}
    if permitted_capabilities is None:
        permitted_capabilities = registry_permitted_capabilities()
    missing = [c for c in p.required_capabilities if c not in permitted_capabilities]
    if not p.data_available:
        verdict, why = "BLOCKED_DATA", "the required history is neither held nor acquirable legitimately"
    elif missing:
        verdict, why = "BLOCKED_PERMISSION", f"no source with established permission for {missing}"
    elif p.information_channel in p.prior_negative_channels:
        verdict, why = "REJECT_REPEAT", f"'{p.information_channel}' already tested negative; a new channel is required"
    elif power < POWER_FLOOR:
        verdict, why = "REJECT_UNDERPOWERED", (f"power {power:.2f} < {POWER_FLOOR} at the plausible effect "
                                               f"{p.plausible_effect} (MDE {p.mde})")
    elif survives <= 0:
        verdict, why = "REJECT_UNECONOMIC", f"plausible effect {p.plausible_effect} does not exceed cost drag {p.cost_drag}"
    elif p.looks_available < 1:
        verdict, why = "NO_BUDGET", "no look left for this hypothesis"
    else:
        verdict, why = "CANDIDATE", "powered, data and permission established, new information"
    out.update(verdict=verdict, reason=why,
               priority=round((power + reject_power) / 2 * survives, 3) if verdict == "CANDIDATE" else 0.0)
    return out


def rank(proposals, *, permitted_capabilities: frozenset[str] | None = None) -> list[dict]:
    rows = [assess(p, permitted_capabilities=permitted_capabilities) for p in proposals]
    return sorted(rows, key=lambda r: (r["verdict"] != "CANDIDATE", -r["priority"], r["proposal"]["proposal_id"]))
