"""P5: decay detection for confirmed findings, and replacement ACROSS mechanism families.

A confirmed finding (an ACTIVE Scientific Memory belief from a frozen confirmatory look) carries its
confirmed effect (mean daily rank IC, with sign). Forward observations arrive later, one per
non-overlapping horizon window (overlapping windows would be counted as independent evidence otherwise).

Decay test (one-sided CUSUM on the standardised shortfall against the confirmed effect):
    s_t = max(0, s_{t-1} + (expected - observed) * sign / scale - k),   decay when s_t > h.
With k = 0.5 and h = 5 (standardised units; set on simulated nulls, not on outcomes), a true effect at the confirmed level triggers rarely, and a
vanished effect triggers within roughly a dozen windows; the thresholds are fixed here, not tuned on
outcomes.

On decay: the belief is marked DECAYING (never deleted), and a replacement is NOMINATED - the strongest
PROMISING lead whose mechanism FAMILY differs from the decayed finding's (posterior mean x evidence),
so the system does not keep re-trying the same idea. A nomination is a proposal for the next
pre-registered confirmation, never an allocation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

K_SLACK = 0.5
H_THRESHOLD = 5.0


@dataclass
class DecayMonitor:
    finding: str
    family: str
    expected: float                 # confirmed mean IC (signed)
    scale: float                    # its standard deviation per window (from the confirmation)
    s: float = 0.0
    n: int = 0
    decayed_at: int | None = None
    path: list = field(default_factory=list)

    def observe(self, ic: float) -> bool:
        if self.decayed_at is not None:
            return True
        sign = 1.0 if self.expected >= 0 else -1.0
        z = (self.expected - ic) * sign / max(self.scale, 1e-9)
        self.s = max(0.0, self.s + z - K_SLACK)
        self.n += 1
        self.path.append(round(self.s, 4))
        if self.s > H_THRESHOLD:
            self.decayed_at = self.n
            return True
        return False


def nominate_replacement(decayed_family: str, leads: list[dict], posteriors: dict, families: dict) -> dict | None:
    """leads: [{"name", "mechanism", "status", "p_two_sided"}]; families: mechanism -> family.
    The best PROMISING lead from another family, by posterior mean of its mechanism, then by p-value."""
    pool = [x for x in leads if x.get("status") == "PROMISING"
            and families.get(x.get("mechanism")) not in (None, decayed_family)]
    if not pool:
        return None
    pool.sort(key=lambda x: (-posteriors.get(x["mechanism"], 0.0), x.get("p_two_sided") or 1.0, x["name"]))
    best = pool[0]
    return {"nominee": best["name"], "mechanism": best["mechanism"], "family": families[best["mechanism"]],
            "reason": f"replaces a decayed {decayed_family} finding; strongest PROMISING lead of another family",
            "next_step": "pre-register and freeze a confirmation on data the lead never used"}


def mark_decayed(statement: str, signal: str, monitor: DecayMonitor) -> None:
    """Record the decay in Scientific Memory (the belief is kept, drift recorded, never deleted)."""
    from research import scientific_memory as SM
    existing = SM.get_belief(SM.belief_id(statement, signal))
    SM.record_belief(statement, signal, status=SM.WATCH, confidence="LOW",
                     hypothesis_id=(existing or {}).get("hypothesis_id"), drift_status="DECAYING",
                     notes=f"CUSUM decay after {monitor.decayed_at} forward windows (k={K_SLACK}, h={H_THRESHOLD})")
