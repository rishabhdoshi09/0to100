"""Autonomous scientific learning: what QuantTerm's own counted trials teach about each mechanism.

Each mechanism carries a Beta posterior over "a screened primitive of this mechanism carries
information": prior pseudo-counts from the catalogue (weak), updated by every completed discovery
trial - a FDR-controlled pass counts as a success, anything else (no information, inconclusive) as a
failure. The posterior orders the next cycle (value of information = posterior mean x untested share)
and is written to Scientific Memory as the mechanism's evidence-backed state. Nothing here can
promote anything: discovery passes are leads for a pre-registered confirmation, never verdicts.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class MechanismState:
    prior_a: float
    prior_b: float
    successes: int = 0
    failures: int = 0
    trials: list = field(default_factory=list)          # [test id, outcome]

    @property
    def a(self) -> float:
        return self.prior_a + self.successes

    @property
    def b(self) -> float:
        return self.prior_b + self.failures

    @property
    def mean(self) -> float:
        return self.a / (self.a + self.b)


class Learner:
    def __init__(self, path, priors: dict):
        self.path = Path(path)
        self.state: dict[str, MechanismState] = {}
        raw = json.loads(self.path.read_text()) if self.path.exists() else {}
        for mid, p in priors.items():
            if mid in raw:
                self.state[mid] = MechanismState(**raw[mid])
            else:
                self.state[mid] = MechanismState(prior_a=p["prior_a"], prior_b=p["prior_b"])

    def record(self, mechanism: str, test_id: str, discovered: bool) -> MechanismState:
        st = self.state[mechanism]
        if any(t[0] == test_id for t in st.trials):
            return st                                       # idempotent: a trial counts once
        st.trials.append([test_id, "DISCOVERED" if discovered else "NO_INFORMATION"])
        if discovered:
            st.successes += 1
        else:
            st.failures += 1
        return st

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({k: asdict(v) for k, v in self.state.items()}, indent=1))
        tmp.replace(self.path)

    def value_of_information(self, mechanism: str, untested_share: float) -> float:
        return self.state[mechanism].mean * max(0.0, min(1.0, untested_share))
