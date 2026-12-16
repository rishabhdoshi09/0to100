"""Autonomous scientific learning: what QuantTerm's own counted trials teach about each mechanism.

Each mechanism carries a Beta posterior over "a screened primitive of this mechanism carries
information": prior pseudo-counts from the catalogue (weak), updated by every completed discovery
trial - a FDR-controlled pass counts as a success, anything else (no information, inconclusive) as a
failure. The posterior orders the next cycle (value of information = posterior mean x untested share)
and is written to Scientific Memory as the mechanism's evidence-backed state. Nothing here can
promote anything: discovery passes are leads for a pre-registered confirmation, never verdicts.

Confirmation verdicts are learned separately (15 Dec): a second Beta posterior per mechanism over "a
discovery lead of this mechanism confirms on data it never saw", uniform prior Beta(1, 1), updated once
per frozen confirmatory look (confirmed = success, not confirmed = failure). A discovery pass is not
evidence of truth (it is FDR-controlled, not error-free), so the two are not pooled: the expected yield of
screening one more primitive of a mechanism is P(screen pass) x P(confirm | pass) x untested share, each
factor a posterior mean of its own conjugate Beta-Binomial model. Without any confirmation the second
factor is 0.5 for every mechanism, so the ordering of the first cycles is unchanged.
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
    confirm_successes: int = 0
    confirm_failures: int = 0
    confirm_trials: list = field(default_factory=list)  # [hypothesis id, CONFIRMED | NOT_CONFIRMED]

    @property
    def a(self) -> float:
        return self.prior_a + self.successes

    @property
    def b(self) -> float:
        return self.prior_b + self.failures

    @property
    def mean(self) -> float:
        return self.a / (self.a + self.b)

    @property
    def confirm_mean(self) -> float:
        """Posterior mean of P(a lead of this mechanism confirms), Beta(1 + confirmed, 1 + not confirmed)."""
        return (1.0 + self.confirm_successes) / (2.0 + self.confirm_successes + self.confirm_failures)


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
        for mid, st in raw.items():                         # learned families outside the catalogue (X-GP)
            if mid not in self.state:
                self.state[mid] = MechanismState(**st)

    def ensure(self, mechanism: str, prior_a: float = 1.0, prior_b: float = 1.0) -> MechanismState:
        """A family the catalogue does not list (expression search, "X-GP"): uniform prior, kept on save."""
        if mechanism not in self.state:
            self.state[mechanism] = MechanismState(prior_a=prior_a, prior_b=prior_b)
        return self.state[mechanism]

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

    def record_confirmation(self, mechanism: str, hypothesis_id: str, confirmed: bool) -> MechanismState:
        """One frozen confirmatory look's verdict; idempotent (a look counts once)."""
        st = self.state[mechanism]
        if any(t[0] == hypothesis_id for t in st.confirm_trials):
            return st
        st.confirm_trials.append([hypothesis_id, "CONFIRMED" if confirmed else "NOT_CONFIRMED"])
        if confirmed:
            st.confirm_successes += 1
        else:
            st.confirm_failures += 1
        return st

    def save(self) -> None:
        from core.atomic_io import atomic_write_text
        self.path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(self.path, json.dumps({k: asdict(v) for k, v in self.state.items()}, indent=1))

    def value_of_information(self, mechanism: str, untested_share: float) -> float:
        st = self.state[mechanism]
        return st.mean * st.confirm_mean * max(0.0, min(1.0, untested_share))
