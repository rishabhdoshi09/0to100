"""Adapter: product.participation.Governor as a policy of the participation acceptance harness.

Interface (frozen by PR-2026-12-26-PARTICIPATION-ACCEPTANCE): ``reset(RunInfo)`` then ``decide(Observation) ->
Decision`` once per session. The governor reads only the observation's dates, symbols, OHLCV bars (today last) and the
baseline's proposed orders; it settles those orders itself under PAPER_PRODUCTION_EOD from the bars. It never reads
the scenario, the seed, the run length or any simulator object, does no I/O and is deterministic; a repeated
observation returns the same decision. ``probability`` is never given (no probability is manufactured).

    --policy governor=research.synth_lab.participation_governor_policy:GovernorPolicy
    --policy without_breadth=research.synth_lab.participation_governor_policy:Without_breadth   (ablations)

SYNTHETIC LABORATORY · NOT MARKET EVIDENCE.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from product import participation as P
from research.synth_lab.participation_eval import Decision, Observation, RunInfo


class GovernorPolicy:
    overrides: dict = {}
    #: "lane": shadow evidence = the baseline lane's proposed orders (what the system would actually do).
    #: "eligible": shadow evidence = every valid plan in today's scan, equally weighted (selection held neutral; for
    #: the owner's P4 separation of participation from selection).
    evidence: str = "lane"

    def reset(self, info: RunInfo) -> None:
        cfg = dict(self.overrides)
        if info.contract and info.contract != "PAPER_PRODUCTION_EOD":
            cfg.setdefault("contract", info.contract)
        self.gov = P.Governor(P.GovernorConfig(**cfg))
        self.last: dict[str, Decision] = {}

    def decide(self, obs: Observation) -> Decision:
        if obs.session in self.last:
            return self.last[obs.session]
        cols = list(obs.columns)
        dates = list(obs.dates)
        frames = {}
        for s in obs.symbols:
            a = obs.bars.get(s)
            if a is None or not len(a):
                continue
            arr = np.array(a, dtype=float)
            frames[s] = pd.DataFrame(arr, columns=cols, index=dates[-len(arr):])
        if self.evidence == "eligible":
            plans = [{k: r.get(k) for k in ("symbol", "entry", "stop", "target")} for r in obs.scan_records]
        else:
            plans = [{"symbol": o.symbol, "entry": o.entry, "stop": o.stop, "target": o.target}
                     for o in obs.proposed_orders]
        d = self.gov.observe(obs.session, plans, list(frames), frames.get)
        if P.authorise(d):
            state, x = d["state"], float(d["multiplier"])
        else:
            state, x = P.ABSTAIN, 0.0
        out = Decision(state=state, exposure=x, probability=None,
                       reason=f"{d.get('why')}; gate {d['gate']['verdict']}; score {d['market_score']}; "
                              f"alarms {','.join(d['detectors']['alarms']) or '-'}")
        self.last[obs.session] = out
        return out


class GovernorEligible(GovernorPolicy):
    evidence = "eligible"


def _ablation(family: str):
    return type(f"Without_{family}", (GovernorPolicy,), {"overrides": {"disabled": (family,)}})


Without_breadth = _ablation("breadth")
Without_dispersion = _ablation("dispersion")
Without_trend = _ablation("trend")
Without_volatility = _ablation("volatility")
Without_correlation = _ablation("correlation")
Without_follow_through = _ablation("follow_through")
Without_outcomes = _ablation("outcomes")
Without_change_detection = _ablation("change_detection")
