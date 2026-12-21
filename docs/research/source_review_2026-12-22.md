# External source review — 22 Dec 2026 (directive phase 6)

Scope: the repositories the owner listed that had **not** been reviewed before. `alphagen` (methodology_transfer_2026-12-02)
and `AutoAlpha` (knowledge_catalogue v1) were reviewed earlier and are not repeated. Versions are the default-branch
HEAD at review time. No code was imported; adopted mechanisms are native re-implementations with their own tests.
Published performance is never assumed to transfer to Indian markets.

| Repository @ version | Licence | Mechanism (hypothesis) | QuantTerm equivalent | Missing capability | Decision |
|---|---|---|---|---|---|
| gwgundersen/bocd @ c48ac42c8a07 | BSD-3 | Bayesian online changepoint detection (Adams & MacKay 2007): run-length posterior reacts to drifts as well as jumps | Page-Hinkley + learner sign-flip in `product/adaptive/ranker.py` | Gradual-change detection (lab: 7/30) | **Implemented** `product/adaptive/changepoint.py` (held variance, persistence). Off by default; pre-registered lab test `lab/BOCD_PREREG.md` decides adoption |
| st-tech/zr-obp @ 8cbd5fa4558b | Apache-2.0 | Off-policy evaluation (IPS, SNIPS, DR) of a target policy from logged propensities | none | Evaluating alternative selection policies from randomised logs | **Implemented** `research/ope.py` (IPS/SNIPS/clipping, ESS, session-clustered SE, refuses thin or unidentifiable logs); exploration draws now log propensities (`_logged_draws`) |
| fidelity/mabwiser @ master (last push 2024-09) | Apache-2.0 | Contextual bandits (Thompson, UCB, LinUCB) | adaptive ranker learners (full-information) | Bucket/strategy allocation under partial feedback | **Deferred**: exploration has ~0 observed outcomes; a bandit over buckets needs ≥ 30 settled trades per arm. The randomised, logged draws already provide unbiased data for it |
| flemmerich/pysubgroup @ 42d694e758f7 | Apache-2.0 | Subgroup discovery (beam search, WRAcc / mean-shift quality) | `product/market_intelligence.py` (fixed groupings only) | Finding conditional subgroups of rejected or failing setups | **Next**: native beam search over counterfactual rows; needs ≥ 30 sessions of settled counterfactuals (7 today) to avoid mining noise |
| HMProenca/MDLRuleLists @ master (2021) | MIT | Interpretable rule lists selected by minimum description length | none | Compact, auditable rules for subgroups | **Deferred** with subgroup discovery (same data requirement); MDL penalises complexity, matching the directive |
| aeon-toolkit/aeon @ main (2026-12-21) | BSD-3 | Shapelets / time-series classification for unnamed patterns | named chart patterns in `scan/unified_scanner.py` | Pattern discovery without human labels | **Deferred**: heavy dependency (numba); a native minimal shapelet search is planned for the research host, not the desk |
| baobach/mlfinpy @ main (2026-10) | MIT | López de Prado toolkit: triple barrier, meta-labelling, fractional differentiation, purged CV | purged/embargoed CV in `research/harness.py`; rulebook exits | Meta-labelling (a second model decides whether to act on a primary signal) | **Next**: meta-labelling fits the exploration lane exactly (primary = desk setup, secondary = take/skip); waits for observed exploration outcomes |
| esvhd/pypbo @ master | AGPL-3.0 | Probability of backtest overfitting (CSCV) | `research/harness.py` CSCV/PBO already present | none | **Rejected**: already implemented natively; AGPL forbids reuse anyway |
| Marigold/universal-portfolios @ master | NOASSERTION | Online portfolio selection (UP, EG, OLMAR…) | sizing by risk rules, no rebalancing book | Multi-asset rebalancing | **Rejected for now**: QuantTerm runs a capped swing book under 1% / 10% / 5% rules, not a rebalanced portfolio; licence unclear |
| shrimante/Ashwatha_Signal_Foundry @ a725cf7717c8 | none (all rights reserved) | Rule discovery from ADX/DI features (Apriori, Bayesian rule lists, GP) | native GP discovery in `research/native_discovery` | none beyond existing GP | **Ideas only**: no licence, so no code reuse; its Apriori-over-indicator-states idea overlaps the planned subgroup search |

Experimental results so far: BOCD on independent synthetic streams (seeds 0–39): jumps 40/40 (median delay 3),
gradual drifts 39/40, 0.36 false alarms per 100 observations; the integrated laboratory result is pending under its
pre-registration. OPE: recovers a planted top-rank policy value (0.5R) from Plackett–Luce logs within 0.05R on 4,000
rounds; refuses fewer than 30 rounds.
