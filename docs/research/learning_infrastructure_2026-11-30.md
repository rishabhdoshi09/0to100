# Predictive-intelligence infrastructure (30 Nov 2026): engineering readiness, not market evidence

**Package:** `research/learning/`. Acceptance tests: `tests/test_learning_infra.py`.
It runs on synthetic fixtures with known truth, and may also run on Upstox
development data labelled `DEVELOPMENT`. Market effectiveness is decided only
by the prospective shadow ledger's pre-registered rule
(`research/prospective/shadow_upstox.py`).

| Layer | What it does | Point-in-time rule |
| --- | --- | --- |
| `features.py` | A registry of every feature: family, source, availability class, transform. `require()` refuses unregistered features and unpermitted sources | `FREEZE`: frozen before the next open. `AS_OBSERVED`: fundamentals, usable from QuantTerm's first observation only. `EVENT_CLOCK`: news, the later of the provider's time and first sighting. `SNAPSHOT`: depth, from its observation time |
| `models.py` | Registered `ModelSpec` (identity = hash of id, kind, features and parameters). Kinds: `ridge` (ranks), `hgb` (small regularised boosting), `rank_average` (frozen rule). Expected-excess map from training only. Uncertainty from bootstrap ensembles over formations and split-conformal half-widths on held-out formations | Fitted only on formations passed in |
| `evaluation.py` | Walk-forward: each test formation sees models fitted only on formations whose outcome window ended before its freeze, with the last 4 held out for conformal calibration. Rank-IC series with a block-bootstrap CI (`research.harness`), top-quintile excess, conformal coverage, PBO across models | Purge by dates. `data_kind` ∈ {SYNTHETIC, DEVELOPMENT, PROSPECTIVE}; only PROSPECTIVE results are evidence candidates |
| `synthetic.py` | Formations with a planted signal or a null, collinear features, missing outcomes, overlapping windows | — |

## Acceptance criteria (all pass at this commit)

| Criterion | Threshold | Result |
| --- | --- | --- |
| Planted signal (rank IC about 0.15) detected | CI excludes zero for 3 of 3 seeds | pass |
| Null rarely claimed | at most 2 of 20 null seeds claim | pass |
| No look-ahead | predictions up to formation k unchanged when later outcomes are perturbed | pass |
| Conformal coverage | within 0.10 of the 0.8 target | pass |
| Ensemble uncertainty | rank spread > 0 for > 90% of names; mean rank tracks the true driver | pass |
| PBO across 3 model families | computed, in [0, 1] | pass |
| Feature discipline | unregistered and unpermitted features refused; as-observed values invisible before observation | pass |

**What this does not show:**
- that any feature predicts Indian equity returns;
- that any model beats the fixed rules.

The first honest evidence is the shadow ledger after 36 non-overlapping h=5
formations. Development runs on the Upstox seed are allowed for plumbing only.
That data is survivorship-biased, and any result on it is labelled
`DEVELOPMENT`: never reported as an edge, and never a look.
