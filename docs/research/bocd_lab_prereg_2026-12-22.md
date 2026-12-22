# Pre-registration: Bayesian changepoint detector in the adaptive ranker (synthetic laboratory)

Registered 2026-12-22 before any unseen evaluation run. Code: claude/intelligence-20261222 @ 4a280fe7
(product/adaptive/changepoint.py, Config.bocd). Tuning used only independent synthetic streams (seeds 0-39, not the
laboratory generator). The laboratory's scenarios with the detector ON have never been run.

Arms: BASELINE = Config(horizon=scenario.horizon) (Page-Hinkley + sign-flip only); BOCD = the same with bocd=True.
Scenarios: research.synth_lab.streams library() + unseen(), except reported_design. Seeds: adaptation.EVAL_SEEDS (100-129).
Driver: lab/bocd_eval.py (sha256 recorded in CHECKPOINT.md).

Adopt (Config.bocd default True) only if ALL hold:
C1 gradual_change: detections (detection_delay detected count) with BOCD >= max(14, 2 x BASELINE) of its breaks.
C2 every no-break scenario (unchanged, random_market, benchmark_is_right, u_unchanged_fat_tails, u_random_large):
   false_alarms_per_100(BOCD) <= BASELINE + 0.25.
C3 the same scenarios: false_rollbacks_per_100(BOCD) <= BASELINE + 0.20.
C4 sum over all scenarios of regret_vs_best_fixed(BOCD) <= BASELINE sum + 0.05 x |BASELINE sum|.
C5 no break scenario loses more than 2 detections.
Otherwise: rejected; the detector stays off and the failure is recorded. No re-tuning on these seeds.
