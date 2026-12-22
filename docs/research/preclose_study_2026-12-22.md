# Pre-close entry vs the desk's buy-stop — pre-registered result (22 Dec 2026)

Evidence class: HISTORICAL SIMULATION · strict point in time · future-data perturbation gate passed. Aggregates only
(the 5-minute candles are licensed Upstox data and stay private on the host).

- Protocol: PRECLOSE 40369ff8 + amendment 1 d720094d (window 2022-01-03..2025-10-31, CSV archive, CA adjust),
  amendment 2 b2a3d73d (secondary metrics), amendment 3 bf1dd8a9 (strict PIT: previous-session watchlist re-scored at
  15:20, CA events ≤ S, perturbation gate). The Nov 2025 – Nov 2026 holdout was not touched.
- A = desk buy-stop on the EOD scan, filled next session. B = pre-close: previous session's top 20 re-scored at 15:20,
  top five, entry at the 15:25 close. C = close-based top five at the official close (hindsight, NON-EXECUTABLE).
- Same plan stops/targets, 10-session exits on daily bars, costs 0.32% round trip. Slots with no fill count 0R.

| | Result |
|---|---|
| Validity gate | PASSED: 944/944 sessions, 0 selection changes under future-data perturbation (A and B) |
| **Primary: B − A, R per slot** | **+0.002 (t 0.04, n 944) → NOT SUPPORTED** (rule: ≥ +0.02 with t ≥ 2.0) |
| A slot mean | −0.0514R (t −3.86) |
| B slot mean | −0.0493R (t −0.90) |
| C slot mean (hindsight) | −0.0875R (t −3.26) |
| A vs random five from the same pool | −0.0141R (t −1.56) — the desk's ranking adds nothing over random picks from its own candidates |
| Fill rate | A 58.3%, B 90.2% |
| Entry cost vs signal-day close | A +1.11% (buy-stop chases), B −0.04% |
| Per filled trade, net | A −0.089R (win 41.7%, PF 0.81, 2,739 trades); B −0.055R (win 36.3%, PF 0.92, 4,258 trades) |
| By year, A / B | 2022 −0.098 / −0.167 · 2023 +0.040 / +0.108 · 2024 −0.063 / −0.086 · 2025 −0.090 / −0.052 |

Diagnostics (not part of the decision rule):
- B's slot results are heavy-tailed (session means −15.2R to +27.9R; A −1.1R to +1.6R). Entries at 15:25 that sit just
  above the plan's stop turn a 0.32% cost into several R. Trimming the outer 1% of sessions: B − A = −0.035R (t −1.52);
  median B − A = −0.126R. The typical pre-close session is worse than the buy-stop, not equal.
- The evaluator's capacity-limited portfolio converts R to rupees at Rs 1,00,000 per trade without the desk's 10%-per-name
  cap, so its rupee figures (A −Rs 13.5 lakh a year, B −Rs 58.6 lakh a year) overstate tight-stop losses, B's most.
  They are not used for any decision.

Decision (registered): NOT SUPPORTED. Recorded in the research allocator memory as FAILED, family "execution"
(fingerprint 02be5277dc64c6fd); an equivalent experiment is blocked unless the hypothesis changes materially. The wider
finding — the desk's top five loses about 0.05R a slot after costs from 2022 to 2025 and does not beat random picks from
its own candidate pool — points the next work at candidate generation and exits, not entry timing.
