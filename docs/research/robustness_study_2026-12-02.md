# Robustness of the diagnostics' error control (2 Dec 2026)

**Question.** Do the diagnostics' tests keep their stated error rate when the
market is not the Gaussian factor model they were calibrated on, and when they
are looked at every month rather than once?

**Code.** `research/prospective/robustness.py` (`run` at `4c4c2ff8`,
`run_group_sequential` at `75e5fa5d`). Synthetic null throughout: candidate
scores carry no information about idiosyncratic returns, but are persistent
and correlated 0.5 with factor exposures, as real scores are. 300 names, two
years of daily formations after a 252-session burn-in.

**Raw results (private, outside the repository).**

| Log | sha256 |
| --- | --- |
| `/Users/apple/QuantTermResearch/robustness-study/null-20261202.log` | `7343feab1a6716334fd1edfa7d66867d2a44d38083e2ca78b79a009995d49bcb` |
| `/Users/apple/QuantTermResearch/robustness-study/gs-null-20261202.log` | `aa4f83b5c174e93f05e176f1c5779b1cb8cfb6c09479084eebcc95cdc50d525a` |

The exact random seeds of the logged runs were not recorded. A later re-run of
the GAUSS group-sequential row with the default seed gave 4.3% (one stream) and
6.0% (family) against the logged 6.0% and 3.0%. Both are within sampling error
of 5% (about ±1.3 percentage points at 300 paths); read every cell below with
that resolution.

## 1. Repeated monthly looks (24 looks, 100 paths per process)

Share of null paths with ANY rejection at nominal 5%. "Joint" is 6 candidates
× 4 horizons per path.

| Test | GAUSS | FAT | GARCH | REGIME | DRIFT | MISSING |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Block-means t, repeated looks | 15% | 17% | 13% | 18% | 22% | 18% |
| Block-means t, final look only | 3% | 6% | 6% | 4% | 7% | 6% |
| Factor-neutral t, repeated looks | 14% | 8% | 11% | 4% | 17% | 12% |
| Plug-in "always-valid" bound | 14% | 15% | 8% | 17% | 16% | 16% |
| Betting e-process | 0% | 0% | 0% | 0% | 0% | 0% |
| Joint: BH on p-values, repeated looks | 30% | 25% | 22% | 20% | 46% | 24% |
| Joint: e-BH | 0% | 0% | 0% | 0% | 0% | 0% |
| Joint: e-Bonferroni | 0% | 0% | 0% | 0% | 0% | 0% |

Processes: GAUSS (the power study's model), FAT (t(3) names, t(4) factors),
GARCH(1,1), REGIME (crisis spells, 30% of the time, cluster volatility ×2.5),
DRIFT (persistent factor means; scores load on factors), MISSING (15% of
names and 10% of sessions missing, names entering and leaving).

**Reading.** Any p-value test recomputed every month inflates its error 3–4×
(13–22% for one stream, 20–46% for a family). The plug-in sequential bound,
which re-estimates its variance at each look, is not always-valid (8–17%;
independent review H1 measured 10–15%): it is withdrawn. A single final look is
calibrated (3–7%). The betting e-process and e-BH never err, but the
group-sequential power comparison (`4cdd9722`) found the e-process powerless at
realistic IC sizes, so it is not the confirmatory test either.

## 2. The adopted confirmatory design (300 paths per process)

Factor-neutral rank IC (10 principal components of the trailing 252 sessions,
past prices only) on non-overlapping 60-session formations, O'Brien–Fleming
shape evaluated only at the planned formation counts 3, 4, 6 and 8.

| | GAUSS | FAT | GARCH | REGIME | DRIFT | MISSING |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| One stream (m = 1) | 6.0% | 4.7% | 4.7% | 3.7% | 4.0% | 7.0% |
| Family of 6, Bonferroni (m = 6) | 3.0% | 3.7% | 3.7% | 6.3% | 4.3% | 3.0% |

**Reading.** Error stays at the nominal level under every process, including
DRIFT, where raw ICs gave 46% family error: neutralising the outcome against
past-price factors removes the factor premia that raw ICs pick up. The
simulated family (m = 6) is larger than the deployed one (protocol amendment 2:
a fixed family of 4), so the deployed per-test threshold is slightly less
strict than simulated; Bonferroni bounds the family error at 5% either way.

**Superseded (2 Dec, amendment 3).** These panel processes did not produce strongly autocorrelated or skewed
formation ICs, so this table understated the design's sensitivity. Stressed directly at the formation level
(ChatGPT audit QT-GS-01), the same design gave 11.8% at AR 0.3 and 17.3% at skew −2. The replacement is in
`sequential_validity_2026-12-02.md`.

## What this changed

Protocol amendment 2 (`intermediate_diagnostics_protocol.md`, before any
outcome matured): one confirmatory test per candidate, the design in section 2;
every repeated-look statistic in section 1 is labelled exploratory. See
`docs/audits/2026-12-02-independent-review.md` for the review findings this
answers.
