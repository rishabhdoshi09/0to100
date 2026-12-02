# Sequential validity under dependence and skew (2 Dec 2026): protocol amendment 3

**Trigger.** The independent ChatGPT audit (QT-GS-01, `docs/audits/2026-12-02-gpt-independent-sequential-audit.md`,
commit `3a3b4838`) showed that amendment 2's group-sequential test was valid only for independent, roughly
symmetric formation ICs, and that non-overlapping formations need not be independent even after factor
neutralisation. Its second finding (QT-GS-02) was that the protocol documents and the code disagreed.

**Code.** `research/prospective/group_sequential.py` (design), `research/prospective/sequential_validity.py`
(this study). Raw output, private: `/Users/apple/QuantTermResearch/robustness-study/sequential-validity-v3-20261202.log`
(sha256 `480764e2a7a7fdaf2b714d50d1e044e4f24a647661636d190cf69f68c677faa4`). Validation seeds (821603, 821604)
are disjoint from the calibration seed (20261202). 30,000 paths per cell; Wilson 95% intervals in the log.

## 1. The audit reproduces

The amendment-2 design (plain t, iid-Gaussian calibration, 60-session looks 3–12), on fresh seeds:

| Null | Single stream, α 5% | Family of 4, α 1.25% |
| --- | ---: | ---: |
| iid Gaussian | 5.0% | 1.3% |
| AR(1) 0.3 | **11.8%** | **4.4%** |
| AR(1) 0.6 | **23.3%** | **13.4%** |
| skew −2 | **17.3%** | **8.6%** |
| AR 0.3 and skew −1.5 | **21.5%** | **11.9%** |

These match the audit's figures (11.74%, 23.01%, 17.61%) within Monte Carlo error.

## 2. How much dependence and skew to allow: Indian evidence

The envelope is anchored on data rather than chosen freely. Monthly returns of NSE factor indices relative to the
Nifty 500, 2005–2026, from the Upstox candles already held for the Track 1 study (statistics only; no candidate
outcome is involved):

| Factor | Months | Lag-1 autocorrelation (95% upper) | Skew (95% interval) |
| --- | ---: | --- | --- |
| Nifty 200 Momentum 30 | 259 | 0.04 (0.16) | **−0.78 (−1.08 to −0.49)** |
| Nifty 100 Low Volatility 30 | 259 | −0.01 (0.11) | −0.20 (−0.50 to 0.10) |
| Nifty 50 Value 20 | 214 | −0.15 (−0.01) | +0.98 |
| Nifty 500 Multicap | 259 | 0.06 (0.18) | +0.04 |

Quarterly: momentum lag-1 −0.08 (upper 0.14), skew −0.94. Persistence is small; **negative skew from momentum
crashes is the real Indian risk** for a momentum-type candidate such as R2c. The envelope allows AR(1) 0.3
(about twice the persistence bound) and skew −1.5 (about 1.4 times the skew bound), t(3) tails, persistent
volatility regimes, and AR 0.3 with skew −1.5 together.

## 3. Designs compared (fresh seeds)

Power is at MATCHED CALENDAR INFORMATION: IC 0.03 per 60-session formation (0.6 standard deviations), which is
0.6/√3 per 20-session formation.

| Design | Worst null in envelope (single / family) | AR 0.6 | skew −2 | AR 0.6 + skew −2 | Power, Gaussian (single / family) |
| --- | --- | ---: | ---: | ---: | --- |
| A2: plain t, iid calibration, h 60 | 21.5% / 11.9% | 23.3% | 17.3% | 34.9% | 57.9% / 31.1% |
| E20t: plain t, envelope, h 20, looks 12/18/24 | 4.6% / 1.1% | 7.4% | 2.5% | 15.6% | **8.0% / 0.8%** |
| E60: AJ, envelope, h 60, looks 3/4/6/8 | 5.0% / 1.1% | 5.6% | 3.6% | 9.8% | 11.1% / 1.6% |
| **E20: AJ, envelope, h 20, looks 12/18/24 (adopted)** | **4.8% / 1.1%** | **6.6%** | **3.3%** | **8.4%** | **27.1% / 7.0%** |

- **Calibrating the plain t to the envelope restores validity but destroys power** (8%): its null distribution
  moves too much with skew and autocorrelation, so the boundary must sit far out.
- **The AJ statistic** (Johnson's 1978 skewness-corrected t, divided by an AR(1) variance inflation with
  Kendall's bias correction) is more pivotal across the envelope, which roughly triples the power at the same
  validity.
- **20-session information horizon**: three times as many non-overlapping observations in the same calendar time
  (about 24 in two years), so the corrections and the envelope check have data to work with. It is the standard
  IC horizon for momentum and fundamental signals.
- **Looks at 12, 18, 24**: the envelope check needs 12 observations, so a crossing at 6 or 9 could not be checked.
  Those readings stay exploratory and spend no α.

## 4. What this means

1. **The confirmatory information test is valid but slow.** At IC 0.03, two years of monthly formations give
   R2c about a 27% chance of a valid confirmation alone and 7% inside the family of 4. Amendment 2's 58% and 31%
   held only if the ICs were independent and Gaussian.
2. **It cannot be made fast without assuming what cannot yet be checked.** Two years hold about 24 monthly or 8
   quarterly observations of a series whose persistence and skew come from the calendar; no statistical device
   separates a positive mean from a slow zero-mean swing or an unseen crash on that much data (the peso problem).
3. **So early, useful conclusions must come from designs with many independent observations:** event studies
   with hundreds of events spread across dates, and cross-sectional questions answered on a long permitted
   history. That is where the research programme now puts its effort (`research_roadmap_2026-12-02.md`).

## 5. Limits

- The envelope is anchored on factor-index relative returns, a proxy for factor-neutral ICs. Neutralisation
  probably reduces skew; it may not.
- Outside the envelope the error is not guaranteed: up to 8.4% (single) and 3.0% (family) at AR 0.6 with skew −2.
- The envelope check downgrades only on evidence (one-sided 90% bounds), so a moderate breach in a short series
  can pass unflagged.
- Monte Carlo calibration error is covered by the margin (upper 95% bound ≤ α on the calibration seeds), and the
  rates in section 3 come from seeds not used to calibrate.
