# Pre-registration: does QuantTerm have genuine stock-selection alpha? (PR-2026-12-26-SELECTION-FACTORIAL)

| Field | Value |
|---|---|
| ID | PR-2026-12-26-SELECTION-FACTORIAL |
| Registered | 26 Dec 2026, about 09:05 IST (host `date`) |
| Agent | lossattr |
| Branch | `claude/agent-lossattr-20261226` |
| Relationship to earlier work | A new extension of PR-2026-12-26-SIM-LOSS-ATTRIBUTION. That registration, its seeds (1–3, 7301–7320) and queue job 01f are unchanged. |
| Commit order | This file is committed before the factorial code exists. |
| Evidence class | SYNTHETIC LABORATORY, NOT MARKET EVIDENCE. Nothing here tunes the product. |

## 1. Why

The registered month confounded three things: market direction, crashes, and predictive skill.

- Per trade, the planted signal was at most 0.03 R.
- The per-name planted drift was 7 bp·z per day, against about 160 bp/day of idiosyncratic noise.
- That level may be economically impossible to exploit. This study tests that explicitly instead of assuming it.

## 2. Controlled markets (new module)

The markets are built by a new module, `research/synth_lab/selection_factorial.py`.

- It does not touch `market.py` (its SCENARIOS, STREAMS or seeds).
- It does not touch `participation_scenarios.py`.

**Return model.** For name j on session t:

```
r_jt = beta_j*m_t + f_{sector(j),t} + k*s_t*z_j + idio_j*eps_jt
```

| Term | Specification |
|---|---|
| Universe | 60 names |
| Sectors | 10, assigned `j % 10` (the pipeline's mapping) |
| Sector factor vol | 0.5%/day |
| Beta | as in `market.py` |
| Idiosyncratic vol | as in `market.py` (about 1.6%/day) |
| Signal drift | `k = signal_bp/2/1e4`, the `market.py` convention |
| Warm-up | 290 sessions. The warm-up carries the signal at strength +1 whenever the cell has a signal, so the scanner can see it in prices. |
| Evaluation sessions | 40 |
| Bars | OHLCV constructed as in `market.py` |
| RNG | `default_rng([seed, crc32(cell_name)])` |

**Cells.** L is `signal_bp`, taking the values {14 (the current level, 7 bp·z), 60, 150}.

| Cell | Market drift | Market vol | Signal | Event |
|---|---|---|---|---|
| S1_drift_nosignal | +10 bp/day | 0.9% | 0 | none |
| S2_flat_predictable_L | 0 | 0.9% | +L | none |
| S3_falling_outperformers_L | −15 bp/day | 0.9% | +L | none |
| S4_signal_no_market_L | 0 | **0** | +L | none |
| S5_crash_no_reversal_L | +4 bp/day | 0.9% | +L throughout | −6% crash on eval session 20, then vol ×2.2 for 14 sessions |
| S6_reversal_no_crash_L | +4 bp/day | 0.9% | +L, then −L from session 20 | none |
| S7_noise | 0 | 0.9% | 0 | none |

That gives 2 + 5×3 = **17 cells**.

## 3. The QuantTerm ranking under test

For each evaluation session, the production path runs exactly as in `pipeline.run_one`:

1. the scanner (`pipeline._scan`)
2. `product.adaptive.service.Service`: freeze, then settle, then lane

No book is run here, and no faults are injected.

From each session I log:
- `order`: QuantTerm's full ranking of the eligible cohort
- the lane picks (the top 5)
- the scanner plans of the cohort

The ranking never sees the truth.

## 4. Measures (per run, then clustered by seed)

**Horizon.** Forward return of name j from signal session i: `C[i+h]/C[i] − 1`, with h = 5 (the primary horizon) and
h = 10 (secondary).

### 4.1 Information (P1)

- **Rank IC:** the Spearman correlation between QuantTerm's rank (`order`) and the forward return, over the cohort.
  Computed on three versions of the return:
  - raw
  - beta-adjusted: minus `beta_j*Σm`
  - beta+sector-adjusted: further minus the sector's mean residual over the universe

  Each run's value is the mean over sessions.
- **Signal-oracle IC:** the same, using `z·sign(s_{i+1})`. This is the information ceiling inside the cohort.
- **Quantile spread:** top tercile minus bottom tercile forward return, by QuantTerm rank. DIAGNOSTIC only; no
  short is ever executed.

### 4.2 Two contracts

| Contract | Rules |
|---|---|
| **QT contract** | The paper book's own rules: the same engine as PR-2026-12-26-SIM-LOSS-ATTRIBUTION, `sim_trade_attribution.simulate`, which equals `PaperBook` to 1e-9. Buy-stop on the scanner plan, 2-ATR stop, 2R target, 2% breakeven, 10-session hold, India costs plus 3 bp slippage, 0.5% risk sizing. |
| **Simple contract** | Long at the next open, exit at the close of session i+h, equal notional, India costs plus 3 bp per side. |

### 4.3 Portfolios

Each portfolio is formed at signal session i and executed from session i+1.

- **QT top-5:** the lane picks.
- **EW-set:** every cohort name; this is the same eligible set.
- **SIGNAL ORACLE (in set):** the top 5 of the cohort by `z·sign(s_{i+1})`.
- **SIGNAL ORACLE (universe):** the top 5 of all 60 names by `z·sign(s_{i+1})`. Simple contract only, because only
  cohort names have plans.
- **HINDSIGHT ORACLE (universe):** the top 5 by realised `O[i+1] → C[i+h]`. Simple contract.
- **EW-universe:** simple contract.

The two oracles are diagnostic only and are reported separately. No mechanism may consume truth.

### 4.4 Economic acceptance (executable, long only)

- The QT top-5 and the signal-oracle-in-set orders are replayed through the real `PaperBook`, with:
  - India costs and 3 bp slippage
  - the concentration gate
  - a daily cap of 8 and at most 20 positions
  - Rs 1 crore of capital
- Metric: month result as % of capital, realised plus marked.
- Turnover is the number of positions opened per session and the notional opened per session as % of capital.

### 4.5 Separating the three capabilities (P4)

Each capability is measured before anything is combined.

1. **SELECTION** = QT top-5 minus EW-set. Same eligible set, same contract, equal notional per position.
   - Reported raw and beta-adjusted per position.
   - Reported under both contracts.
   - Because selection is measured relative to the same set, a rising market cancels out. A rising market is never
     counted as selection.
2. **PARTICIPATION:** an equal-weight universe basket, close-to-close.
   - Exposure is decided at close t and earns t+1. Switching cost is |Δexposure| × 0.125%.
   - Declared stand-in rules:
     - (a) always in
     - (b) TREND20: in when the EW index is above its 20-session mean
     - (c) BREADTH50: in when more than 50% of names are above their 50-session mean
     - (d) HINDSIGHT: in when the next session's basket return is > 0. This is a diagnostic ceiling.
   - Contribution = rule minus always-in.
   - This is independent of selection. The participation agent's governor is NOT evaluated here.
3. **EXECUTION/MANAGEMENT:** the same QT top-5 names.
   - QT contract minus simple contract, at matched notional: the simple contract's notional per position equals the
     cell's mean QT-contract notional.
   - Also QT contract with costs at zero vs actual.

**Selection is always reported with exposure always on.** No participation filter is applied to the selection
numbers, so a governor cannot conceal weak selection.

### 4.6 Uncertainty

- Seeds 61001–61008: 8 per cell, the same numbers in every cell, with the stream separated by cell name.
- The unit of inference is the seed. For each number I report the mean over seeds, a t 95% interval with 7 df, and a
  seed-bootstrap 95% interval (2000 resamples, rng seed 20261226).
- **Seed check (09:00 IST):**
  - 61001–61008 do not appear in the repo, `20261224_research` or the participation agent's tree.
  - They are disjoint from 1–3, 7301–7320, the acceptance authority's DEVELOPMENT and VALIDATION sets
    (52600–52799, 52900–52959), 0–9, 100–129, 1000–1009, 2000–2004, 3001 and 4100–4109.
  - The RESERVED set is hidden by design. 61001–61008 lie outside every published range, and I never open the
    reserved file.

## 5. Decision rules

### 5.1 Classifying each cell by the signal oracle

The metric is the universe signal oracle, under the simple contract, net per position, at h = 5.

| Classification | Condition |
|---|---|
| ECONOMICALLY_IMPOSSIBLE | mean ≤ 0. The cell is not counted against the learner. |
| MARGINAL | mean > 0 but the t95 lower bound is ≤ 0 |
| POSSIBLE | t95 lower bound > 0 |

The same classification under the QT contract (the in-set oracle) is reported alongside.

**The explicit test of the current level:** for L = 14, I report the classification of S2 and S4.

### 5.2 Selection alpha in one cell

A signal cell shows SELECTION_ALPHA when both of these hold:
1. the beta+sector-adjusted IC has a t95 lower bound > 0, and
2. SELECTION (QT top-5 minus EW-set, simple contract, net) has a t95 lower bound > 0.

In the no-signal cells (S1, S7), either condition being met is a FALSE_POSITIVE.

### 5.3 QuantTerm overall (P1)

**GENUINE_SELECTION_ALPHA** requires all three:
- SELECTION_ALPHA in every POSSIBLE cell that has L ≥ 60 and a constant signal (S2, S3, S4, S5);
- no FALSE_POSITIVE in S1 or S7;
- in S6, the IC after the flip is reported. It is not part of this verdict.

**Otherwise:**

| Verdict | Condition |
|---|---|
| PARTIAL | some qualifying cells show alpha |
| NONE | no qualifying cell shows alpha |

### 5.4 Capture

- **Selection capture** = (QT top-5 − EW-set) / (signal-oracle-in-set − EW-set), simple contract. It is reported only
  where the denominator's t95 lower bound is > 0.
- **Total capture** = QT top-5 net / universe signal-oracle net.

## 6. Limitations (stated in advance)

- The markets are synthetic and simple: linear factors and a constant score.
- The lane learner barely settles in 40 sessions, because labels take 10 sessions. The ranking is therefore mostly the
  fixed rule plus the warm-start seed.
- The simple contract ignores the order of events inside a bar.
- Overlapping holds are treated as independent positions inside a run. Inference is only at the seed level.
- The participation rules are stand-ins, not the governor.
