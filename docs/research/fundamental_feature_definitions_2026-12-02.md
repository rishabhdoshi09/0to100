# Fundamental, news and depth feature definitions (before activation, 2 Dec 2026)

**Status:** definitions only. The fundamentals, news and depth capabilities
are approved in stages (owner, 1 Dec). They start only after the five-session
qualification (7 Dec at the earliest) and each one's own validation, one
capability at a time. Nothing here is computed on live data yet.

**Why these, and in this order:** the technical scanner failed (no selection
alpha; −0.17% against the equal-weighted market). Every registered price
candidate turned out to be one momentum bet (R2 ≈ B1 ≈ R2b). A feature earns a
place here only if it carries a **different economic mechanism**, mapped to a
JKP theme (`methodology_transfer_2026-12-02.md`, M2).

## What the source serves (measured 30 Nov; field names checked 2 Dec in the private pilot store)

| Dataset | Fields | History per response | Dated? |
| --- | --- | --- | --- |
| Quarterly income statement | revenue, operating_profit, net_profit; full: Revenue, Other Income, Total Revenue, Total Expenses, Profit Before Tax, Tax, Profit After Tax, EPS Basic, EPS Diluted | latest 4 quarters | period label only |
| Yearly income statement | same | latest 4 years | period label only |
| Balance sheet | total_asset, total_liability; full: Current/Non-Current Assets and Liabilities, Net Current Asset, **Equity Capital**, Total Assets | latest 4 years | period label only |
| Cash flow | operating, investing, financing | latest 4 years | period label only |
| Key ratios | EV/EBITDA, P/B, P/E, Quick Ratio, ROA, ROCE, ROE, **each with a sector value** | current | undated |
| Share-holdings | promoters, fii, mutual_funds, other_dii, retail_and_other (%) | latest 4 quarters | period label only |
| News | heading, summary, link | last 7 days | `published_time` |
| Full quote v3 | 5-level depth, circuit limits, prev_close_price, last trade time | live | exchange time |

**Point-in-time rule (all fundamentals):** a value exists for QuantTerm from its
first `observed_at` (`research/sources/upstox_fundamentals.py`), never from its
period end. Restatements are new observations; a feature uses the latest
observation at or before the freeze's commit time. History deeper than 4
periods exists only as the union of earlier snapshots (so year-on-year
comparisons start one results season after activation).

## Features

| ID | Theme (JKP) | Definition | Mechanism and evidence | Expected sign | Cadence / first usable | Pitfalls handled |
| --- | --- | --- | --- | --- | --- | --- |
| **F1 accruals** | Earnings quality | (PAT_y − CFO_y) / mean(Total Assets_y, Total Assets_{y−1}), latest fiscal year | Investors fixate on earnings and miss their accrual component (Sloan 1996); OSAP `Accruals` t 4.71, `AbnormalAccruals` t 8.43 | − (low accruals better) | annual; from the first yearly snapshot | Banks/NBFCs excluded (operating cash flow has a different meaning); needs both years' assets |
| **F2 implied share count** | Issuance (input) | shares_q ≈ PAT_q / EPS Basic_q, when both are non-zero with the same sign | Gives a quarterly share count from served fields; validated against Equity Capital / face value where the year matches | n/a | quarterly; from activation | Undefined near zero profit (dropped, never imputed); splits/bonuses re-based with corporate actions |
| **F3 net issuance** | Issuance | log(shares_q / shares_{q−4}) from F2, net of split/bonus factors from the collector's corporate actions | Firms issue when overvalued and buy back when undervalued; OSAP `ShareIss1Y` t 7.08 | − | quarterly; one season after activation | The same F2 caveats; preferential allotments count as issuance (this is the point) |
| **F4 promoter stake change net of issuance** | Issuance / insider | Δ(promoters % × shares) between quarters, scaled by shares, with F3 ≈ 0 required | Separates promoter buying from mechanical % changes (review F4: buybacks raise %, allotments are issuance). Feeds **R3b** | + | quarterly; one season after activation | Requires F2 in both quarters; otherwise no value |
| **F5 institutional flow** | (ownership) | Δ(fii + mutual_funds %) quarter on quarter | Slow-moving informed and fund flows; exploratory, India-specific | + (weak) | quarterly | Index-inclusion events confound it; reported, not a candidate yet |
| **F6 sector-relative value** | Value | mean pct-rank of [sector P/E / P/E, sector P/B / P/B, sector EV/EBITDA / EV/EBITDA], each only when both values are positive | Value within the sector, not a sector bet (review F10). The ratio pairs come from the same response | + | monthly snapshot; from activation | Negative earnings dropped per ratio; financials use P/E and P/B only |
| **F7 sector-relative profitability** | Profitability | mean pct-rank of [ROE − sector ROE, ROA − sector ROA] | Profitable firms earn more (Novy-Marx; OSAP `CBOperProf` t 3.17) | + | monthly snapshot | ROCE left out for financials |
| **F8 YoY revenue growth** | Fundamental momentum | Rev_q / Rev_{q−4} − 1, Rev_{q−4} from any earlier snapshot | Seasonal difference, not q/q (review F5); feeds **R4b** | + | quarterly; one season after activation | Never q/q |
| **F9 YoY profit growth, scaled** | Fundamental momentum | (PAT_q − PAT_{q−4}) / mean(|PAT| over observed quarters) | Earnings surprise proxy without consensus (SUE-like) | + | quarterly; one season after activation | Scale floor to avoid tiny denominators |
| **F10 asset growth** | Investment | Total Assets_y / Total Assets_{y−1} − 1 | Low investment, high returns (Cooper, Gulen & Schill 2008; JKP Investment) | − | annual | Mergers inflate it (flagged by corporate actions) |
| **F11 leverage** | Financial strength | total_liability / total_asset; Quick Ratio | Distress risk; reported as a control, not a candidate | ambiguous | annual / monthly | Financials excluded |
| **N1 news event class** | (information arrival) | Per name per session, counts by class: results, order/contract, rating change, management change, regulatory action, fund-raise/QIP/preferential issue, pledge, buyback; classified from heading and summary by a fixed lexicon (versioned) | Under-reaction to firm-specific news (slow diffusion); issuance news negative (F3) | class-specific | daily, `published_time` (as observed) | Classifier versioned and hashed; no LLM labels until a model's training cut-off postdates its evaluation window (FinGPT hazard, M14) |
| **N2 news attention** | (attention) | Articles in the last 5 sessions / trailing 60-session mean | Attention-driven buying, then reversal (Barber & Odean) | − (next weeks) | daily | Market-wide news days normalised by the cross-sectional median |
| **D1 closing spread** | Cost model | (best ask − best bid) / mid in the last full-quote snapshot | Per-name cost instead of one 45.6 bp constant: makes the decision sheet's expected cost per name real | n/a (cost) | daily, after the depth gate | Snapshot time recorded; illiquid names flagged |
| **D2 circuit proximity** | (limits) | (upper circuit − last) / last, and limit hits over 20 sessions | Price-limit continuation/magnet effect; exploratory | ambiguous | daily | Reported only |

## Use

| Feature | Feeds |
| --- | --- |
| F1, F3, F6, F7, F10 | Future candidates in **missing themes** (Earnings quality, Issuance, sector-neutral Value/Profitability, Investment). Each is registered separately, with the mutual-correlation test (M1) against every registered candidate on a freeze, a 60-session or annual horizon (M8), and a prior stated as an IC (M12) |
| F4, F8, F2 | R3b, R4b (successors in the R1–R5 review) |
| F5, F11, N2, D2 | Diagnostics and controls only, until there is a reason that does not come from outcomes |
| N1 | Event clocks for event candidates (R5b's window could use the first news timestamp instead of the snapshot gap) |
| D1 | The decision sheet's per-name cost |

## Capability checks before each activation (in order)

1. **Fundamentals:** `upstox_intel validate fundamentals` (≤ 3 requests); then,
   over the first two collected sessions: coverage of eligible names per
   dataset (target ≥ 80% for statements, ≥ 90% for ratios), parse rate of each
   field above, the F2 implied-share check against Equity Capital where a year
   matches (median absolute error reported), and the restatement rate.
2. **News:** a 3-request validation; the share of eligible names with at least
   one item in 7 days; the timestamp rule (`published_time` ≤ observed_at); the
   lexicon's class coverage on a held-aside sample read by a human.
3. **Depth:** a 3-request validation; snapshot time against the close; spread
   distribution against the 45.6 bp model.

**Nothing in this document creates a prediction, a candidate or a BUY.**
