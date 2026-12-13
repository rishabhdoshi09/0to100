# QuantTerm knowledge catalogue v1 (13 Dec 2026)

`catalogue_v1.json` is the machine-readable knowledge universe for QuantTerm's native discovery. P2 will load
it into the mechanism catalogue and Scientific Memory. It is **knowledge, not rules**:
- nothing in it is a setup QuantTerm must trade;
- no published result in it is treated as verified alpha.

It was built from a lightweight literature survey (page reads and searches only). No backtest was run, and no
holdout was touched.

## Contents

| Section | Count | What it holds |
| --- | ---: | --- |
| `sources` | 30 | Each with an evidence class and a verification status: READ / SEARCH_SUMMARY / DEVELOPER_KNOWLEDGE |
| `mechanisms` | 29 | Per entry: economic mechanism, disclosed definition, primitives, data needs with point-in-time notes, horizon, published results, limitations, costs and capacity, India suitability, QuantTerm's prior tests, whether it adds new information, whether the grammar can express it, status |
| `primitives` | 12 fields, 25 operators | The typed grammar the mechanisms decompose into (depth ≤ 3, fixed windows, no look-ahead) |
| `methods` | 9 | Native discovery and validation methods, with the principle adopted from each |
| `rejected_or_duplicate` | 12 | What QuantTerm already tested, with scope (a null result is scoped, not universal) |
| `datasets` | 18 | AVAILABLE / PARTIAL / PERMISSION_REQUIRED / NEEDS_VENDOR / NEEDS_VALIDATION / UNAVAILABLE |
| `backlog` | 12 | Ranked by evidence, novelty, feasibility and information value |

## What the survey found

1. **The strongest Indian academic evidence is for fundamental quality**, and QuantTerm cannot test it yet.
   - The IIMA working paper (Jacob, Pradeep, Varma 2022) reports a QMJ four-factor alpha of 0.92% a month and
     0.69% a month long-only. Long-only viability is mainly in large caps.
   - Testing it needs point-in-time fundamentals, a vendor decision for the owner. That is the
     highest-information data gap.
2. **The price-based effects with Indian support are momentum and low volatility.**
   - Evidence: the IIMA library and NSE factor indices, but those index histories are backfilled.
   - QuantTerm's own tests did not confirm them (12-1 not significant; LOWVOL failed held-out), and XS8
     tests momentum variants now. They are duplicates unless the information is new.
3. **Forced flows are the most India-specific mechanisms**, and mostly blocked on data permission.
   - F&O bans: the liquidity and volatility effect is documented; the return effect is untested anywhere
     found.
   - Index changes: temporary price pressure.
   - Others: surveillance lists, pledges, fund flows.
4. **New information available in data QuantTerm already holds:**
   - overnight vs intraday return components (Lou, Polk, Skouras 2019);
   - lottery demand / idiosyncratic volatility (Bali, Cakici, Whitelaw 2011);
   - announcement timing and attention;
   - same-month seasonality.

   These top the testable backlog, after admitting 2010–2013 as an unconsumed sample.
5. **Commercial platforms add little evidence.**
   - Most Indian products are technical-indicator, options or execution tools with undisclosed or
     illustrative results.
   - Kalpi and MomentumPro disclose factor-style rules but no out-of-sample results.
   - MarketFriction discloses a results-event study (no costs, overlapping events).
   - Quantpedia and QuantConnect are academic-anomaly digests, US- and global-centred.
6. **Native discovery methods:**
   - grammar-constrained search (AlphaCFG) for validity;
   - quality-diversity in evolutionary search (AutoAlpha) to avoid re-mining one region;
   - a set-level objective that rewards marginal contribution (AlphaGen);
   - ML only as a combiner of strong characteristics (Gu, Kelly, Xiu 2020);
   - cumulative and online multiple-testing control.

   Expect about a 58% post-publication decline for published US anomalies (McLean & Pontiff 2016,
   developer knowledge; the page was inaccessible).

## Access limits met (not bypassed)

- x.com: HTTP 402.
- Wiley (McLean & Pontiff): HTTP 403.
- quantifiedstrategies.com: bot verification.
- jivanimarkets.com: HTTP 403.
- chartink.com: rendered empty.
- Paywalled full texts: abstracts only.
