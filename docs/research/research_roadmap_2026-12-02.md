# Research roadmap: from prospective waiting to answers in days (2 Dec 2026)

Owner priorities 3–6: genuine alpha across horizons, predictive information independent of price, adaptive
learning against frozen baselines, and a roadmap that does not wait years for every conclusion. Constraints
unchanged: no purchases, correspondence, restricted NSE archives or risk-limit changes; live trading hard-locked.

## The constraint that shapes everything

The monthly information test is now valid under realistic dependence and skew, but slow: about a 27% chance of
confirming an IC of 0.03 in two years for one candidate, 7% inside the family of 4
(`sequential_validity_2026-12-02.md`). **Waiting on prospective monthly ICs cannot be the main route to useful
conclusions.** Answers in days come from designs with many independent observations, long permitted histories,
and economics that can be computed exactly. The prospective ledgers keep running as the slow, clean safeguard.

## Tracks, ordered by expected value per week of work

| # | Track | Question | Data and legitimacy | First answer | Gate | Kill rule |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | **Structure (D9)** | The largest measured loss is structural: the approved book trails a passive core by about 4–9 pp/yr before any skill (`d9_structure_rerun_results`, erratum 1) | Done (Upstox-only) | **Available now** | Owner decision D9 | n/a |
| 1 | **Tender buybacks (B1)** | Does the small-shareholder trade earn more than the risk-free rate after era-C tax, costs and lock-up, and what are the real acceptance and post-record-fall distributions? | SEBI offer letters (public) and post-offer announcements; Upstox prices; simulator built | Days after collection | D-BB-1 (collection) | Lower 95% bound of era-C excess return ≤ 0 |
| 2 | **Fundamentals on history (F-H)** | Do QF4 quality, QF6 sector-relative value and SW1 earnings drift carry information in India on 2013–2026 history, with release-date discipline? | BharatStock Developer, verified first on its free tier (`data_sources_pit_2026-12-02.md`) | About a week after data | D-PIT-1 | Factor-neutral IC ≤ 0 or net-of-cost spread ≤ 0 in 2013–2020 (then 2021–2026 is not looked at) |
| 3 | **Corporate-action events (E2)** | Dividend surprises (this year vs last) and rights-issue announcements as long-side and avoid rules | Upstox corporate-action lists (collected daily since 30 Nov, announcement-dated) | Grows prospectively; historical depth to be checked | None (already permitted) | Pre-registered event count reached with net CAR ≤ 0 |
| 4 | **Independent information (I)** | Do monthly mutual-fund holding changes (first-party AMC disclosures), promoter pledges and shareholding shifts predict returns beyond price? | BharatStock (same decision as track 2); Upstox news and depth after the 7 Dec gate | After track 2's data | D-PIT-1; 7 Dec gate | As track 2 |
| 5 | **Prospective swing (P)** | R2 and R2c on the live ledgers; implementation shadows | Running (supervisor, v3 and v4) | Exploratory monthly from Jan 2027; confirmatory first look at 12 formations (about Dec 2027) | None | Amendment-3 rules |
| 6 | **Adaptive learning (L)** | Does a learned combination beat the frozen baselines net of costs? | Outputs of tracks 1–5 | Only once at least two candidates show positive net payoff | `promotion_gate` (paired, alternate-block, Holm) | Nothing is promoted without it |

## Why this order

- **Track 0 is the only lever with a measured, large effect today.** Before any alpha, the book's structure loses
  several points a year to cash drag; the decision package is ready.
- **Tracks 1 and 2 turn years into days** because each past event or firm-quarter is its own observation, and
  the history is permitted (public SEBI documents; a licence that explicitly allows personal backtesting).
- **Track 4 is the "independent information" the owner asked for**: institutional holdings, ownership and
  corporate decisions, not more technical indicators. Price-only setups already showed no selection alpha, and
  momentum variants are one bet here (R2 ≈ B1, Spearman 1.000).
- **Learning (track 6) comes last on purpose**: combining candidates that have no demonstrated net payoff only
  learns noise. Its machinery (net-payoff learner, deterioration monitor, promotion gate) is built and tested.

## Not doing

- More technical indicators or price-pattern variants.
- Re-spending looks already spent (H-EAR-01, H-INS-01, H-INS-02: all INCONCLUSIVE).
- Buying any data before a free verification passes, or scraping sites whose terms forbid it.
- Treating any historical exploratory result as authority: it can only nominate candidates for the registered,
  prospective rules.

## Owner decisions that unlock the next two weeks

| ID | Decision | Unlocks | Cost |
| --- | --- | --- | --- |
| D9 | Book structure | The largest measured lever | None |
| D-PIT-1 | Create a BharatStock free key; after verification, one month of Developer | Tracks 2 and 4 | ₹0, then ₹1,500 once |
| D-BB-1 | Collect SEBI buyback offer letters and post-offer announcements | Track 1 | None |
| D2 | Use of the held NSE inputs | Cross-checks of release dates | None |
