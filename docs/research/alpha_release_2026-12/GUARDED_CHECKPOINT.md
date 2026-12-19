# QuantTerm guarded branch • 19 December 2026

**Release blocked.** Source b4bb1ced on claude/takeover-20261129. Risk change c36446ac. No production deployment, broker action, forward promotion or paid acquisition. The source workspace and its running jobs remain separate. Never import simulated results into the forward ledger.

## Historical replay

The saved report spans 1 January 2018 through 16 October 2025, 7.79 elapsed years, 1,931 sessions, 2,887 filled portfolio trades. The fixed risk unit is ₹50,000. At 370.7 trades per year × −0.094R × ₹50,000 the loss is approximately ₹17.4 lakh per year. The implied cumulative loss is roughly ₹1.36 crore with constant sizing. This arithmetic extends past the starting ₹1 crore. It gives no evidence that a cash-constrained account could survive the entire path. It is a fixed-risk simulation, with no compounding.

|Increment|R per daily slot|Annual equivalent in ₹ lakh at 371 trades, rounded from R|
|---|---:|---:|
|Market drift|+0.092|+17.07|
|Candidate selection|+0.005|+0.93|
|Ranking|+0.001|+0.19|
|Plan exits versus holding|−0.067|−12.43|
|Trigger versus next open|−0.023|−4.27|
|Gross subtotal|+0.008|+1.48|
|Fees, taxes and modeled slippage|−0.042|−7.79|
|Sizing cap|+0.002|+0.37|
|Net slot result|−0.032|−5.94|
|Unresolved change of weighting, fills and book capacity|−0.062|−11.50|
|Executed trade result|−0.094|−17.44|

Annual equivalents rescale the rounded daily effects for comparison. They cannot be booked as independent realized costs. A slot includes zero for a missed fill. The portfolio filters to filled names and excludes duplicates and positions without capacity. The gap is a reconciliation residual, with no causal allocation yet. Turnover scales annual costs and is not a second debit. The slot timing effect has t −1.4, exits −2.5, friction −62.8. The original report lacks traded rupee volume and the day-level covariance needed for an annual confidence interval. Never add up component t values.

Run `python3 scripts/reconcile_cached_replay.py --cache /path/to/replay` privately where dataset.parquet and prediction_report.oos.parquet already exist. This checks row order, sample counts and rounded means, computes gross and net on identical trades, two-way turnover, a 95% HAC interval with 10 session lags including idle days, and a bridge through slot weighting, fills and capacity. It fits no model. Keep the parquet files private. The script passed fixture tests. Its real output is pending.

### Learned ranking

The 2019–2025 comparison uses 679,260 candidates and 1,686 sessions. Fixed −0.024R plus 0.036R improvement gives ridge +0.012R per slot net. Approximate normal 95% intervals from rounded HAC statistics are +0.009 to +0.063R for the difference (t 2.65) and −0.012 to +0.036R for the level (t 0.97). Momentum earned +0.025R, 0.013R above ridge. Neither the −0.094R executed-trade figure nor the −0.042R production cost should be substituted into this comparison. The production gross margin of 0.008R cannot cover 0.042R friction. For ridge, absolute profitability is unresolved. No measured ridge account-level loss attribution is available here.

### ALR-L1 stays SHADOW with no capital

The original builder describes momentum 12–1, a 1.5× stop distance and a ten-session limit. Its retrospective +0.034R per slot (t 2.87, 1,682 sessions, 5 of 7 positive years, ₹2.72 lakh annual simulation, profit factor 1.12) follows 40 policy cells and 12 ranking-policy comparisons. Selection on 2018–2021 overlaps scoring in 2019–2021. A normal one-sided p around 0.0021 would be about 0.107 after a simple 52-test Bonferroni sensitivity check. That is illustrative, not a selection-adjusted estimate of returns. Only 12 of 1,724 delisted or suspended names were served. If missing names replaced 2%, 3.4% or 5% of picks and trailed by 1R each, the result would become +0.014R, zero or −0.016R. Actual bias remains unknown. Both 2019 and 2025 lost. Preserve the original dated registration and hash. Do not recreate it or restart its clock.

## Synthetic comparison

[Aggregate results](guarded/paired.json) cover 16 scenarios × seeds 400–429, 480 runs. Compare the legacy expanding learner with a 36-cohort start and feedback delayed 90 sessions against the adaptive learner receiving settled outcomes. This changes two things together. The fixed arm sees identical input. These are synthetic engineering measurements.

|Metric|Legacy|Fixed|Adaptive|
|---|---:|---:|---:|
|Mean realized rank IC|0.0477|0.0414|0.0734|
|Expected top five R per slot on planted signals|0.0713|0.0612|0.1100|
|Mean maximum drawdown of equal-slot curve in R|17.35|18.76|10.09|
|Recovered within segment|318/570|196/570|510/570|
|False positive screens on null markets|5/60|3/60|2/60|
|Sudden reversal recovery|0/30|0/30|30/30|
|Sudden reversal transition loss in R|12.43|11.64|1.00|
|Mean maximum drawdown after including both reversal regimes in R|51.50|48.30|7.67|

Recovery requires 20-session expected top-five performance to reach half the planted ideal within the segment. The adaptive arm detected 184 of 570 changes explicitly. It detected all 30 sudden reversals at median 22 sessions and recovered at median 37 sessions, p90 57. Its first ten sessions after those reversals still averaged −0.167R per slot. Transition loss compares up to 60 sessions with a learner given the true break. Null tests use one terminal one-sided 5% HAC screen versus the cohort. This is a false-positive frequency for a screen, not a discovery rate across the alpha search. Drawdown actually worsened on the two random markets from 18.79R to 19.84R. No production claim follows.

Reproduce only when needed with `OPENBLAS_NUM_THREADS=1 python3 -c 'from research.synth_lab.adaptation import measure; import json; print(json.dumps(measure(seeds=range(400,430),workers=3),indent=1))'`. The separate scanner batch finished. See the results below. The discarded initial run lacked scanner dates. A guard now rejects undated and empty runs.

## Data and release handoff

The Git snapshot omits seed_state.json, fill_model.json, lead_ALR-L1.json and the release data_sufficiency.json, allocator_queue.json and scorecard_replay.json. These block four original tests. In the originating private workspace, run the supplied packer from its repository root with `python3 scripts/pack_alpha_evidence.py /tmp/alpha-private.zip`. Send only through an approved private channel. The file is permission restricted and unencrypted. Verify the manifest and original independent registration hash before restoration. Never publish the archive or keys. Re-run the original tests after restoration.

1. On the Mac with the source scripts, run `cd ~/0to100 && python3 scripts/export_dalalos_ledgers.py`. Transfer only Desktop/dalalos_request_ledgers.tar.gz privately.
2. In the authorized workspace set QT_MACHINE=cloud and QT_DALALOS_LEDGER_ROOT to an absolute private directory outside the checkout. Run `python3 scripts/import_ledger_export.py /private/path/dalalos_request_ledgers.tar.gz`. Reconcile counts and totals against the provider, including any post-export debits.
3. Confirm licensed research and storage rights and verified maximum charge per request. Set MAX_CALL to that number. Run `python3 scripts/prepare_dalalos.py --root "$QT_DALALOS_LEDGER_ROOT" --max-credits-per-call "$MAX_CALL"` offline. Only a preview. Restore previously acquired data privately. Never rebuy missing copies automatically.
4. Only after authorization, secure-card key injection as DALALOS_API_KEY, fresh complete export, exclusive purchasing window across both machines and private backup readiness, append `--dataset delivery --authorised-exclusive-pilot`. Repeat individually for cash and participant only if permitted. The ledger reserves remaining Mac collection credits within 17,000 monthly and caps cloud spend at 5,000 total. An unresolved debit blocks retries. Reconcile any pending marker manually. Sync both machines before further purchases.
5. Check EQ delivery against volume and dated references, FII/DII cash against buys less sells, and participant OI by client and session. Participant data is market-wide. Contract-level OI still requires a separate approved source. Validate completeness, point-in-time availability, publication lags, identity and revisions before releasing any quarantined dataset. No automatic strategy activation. Keep the reserved window excluded.

Remote real-data acceptance was blocked by the source permission gate. Preserve it. Broker, physical Mac, Telegram and Emergent runtime remain unverified here.

## Completed scanner batch and corrected fallback

The [original 68 simulations](guarded/pipeline68.json) used 17 scenarios, two seeds, with and without faults, 100 sessions each. Of 6,800 scheduled sessions, 34 were deliberately missed, 6,766 scanned, 6,748 froze and 6,068 settled. The mean of run maximum percentage drawdowns was 5.78% clean and 6.16% under faults. The harness reported 270/272 handled events, including possible no-op corrupt bars when no position was open. This measures the scanner, adaptive service and paper book on artificial daily bars in a cold start. No broker, live Telegram or physical storage outage was tested.

Two hollow scans correctly stopped the learner but reversed ties when converting ascending ordinal ranks to descending scores. Fake breakouts reversed fourth and fifth. Bear switched the fifth name. The [preserved score vectors](guarded/tie_recheck.json) reproduce both. Across all 3,421 frozen zero-influence decisions, there were 93 full-order mismatches including 15 top-five ordering errors. The corrected ranker matched all 3,421 stored benchmark orders in an isolated zero-weight recheck. Trade-page suspensions and other limits remain separate.

The [two additional 100-session runs](guarded/retry_pair.json) covered bear seed 2 and fake breakouts seed 1 with fault injection. Each settled 89 cohorts and passed 8/8 checks. These paths differ from the originals because the original generator salted scenario names per interpreter. The reference stream numbers from the retries are now fixed in market.py. The entire initial batch was not repeated. No result was pooled with market evidence.

## Release gates and resume point

- Unknown option or futures notional blocks new exposure. Futures planned loss is included in the locked option budget. Missing margin, inconsistent size and invalid loss estimates block admissions. Closing and reconciliation remain available. No limits were relaxed.
- 72 focused checks passed. The wider local subset had 261 passes and five failures, four missing-artifact failures and one missing Streamlit import. The two later order and stream regression tests passed independently. Counts overlap.
- GitHub at 32fb2c01 passed 11/12 canonical groups, including the full money path and broker files. Product acceptance, UI, host migration, advisory and FinTel passed. The missing private originals failed four adaptive tests and the real-data source gate refused access. This precedes the final mixed-book and tie corrections. Check GitHub Actions on the final commit before release.
- Resume from the original private workspace with the model and report archive plus the offline aggregate reconciliation above. Do not recreate the registration, repeat the search, substitute synthetic training state or access the holdout. Rerun affected checks after restoring the originals, verify source permission independently, then complete Mac, broker and messaging verification before deployment. The existing live lock remains in force.
