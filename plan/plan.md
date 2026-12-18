# QuantTerm: Integrated Daily Trading Terminal (Release Candidate)

QuantTerm analyses Indian equities and index F&O every trading day, ranks opportunities by calibrated net expectancy, paper trades those that qualify and learns from settled outcomes.
This release turns the existing research, paper book, learning and Telegram components into one dependable daily workflow, with live-money execution permanently locked.

## Who it's for

A single operator running QuantTerm on an older MacBook Air with external USB storage, who wants a daily decision desk needing minimal manual intervention.

## Core features and experience

- **Correct code base first.** The key commits (9a17262b, 78fec9c5, 06bb5af1, 95465ae7, 391c05f2, 43616c81, 428a2aac), the four `claude/*` branches and anything developed after them are compared against the current work. Only the correct working versions are integrated, selectively, with no blind merges.
- **Honest probabilities.** Each opportunity carries a win probability calibrated on past settled outcomes, an uncertainty range, effective sample size, fill probability, target and stop probability, and net expectancy after Indian charges and slippage. Scores and strategy agreement are never shown as probabilities. Where there is too little evidence, the terminal says "insufficient evidence" and gives no number.
- **Ranking by expected profit.** Opportunities are ordered by net expectancy after costs, execution and portfolio risk. The ranking is checked chronologically out of sample against simple benchmarks (equal weight, plain momentum, random selection), and the result is shown, including when the ranking does not beat them.
- **Top five while nothing is proven.** The daily top five shows the best unproven candidates, clearly labelled as exploration. When calibrated probabilities are unavailable, candidates are ordered by a transparent, deterministic exploration ranking with its full reasoning shown, and no probability or expectancy figure is displayed. They are never presented as validated.
- **Exploration cap, not a quota.** Eight experimental paper trades a day is a maximum. Fewer, or none, are taken when fewer candidates qualify.
- **Selection scorecard.** The performance of the daily top five is tracked against the whole eligible universe for the same day and holding period, so it is visible whether selection is improving, flat or worse than the universe.
- **Market context.** Regime, breadth, sector strength, relative strength, momentum, liquidity, delivery, volatility and derivatives positioning are completed where permitted data exists. Each factor's incremental usefulness is measured and reported, and factors that add nothing are labelled as such. Fundamentals are included only where a permitted source already exists.
- **Five clear decision states.** ENTER NOW, WAIT FOR TRIGGER, RESEARCH ONLY, AVOID and NO TRADE. Every rejection has a stated reason, and NO TRADE remains a valid outcome when nothing qualifies even for exploration.
- **Protected paper trading, equities and index F&O.** Equities stay central. Nifty and Bank Nifty futures and options also enter the paper book, with lot sizes, margin, expiry handling and F&O charges. Stock F&O is analysis only. F&O paper trades use actual option premiums, executable bid and ask prices, current lot sizes, margin, expiry and a liquidity check; a contract without a usable quote or enough liquidity is rejected with that reason. Entries are automatic for qualifying opportunities, with realistic fills, slippage, position monitoring, exits, accounting, reconciliation, crash recovery and duplicate prevention. Limits stay at 1% risk per trade, 10% per name and 5% aggregate open risk, plus any stricter existing limit, and apply to F&O positions too.
- **Three trade lanes, kept separate.** VALIDATED (currently empty), EXPLORATION (up to 8 experimental paper trades a day) and SHADOW (tracked, no capital). Performance is tracked per lane. Historical simulations are always labelled as simulations, never as observed paper trades.
- **Native learning loop.** Discover, preregister, test, reject, remember, predict, evaluate and improve, with no external AI model inside QuantTerm. V4/V5/V6 strategies are verified end to end: each must generate predictions, have them settled, feed learning and visibly influence later decisions. Champion/Challenger workflows are verified, with a learning ON versus OFF comparison on identical inputs. The existing autonomous research is integrated into the daily cycle now, not postponed. Every strategy is labelled as either "software functioning" or "statistically proven"; the two are never merged.
- **Telegram reporting.** The existing Telegram integration and its environment variables are reused; no new credentials are requested. Alerts cover the pre-market outlook, top opportunities, paper entries, exits, daily P&L and critical system failures, and each alert is sent only once.
- **Light on the Mac.** Repeated ledger rewrites, excessive disk writes, blocking jobs, stale data, duplicated scheduling and recovery failures are fixed.
- **Daily automation.** One-command startup, Zerodha login, automatic scans, readiness by 09:00 IST, after-close settlement and overnight research.
- **Release package.** A dedicated integration branch, one single-command Mac installation and verification script, and backup and rollback commands.

## User flow

1. Run one command and complete the Zerodha login once for the day.
2. By 09:00 IST the dashboard and Telegram show the readiness status, market outlook and strongest sectors.
3. Scans run automatically. The top five opportunities appear with lane label, entry, target, stop, quantity, capital, rupee risk, probability, expectancy, holding period, rationale and invalidation.
4. Qualifying opportunities are paper traded automatically; the others show their state and reason.
5. Positions are monitored and exited by rule. After the close the book settles and reconciles, and the daily P&L is sent.
6. Overnight, research and learning run. The next morning shows what was learned and what was rejected.

## UI/UX feel

A professional light theme, dense but readable, with equities central and index F&O secondary. There is one daily desk with tabs for intraday, 1–5 day swing and 5–20 day positional trades. Decision states are colour-coded, every number shows its evidence quality, exploration trades are visibly distinct from validated ones, and simulated results are separated from observed ones.

## Implementation phases

**Phase 1 (built now): the complete daily workflow**
- Verify the latest development branches and integrate the correct versions.
- Fix the known failing tests: the research CLI contract error, the SQLite index repair test and the atomic writer test.
- Complete calibrated probabilities and net-expectancy ranking, with the benchmark comparison.
- Deliver the five decision states with rejection reasons and the labelled exploration top five.
- Harden the paper-trading lifecycle for equities and add index F&O paper trading.
- Connect the learning loop to settled outcomes, with per-lane performance tracking and the learning ON versus OFF comparison.
- Verify V4/V5/V6 prediction generation, settlement, learning and decision influence, and integrate the existing autonomous research into the daily cycle.
- Add the deterministic exploration ranking and the top five versus eligible universe scorecard.
- Run all achievable backend, frontend, integration, regression and end-to-end tests, and deliver dashboard screenshots and the actual test results.
- Complete Telegram alerts with duplicate prevention.
- Fix ledger and disk performance and duplicated scheduling.
- Complete the light dashboard.
- Deliver one-command startup, the Mac installation and verification script, and the backup and rollback commands.

**Phase 2: intelligence depth (continued in the same build as far as resources allow, after Phase 1 is complete)**
- Incremental-usefulness reports for every context factor.
- Champion/Challenger evidence and V4/V5/V6 forward evidence over more sessions.
- Overnight autonomous research cycles on newly preregistered hypotheses.
- Stock F&O paper trading.

**Phase 3: qualification and operations**
- Accumulated forward paper evidence and the economic-readiness scorecard.
- Remote CI checks and verification on the physical Mac.
- Promotion of any strategy that genuinely passes into the VALIDATED lane.

## Assumptions

- **Live trading.** It stays hard-locked. Zerodha is used read-only for prices and the paper book.
- **Profitability.** No positive edge has been validated so far: the trend, sector-rotation and both cross-sectional ranking studies failed, and turn-of-month is shadow-only. Phase 1 delivers working software and honest numbers, not a promise of profit. Engineering completion proceeds independently of that.
- **Telegram in the cloud.** The Telegram credentials exist only on the production Mac. In the cloud the alerts are tested without sending real messages; real delivery is confirmed only by the verification script on the Mac.
- **GitHub.** Work cannot be pushed directly from here. The integration branch is saved through the platform's Save to GitHub feature, and the exact commit SHA and remote CI results are reported only after that save.
- **Mac verification.** Cloud tests are not presented as production verification. The Mac is verified by running the supplied script on it.
- **Index F&O scope.** Nifty and Bank Nifty only. F&O probabilities follow the same rule as equities: no number without settled evidence, so early F&O trades are exploration-lane only.
- **F&O quotes need a Zerodha session.** Executable bid and ask prices and live premiums are available only with a logged-in Zerodha session during market hours. Without one, F&O accounting is tested on recorded or clearly labelled sample quotes, and no F&O paper trade is opened.
- **Completion claim.** Success is declared only after Phase 1 passes its tests end to end. Anything that could not be verified is reported as unverified.
- **Exploration budget.** The 8 exploration trades a day are shared between equities and index F&O, not 8 each.
- **Data sources.** Upstox Analytics remains the research data source and the existing source permissions stay in force. Spent holdouts and frozen protocols are not reused or altered.
- **Risk and capital.** The ₹1 crore virtual account and the current risk limits are unchanged.
- **Deferred work.** Fundamentals from new sources, new paid data sources and new external libraries beyond selective reuse of established methods are deferred.
- **Zerodha session.** No valid session has been persisted yet. The first observed paper entries can be reported only after a successful login during market hours.
