# Master takeover work package: economic validation and multi-agent integration (8 Dec 2026)

> **Errata, 14 Dec 2026 (owner):** D2 is no longer pending. It permits private research on the held NSE archives and does not permit automated NSE collection, including in CI (C3). Momentum is promising, not a confirmed edge (C1). See `corrections_2026-12-14.md`. The text below is unchanged.

**Statuses:**
- **VERIFIED:** reproduced or read here, with evidence.
- **FAILED:** tested, and does not meet the bar.
- **BLOCKED:** needs an owner action, data or permission.
- **UNVERIFIED:** not tested yet.
- **QUEUED:** scheduled on the host's sequential night queue.

Live trading is HARD-LOCKED. Nothing was deployed, restarted, repaired, bought or sent.

## 0. Bottom line

**No strategy in this repository has demonstrated positive net out-of-sample expectancy.** That covers the
desk's 17 chart setups, E3's 5 registered studies, and the 12-1 momentum and low-volatility tests. FAILED
results are preserved.

The binding constraints are not engineering:
- **D2:** whether the held NSE archives may be used for private research. These archives are the only
  survivorship-complete history on the host.
- **No licensed survivorship-aware dataset:** the vendor quotes requested on 7 Dec are pending.
- **Power:** a host that sleeps on battery lost three night jobs on 7 Dec.

The highest-value research that needs no new permission is the **autopsy of the existing setups**. It is
built, tested and queued for tonight.

## 1. Branch reconciliation: VERIFIED

**Divergence.** Since `741c40c8`: Claude `claude/restore-ops-20261207` had 14 commits (head `90e38272`), and
E3 had 14 commits on `claude/takeover-20261129` (head `fd4588bf`, author `emergent-agent-e1`).

**Recovery tags (pushed):** `recovery/claude-restore-ops-90e38272`, `recovery/e3-takeover-fd4588bf`.

**Integration.** Isolated branch `claude/integration-20261208`:
- `074bfcb4`: a `--no-ff` merge with one conflict (the results register; both sides kept).
- Later commits are listed in §14.
- Neither source branch was modified, reset or force-pushed.

**ChatGPT PRs #334 and #335:** still OPEN against `takeover`. Their fixes are already inside E3's merge
(amendment A-E3-1), so they should be closed as superseded, not merged again.

## 2. Independent audit of E3

### Code

| Item | Finding | Status |
| --- | --- | --- |
| Secrets | No secret values in the diff. `.emergent/stripped_env_names` lists variable names only | VERIFIED |
| F4/F5 `factor_eval` (PR #334 paired-rank Spearman; PR #335 label-cache source fingerprint) | Correct: the old rank IC correlated percentiles over all rows with outcome ranks over measured rows | VERIFIED (code read); adopted for XS8 by amendment A2 |
| F6 paper capital: new equity books at `account_paper_capital()` (₹1 crore) | Correct. The host book is already ₹1 crore | VERIFIED (code) |
| F1 egress guard (`data/egress_guard.py`, installed in `main.py` autonomy, `market_ops`, the API launcher) | Correct enforcement. **Operational impact:** `nse_web` is UNRESOLVED, so deploying it stops the desk's daily automated NSE bhavcopy download (fail-closed; the desk keeps old data). It needs an owner decision on the EOD source (D2, Upstox, or NSE's licensed EOD at ₹1 lakh/yr) **before** any deploy | VERIFIED (code); deploy BLOCKED on owner |
| F2 BE/BZ continuity in `bhavcopy_store` | Consistent with my measurement (957 symbols lost 99,744 BE/BZ sessions in 2 years) | UNVERIFIED on host data |
| Zerodha web login (`product/kite_login_state.py`, `/api/kite/login`, `/api/kite/callback`) | **Design is sound:** 24-byte random state stored as SHA-256 only; 10-minute TTL; at most 50 live; single use under a file lock; file mode 0600; cookie is httponly, Secure, SameSite=Lax and path-scoped; constant-time compare against the cookie. **Host risks:** a Secure cookie on `http://127.0.0.1` can be dropped by Safari; the Kite app's redirect URL must match | design VERIFIED (read); host UNVERIFIED |
| Exploration quota | E3's "8/day" appears only in its own notes (`memory/PRD.md`). The host `.env` keeps the owner-approved **5/day at 1.0%** | VERIFIED |
| Repository hygiene | `test_reports/*.xml`, `.emergent/*`, `memory/PRD.md` and a `backend/` scaffold were committed. Harmless, but they belong to E3's platform; the owner or E3 should prune them | noted |

### Research methodology

E3 discloses most of the following itself.
- **H-XS-E3-01/02 universe:** built from the **7 Dec 2026 instrument master**. That is eligibility chosen with
  knowledge of the future (survivor selection): only 12 of 1,717 suspended or delisted securities were served.
  Absolute and relative results are biased in an unknown direction. Survivor-only universes usually overstate
  momentum and understate distress losses.
- **H-TOM-01:**
  - The owner noted incomplete windows and a development/holdout boundary defect.
  - The PASS rests on a permissive p < 0.10 holdout bar, and the result falls to +0.10% without the 5 best windows.
  - **Keep it shadow-only.**
- **Reproduction:** not done here, because E3's data sits on its cloud disk (`/root/qt_upstox`), not on the host.
  Reproduction is UNVERIFIED.
- **Outcomes now consumed for confirmatory use:**
  - 2018-01 → 2025-09 stock-level, for the momentum family and its relatives;
  - index-level sector momentum up to 2016-12;
  - Nifty trend and turn-of-the-month through 2025-10.

## 3. The 3,705-trade economic autopsy: PARTIAL (components VERIFIED earlier); new decomposition QUEUED tonight

### Already measured and committed (production walk-forward, costs included)

**Walk-forward, 7 Dec** (`walkforward_2026-12-07.md`):
- −0.111R per trade, CI [−0.170, −0.051]. None of the 17 signals or 25 combinations has a positive lower bound.
- The 4 exit variants are within 0.02R of each other; the best is −0.088R, with a CI that includes 0.
- Price touches +2% within the horizon on 79% of trades, yet expectancy at every target is −0.06R.

**Loss attribution, 21 Nov** (`loss_attribution_2026-11-21.md`):
- **No selection alpha:** −0.17% per 10 sessions against equal weight [−0.49, +0.15], over every detection.
- Gross ≈ 0R; costs are 0.11R per trade on stops of about 3%.
- The +3.1% per 10 sessions apparent "edge" of filled trades is buy-stop look-ahead: a trade fills only after
  the price has already risen.

**Rejections, 7 Dec** (`rejection_outcomes_2026-12-07.md`): rejected decisions would have lost −0.21R
[−0.31, −0.15]. The gates are rejecting correctly.

### What tonight adds (`research/trade_autopsy.py`, export `code-integration-cdeac226`, offline SSD copy, discovery only)

**Exact per-trade identity**, tested:
`net R = market + selection + entry timing + exit effect − costs`

It answers:
- How much is market beta?
- How much does the buy-stop fill give away against the decision close?
- How much do stops, targets and the trail destroy against a plain 10-session hold?
- How much do costs take?

**Selection on every detection**, at 1/5/10/20/60 sessions, against:
- equal weight;
- the same sector;
- the same liquidity quintile (the expected value of a matched random pick);
- the 12-1 momentum top quintile;
- a beta-adjusted benchmark.

It also records MFE/MAE, time to peak, and the share that reached +1R but finished at or below 0.

**Holdout discipline:** every window ends before 1 Nov 2025.

**D2 note:** the analysis uses the desk's own production store, as directed by the owner ("use the local trade
ledgers and runtime"). This is private, offline and on an SSD copy. D2 is disclosed, not resolved.

**Working hypothesis, to be confirmed or refuted tonight:**
- The setups carry no selection information.
- The buy-stop entry and roughly 0.1R of costs turn zero gross into a reliable loss.
- The exit geometry is not the cause.

If the decomposition shows positive selection at 20–60 sessions with a negative 10-session R, the information
exists and implementation destroys it. That would point to a horizon or execution redesign, not new patterns.

## 4. XS8: BLOCKED (D2); protocol complete and amended

**Registrations:**
- `d695f3fd` (frozen spec `9d298ca0…`).
- A1 `32e228b4`: daily decision dates.
- A2 `cdeac226`, registered before any computation:
  - the corrected rank IC engine;
  - stage A outcomes end before 2018, so nothing overlaps E3's consumed 2018–2025 stock outcomes;
  - stage B is report-only for F1, F2, F4, F5, F6 and F8, and stays confirmatory only for F3 and F7;
  - **the untouched Nov 2025 – Nov 2026 holdout is the confirmatory sample.**

**Run history.** Stage A started on 7 Dec at 22:59 and failed after 20 s: `FileNotFoundError`, because the
Expansion drive was off the bus after a battery sleep. **No score was ever computed.**

**Now.** The runner refuses to read any panel until `D2_CONFIRMED_BY_OWNER.txt` exists. Owner ownership of the
files is not treated as permission.

**Look budget.** XS8 spends none until stage B reserves one look. The year's ledger shows 1 of 52 used, by the
7 Dec walk-forward (`look-0140638a…`, family 42).

## 5. Authentic data availability

| Source | Status | Survivorship | Use |
| --- | --- | --- | --- |
| Held NSE archives (bhavcopy 2010–2026, CA, identity; research panels 2014–2025 with EQ/BE/BZ) | **D2 pending** | complete (delisted included) | production desk (existing); research BLOCKED until D2 |
| Upstox API (owner token) | PERMITTED for private research and storage | **biased**: delisted ISINs not served (12 of 1,717 per E3) | prospective collector (Q5 FAIL from outages); E3's 2016–2025 panel (cloud) |
| BharatStock | V1 FAIL, V1b UNSUITABLE | partial (vendor admits survivorship bias) | none |
| DalalOS | V2 UNSUITABLE | 4 of 20 delisted | none |
| CMIE Prowess, NSE (EOD ₹1 lakh/yr; corporate data ₹5 lakh/yr), BSE | quotes requested 7 Dec, incl. one-time history and all segments | claimed complete (CMIE, exchanges) | pending |
| LSEG Worldscope PIT, S&P Compustat Snapshot | web-form drafts ready; **owner must submit** | documented inactive coverage | pending |

**Survivorship-aware historical research can be unlocked by:**
1. D2 (zero cost, the owner's judgment);
2. NSE's licensed EOD history, a one-time purchase quoted on request (this would also legitimise the desk's
   daily data);
3. CMIE Prowess.

## 6. New hypotheses: none evaluated today

Every candidate below needs D2 or new data first. Ranked by economic plausibility and admissible data. Each
will be registered with a power analysis before any look.

1. **Cost-aware, crash-protected residual momentum** (Blitz, Huij and Martens; Daniel and Moskowitz;
   Novy-Marx and Velikov).
   - E3 found a residual momentum IC of about 0.024 (nominal p 0.031), with returns no better than equal
     weight after costs. The mechanism is plausible; the economics are unproven.
   - Only fresh samples are admissible: the Nov 2025 – Nov 2026 holdout (needs D2) and forward shadow from Dec 2026.
   - Power for one year of monthly holdout is low, so it must be stated honestly as a weak confirmatory test.
2. **Post-earnings drift and announcement-timing effects.** Needs first-release fundamentals with timestamps:
   BLOCKED on a vendor that passes V1b/V2-style tests.
3. **Institutional ownership and flows** (monthly AMC portfolio disclosures, promoter pledges). Permission and
   history are to be checked; research roadmap track 4.
4. **Delivery-percentage and price-band microstructure.** This is NSE-specific, so it needs D2 or the licensed
   EOD data.
5. **Portfolio structure (D9):** capital efficiency and cash drag, the largest measured lever (4–9 pp/yr). This
   is an allocation question, not alpha; see §11.

## 7–8. Paper books: VERIFIED (7 Dec close; refreshed after today's session)

Both books share the ₹1 crore account but are reconciled separately.

**Equity** (`intel_book.json`):
- Open: RPEL, 2 shares, entry ₹1,935.58 on 11 Nov, stop ₹1,744.50, target ₹2,316.10, 17 of 20 sessions held.
- No equity entries since 11 Nov.
- Marked equity ₹1,00,00,384.

**F&O** (`fo_paper.sqlite3`):
- 3 closed on 7 Dec, **−₹53,750**:
  - ACUTAAS +₹1,229 (trailing stop);
  - ENRIN −₹31,236 (stop);
  - UNOMINDA −₹23,743 (maximum hold, outage-affected, excluded from evidence).
- 4 open, ₹1,40,972 at risk (1.4%): BHARTIARTL PE (3 Dec); HCLTECH, DRREDDY and TATAELXSI CE (7 Dec).

The legacy equity engine (`trades.db`) and the modern engine cross-check symbols and risk (CLAUDE.md). No
duplicate exposure was found in the books read.

All F&O outage counterfactual exits are labelled SIMULATED, never observed fills.

## 9. Admission funnel: PARTIAL; full count after today's session (scheduled 15:50 IST)

**7 Dec evening scan.** 554 setups. The 528 earlier in the day came from the 15:18 scan on the previous
session's bars.

| Stage | Count |
| --- | --- |
| Setups found | 554 (all WATCH) |
| Chase-risk | 217 |
| Watch for breakout | 52 |
| Watch | 259 |
| BUYs demoted by the evidence gate | 11 |
| Entry-ready | **0** |
| Equity paper intents | 0 |
| Exploration picks | 0 |

**Exploration is not coupled to validated BUY admission** (`product/paper_autopilot._exploration_pick`):
- It explores LOW_QUALITY_SETUP and HISTORICAL_EVIDENCE_PENDING rejections, plus evidence-gated BUYs.
- It requires a technically ready entry state, and keeps every risk and entry-state gate.
- The decision-simulation gate auto-approves each current scan once its discovery projection exists (today's
  was built at 08:20).

Zero exploration trades therefore means zero ready-state candidates, not a coupling defect.

**Rejection mix** (17 sessions, 1,671 independent decisions): LOW_QUALITY 290, SIMULATION_APPROVAL 154,
EMPIRICAL_GATE 129, STALE_SCAN 63, HISTORICAL_PENDING 25, DD_GATE 16 filled counterfactuals; all groups
negative.

## 10. Learning ON vs OFF: NOT COMPLETED; QUEUED first tonight

- 7 Dec 20:27: killed by the swap guard, while my ad-hoc read ran at the same moment.
- 7 Dec 21:14: killed by the power guard (charger removed).
- No result was read and no partial output exists. The ledger is written only at the end.
- The protocol is unchanged (`learning-eval-20261203/PROTOCOL.md`).
- E3's failed Ridge and LightGBM models are a different question and are not this comparison.

## 11. Portfolio structure (D9): UNVERIFIED today

The existing D9 re-run (Upstox-only) measures 4–9 pp/yr structural underperformance against a passive core,
about 61% of it idle cash. Re-running the comparison set (passive, frozen momentum top-30, risk-adjusted
momentum, core plus overlay, rank buffer) needs survivorship-aware history (D2) for anything beyond the
Upstox-biased universe. It is scheduled after the autopsy.

## 12. Host performance: no improvement deployed yet

**Measured on 7 Dec:**
- Settlement took 73 min, during which **1,300 learning-outbox events and 492 observations** were written.
- `learning_observations` commits with FULL plus F_FULLFSYNC and opens and closes a connection per call, with no
  keeper.
- Native stacks show time in SQLite close → WAL checkpoint → `fcntl(F_FULLFSYNC)`.

**Fix sequence:**
1. The passive sampler (17:55–19:45 today) attributes files.
2. At 19:50 the fix is implemented on the dev branch: keepers only on FULL-sync stores, with before/after numbers
   on a disposable fixture and the host.
3. It deploys only on the owner's word.

The offline paper-cycle profile completed overnight (peak 585 MB), with results in `perf-20261207/profile_out`.

## 13. Blockers and exact owner actions

1. **Power.** Keep the charger connected and the lid open. On 7 Dec the charger was removed at about 21:24 and
   the lid closed at 23:53; the drives dropped, and three jobs were lost.
2. **D2.** Reply "confirm D2" (private research use of the held NSE archives, no new automated NSE collection)
   or "deny D2". This unlocks XS8, survivorship-aware autopsy extensions and D9 re-runs.
3. **Review relay branch.** The relay follows `claude/takeover-20261129` (E3's head). Choose
   `claude/integration-20261208` so reviews cover the reconciled code.
4. **EOD data source**, required before any deploy of the integration branch: the egress guard stops NSE
   automated downloads.
5. LSEG and S&P enquiries: paste the Gmail drafts into their forms.
6. Pending gates, unchanged: "deploy 9a17262b"; store repair ("start maintenance", "apply store repair");
   F&O outage-exit fix.

## 14. Commits and CI

| Commit | What | CI (5 workflows) |
| --- | --- | --- |
| `074bfcb4` | Merge of E3 into Claude (isolated branch) | 3 success, 2 cancelled (superseded by `cdeac226`) |
| `cdeac226` | XS8 A2 + D2 gate; `trade_autopsy` + tests | Terminal UI, Host Migration Gate and Dependency Advisory success; CI and Product Acceptance running at 08:22 |

**Local tests** (guarded, per file): `test_xs_family` 4 passed; `test_trade_autopsy` 2 passed.

## 15. Readiness and economic-value scorecard

Critical failures are not averaged.

| Dimension | Score /10 | Evidence |
| --- | --- | --- |
| Demonstrated net out-of-sample edge | **0** | none, across 17 setups and 9 registered studies |
| Statistical discipline | 8 | registrations, Holm, overlap inference, untouched holdout |
| Data legitimacy and survivorship | 4 | D2 unresolved; Upstox biased; vendors pending |
| Paper execution evidence | 2 | F&O 3 closed (−₹53,750); equity 1 open since 11 Nov |
| Learning effectiveness | unknown | experiment not completed |
| Host reliability | 3 | power-driven outages on 3, 4 and 7 Dec; automatic recovery works |
| Engineering infrastructure | 8 | strong; not the binding constraint |
| Live-money safety | 10 | HARD-LOCKED; statically proven (E3 F9) |

## 09:20 delivery (8 Dec 2026)

**Application: VERIFIED running.** It is the production build `472d331c`; nothing was deployed.
- Frontend `http://127.0.0.1:5173` (HTTP 200).
- API `http://127.0.0.1:8765/api/dashboard` (200, 0.10 s).
- The desk recovered automatically at 08:12 after the overnight battery sleep. The host is on AC.
- **Scan:** current, 7 Dec EOD data, 0 sessions behind. 0 setups ready to trade.
- **F&O:** 0 directional candidates; the F&O desk is STALE without a broker session.
- **Data:** 1,775 bhavcopy sessions, integrity OK.
- **Telegram:** sending (scan alert sent this morning).
- **Paper:** automatic paper trading enabled; equity ₹1,00,00,384; live LOCKED.
- **BLOCKED by owner:** the Zerodha session is STALE (daily login), so there are no live quotes or intraday F&O marks.
- **Operational incidents:** 9 open, but 8 date from 9 Oct to 26 Nov (old Kite-login and replay notices) and one
  is yesterday's resolved scan mismatch. None is current.

**Research completed this morning** (08:35–09:12, before the session):
- **Trade autopsy: VERIFIED** (`trade_autopsy_2026-12-08.md`, commit `46f093ac`).
  - No selection information at any horizon from 1 to 60 sessions.
  - The buy-stop entry costs −0.39R per trade.
  - The only positive return source is market beta, +0.21R.
  - Net −0.064R.
- **Learning ON vs OFF: INCOMPLETE.** It ran from 08:35 and was stopped at 09:12 by the pre-session guard (owner:
  no heavy local work after 09:15); 800 symbols needs more than 37 minutes. No result was read and no look spent.
  Tonight's queue re-runs it if the host is on AC (`night_queue_20261208.sh`; it skips any step whose result exists).
- **XS8: BLOCKED.** The D2 marker may only be created on the owner's explicit confirmation; the safety system
  refused to let the agent create it. Protocol complete (A2).
- **Store-repair stage 2: not run.** It takes about 40 minutes and needs headroom; it is queued for tonight.

**Remote execution: VERIFIED.**
- Cloud session `session_01JGESySretYJg9F6FKgfSbz` in the Default cloud environment.
- It ran the baseline tests and pushed branch `claude/cloud-20261208` (`db386c99`).
- **Mission:** engineering only. CI; the FULL-sync keeper for `learning_observations` with durability tests;
  JSON-rewrite reduction only if provably equivalent; an issue #333 coordination comment; a hygiene loop.
- It has **no access to private market data by design**, so research on held data continues only on the host.

**CI on integration `46f093ac`:** CI (full suite), Terminal UI, Host Migration Gate and Dependency Advisory all
succeeded; Product Acceptance was running at 09:08.

**Checkpoints and continuation:**
- `night_queue_20261208.sh`: learning → autopsy (skipped, done) → XS8 (D2-gated) → stage 2. From 20:30, on AC only.
- Scheduled follow-ups: 15:50 (funnel and books), 19:50 (settlement attribution), 9 Dec 08:30 (overnight results).
  They fire into this host session and need the host awake.
- The cloud session continues independently on GitHub.

## Addendum A (8 Dec, about 09:15): E3 code audit, and the economic synthesis of the autopsy with D9

### E3 `research/xs_rank.py` (H-XS-E3-01/02): line-level audit

1. **Future-outcome-based eligibility (registered, but methodologically flawed).**
   - `ca_flags` uses `close.shift(-k)` (future closes) to decide whether a move of more than 45% "reversed".
   - `build_rows` then excludes a stock when a flag falls in its **coming holding window**
     (`flag_any = flag.rolling(...).max().shift(-(HOLD+1))`).
   - The pre-registration says exactly this ("any feature window or label that spans a flag is excluded"), so it is
     not a coding slip. But it removes genuine collapses of more than 45%, not only unadjusted splits, from both the
     top-30 portfolio and the equal-weight benchmark, using information unavailable at the decision.
   - The bias is in an unknown direction. Together with the survivor-only universe (12 of 1,717 delisted
     securities served), E3's IC of about 0.024 and its excess returns are **not reliable as magnitudes**. The FAIL
     verdicts stand.
2. **Deviation from its registration.** The equal-weight benchmark is charged a fixed `0.10 × cost` per month. The
   registration says the benchmark is charged "the same model on its own turnover". The effect is small; it is
   recorded for completeness.
3. **Correct:**
   - decisions at month end with entry at the next open;
   - labels from open to open over 21 sessions, with a last-close fallback that is flagged;
   - ML training purged by the holding period plus an embargo;
   - features using data up to the decision close only;
   - turnover charged on both buys and sells (conservative).
4. **E3's composite M2 includes 52-week-high proximity (f4).** That score's own frozen prospective test (52WH,
   awaiting the owner) has now had related 2018–2025 outcomes seen by another agent. This is disclosed for when
   that test is wired.

### Economic synthesis: autopsy (8 Dec) × D9 structure (1 Dec)

- **Autopsy.** The active setups carry **zero** stock-selection information at 1–60 sessions. Their only return
  source is market beta (+0.21R), which entry timing (−0.39R), exits and costs turn into −0.064R.
- **D9.** The approved structure (5 active slots, the rest cash, about 50% invested) trails the Nifty 500 proxy by
  **4.4 pp/yr (2015–19), 9.4 (2020–25) and 8.8 (long window)**. The active sleeve would need **10–29 pp/yr** of
  alpha just to break even.
- **Combined, with no new assumption.**
  - Today's design loses the market return on idle cash, and loses again on the deployed sleeve.
  - The only demonstrated, durable economic value available is **market exposure at low cost**: a passive core.
  - D9's S4, a Nifty 50 core with no active sleeve, is within −2.1 to +0.7 pp/yr of the proxy.
  - Active trading should be funded only once a strategy passes a confirmatory test on untouched data.
- This is a **capital-structure decision for the owner (D9)**, not alpha, and it changes no paper or live limit by
  itself. It is the single largest measured economic lever in the programme.

## Addendum B (8 Dec, about 09:20): does the learning engine change decisions? VERIFIED: no

`product.learning_impact.build_learning_impact()`, the product's own read-only projection, was run on the 7 Dec SSD
copy:

| Measure | Value |
| --- | --- |
| Current decisions influenced | **0** |
| Rank moves | 0 up, 0 down; maximum score change 0.0 |
| Challenger model | `OBSERVING`; `affects_selection` false; trained_n 0 in the copy (live log of 7 Dec: trained_n 5) |
| Policies in production effect | **0** |
| Forward paper decisions recorded | 93 |

**Learning today records evidence but changes nothing, by design.** Forward proof is required before a model can
act, and hard risk gates can never be relaxed by learning.

**Implication from the autopsy.** The learner's inputs are RSI, volume ratio, scanner score and reward/risk, all
drawn from setups that carry no selection information. Switching learning on would only learn noise.

**Plan.**
- Keep it OBSERVING.
- The pre-registered ON vs OFF test (queued tonight) decides between "information exists, the mechanism fails" and
  "no information".
- If no information: simplify, by retiring the challenger's influence path and keeping the evidence ledger.
- Do not add model complexity.

## Addendum C (8 Dec, about 09:25): continuation while the owner is away (to 12 Dec)

**Host, nightly.** `launchd com.quantterm.research-nightly` (`research_nightly.sh`) runs at 20:25 each night until
12 Dec.
- **Idempotent:** it runs only steps whose result does not exist yet.
- **Order:** learning ON vs OFF → autopsy v2 (post-breakout continuation) → XS8 stage A, then stage B for
  nominated scores only (refused without the owner's D2 marker) → store-repair stage 2, read-only.
- **Guards:** AC power, free swap, one heavy job at a time, every step stopped by 08:30.
- **Replaces** the one-off 7 and 8 Dec queues.

**Host, daily.** Scheduled reviews fire into this host session:
- 8 Dec 15:50: funnel, books, rejection independence;
- 8 Dec 19:50: settlement attribution;
- 9 Dec 08:30;
- 10–12 Dec 08:37 (`trig_014mQDKzKJZZR55Bcvy494rW`).

Each records results under the registered rules, checks the desk and books, reviews the cloud branch, commits,
waits for CI and comments on #333. **They need the host awake.**

**Cloud.** Session `session_01JGESySretYJg9F6FKgfSbz`, branch `claude/cloud-20261208`. By 09:05 it had 6 commits:
- **`3fe38063`: keeper for the FULL-sync learning-observations store.** Reviewed and approved on reading.
- **`966c988d`:** settlement JSON rewrites left unchanged, with the reason documented.
- **`fe530716`: Zerodha cookie Secure flag off for plain-HTTP loopback. CHANGE REQUESTED:** it trusts the Host
  header; it must use the peer address.
- **`42adaa43`:** stops tracking `test_reports/`.
- **`db386c99`:** egress guard in `report_api` (deployment caveat as in §2).
- **`427333f9`:** test race fix.

None is merged into integration until reviewed and CI-green.

**Pre-session work (08:35–09:12): learning test stopped by the session guard; autopsy completed.** Run log:
`/Users/apple/QuantTermResearch/run-20261208/morning.log`.

## Addendum D (8 Dec, about 09:30): measured performance work (dev branch; not deployed)

**Source.** The overnight offline profile (`perf-20261207/profile_out`, production code on an SSD copy): market
scan **695 s**, paper cycle **519 s**. Both are dominated by redundant per-card / per-decision re-reads of the same
ledgers, not by computation.

| Commit | Change | Benchmark (SSD copy, production data) |
| --- | --- | --- |
| `5f02ce21` | `live_edge` closed rows and `profile_edge` memoized per outcomes-DB data version (DB+WAL mtime/size/inode, ≤ 300 s) | 433 per-scan calls: 17.0 s → **1.8 s** |
| `c0384bce` | Evidence corpus decoded **once per batch**, each decision's cutoff takes its exact SQL prefix; the paper cycle runs inside a batch | 93 decisions: ~97 s → **1.7 s**. In the 7 Dec profile this path was 474 of 519 s |
| `5aca3db7` | Per-row net R cached on its inputs plus the current cost parameters; drift R streams memoized per data version | profile + regime + drift, 625 calls: 21.65 s → **1.77 s** |

**Correctness.**
- Exactness tests: rows, matrix, scales and setup counts are identical to per-cutoff reads, including NULL-ts
  rows. Memos refresh after any committed write, return copies, never cache failed reads, and can be disabled
  (`QT_LIVE_EDGE_CACHE=0`).
- 12 related test files (194 tests) plus the evidence and paper-cycle suites pass locally. CI runs the full suite.
- Durability is untouched: the changes are read-side only.

**End-to-end verification is queued.** The nightly runner's step 5 re-profiles scan and paper cycle with
`code-integration-5aca3db7` on a fresh SSD copy. Host USB timings will differ: each avoided read also avoids a
possible barriered checkpoint, so the host saving should be larger.

**Deploy.** Owner decision. A deploy would ship the whole integration branch, including E3's egress guard (§2).
