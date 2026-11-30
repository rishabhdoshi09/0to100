# Owner approval package — 29 Nov 2026

> **Latest, 30 Nov:** every open decision is consolidated in [decision_package_2026-11-30.md](decision_package_2026-11-30.md) (D1–D7).

## ⚠ Decision F1 (30 Nov): NSE terms prohibit automated data collection

NSE's Terms of Use prohibit "systematic or automated data collection activities
(including scraping, data mining, data extraction and data harvesting)". The
full evidence is in [source permissions](../research/source_permissions_2026-11-30.md).
- **A1 bulk XBRL acquisition was not started.**
- **The approved collector was left running.** Stopping it would lose today's
  first freeze.
- **No automated collection was expanded.**

Please choose a route for fundamentals:
- (a) an NSE research-data request (SEBI 20 Dec 2024 framework, ≤ 2 GB free);
- (b) a licensed feed, which is a purchase;
- (c) manual downloads only.

Also decide whether existing automated access (collector, product refreshes)
continues under your risk acceptance, pauses, or moves to an authorized channel.

**Caveat on (a), found on re-reading the clause.** The free research data
excludes "commercial, speculative or investigative purposes". Research for your
own trading may be "speculative", so (b) may be the only clean route. A
ready-to-adapt request, **not sent**, is in
[f1_research_data_request_draft.md](f1_research_data_request_draft.md).

**A3 used (30 Nov 08:14 IST).** H-INS-02's historical look was run once under
your conditions: **INCONCLUSIVE for both families, NO VALIDATED EDGE**
([result](../research/h_ins_02_result.md)). Nothing is requested from it.


## Cycle 3 status (read this first)

**Decided earlier:**
- H-EAR-01 look: authorized, spent, INCONCLUSIVE.
- Collector: activated, then upgraded to `2804934b` with exact-SHA CI and
  Product Acceptance both green.
- 2010–2019 backfill: approved and done; 4 missing sessions completed from the
  same archive.
- H-INS-01 look: authorized, spent, INCONCLUSIVE.
- Backup destination: you chose "decide later".

**Nothing new is requested tonight.** Two items will come to you, each once:

**A · Collector redeploy (coming, not yet).** It covers three things:
- the daily SEBI-PIT log;
- a restructure that runs the optional exchange logs **after** every freeze,
  under a wall-clock budget, which also closes a latent freeze risk in today's
  Integrated Filing log;
- the stricter `verify`.

It is reviewed independently, with 9 findings, all reproduced and fixed with
tests. My recommendation: keep `2804934b` running through the first unattended
freeze (Mon), h=1 maturation (Tue) and the 5-session soak (Fri). Then request
the redeploy with exact-SHA CI plus a disposable-root rehearsal, so the first
prospective evidence comes from one unchanged, verified build. Note that NSE's
insider endpoint has been silent since 2 May 2026. Until a successor is
verified, the PIT half only records that outage.

**B · H-INS-02 historical look (later).** This is a persistence test of
insider purchases on the untouched 2015–2019 sample. It needs the 2014–2019
panel admitted under its own gate, a reviewed runner and a frozen hash first.

**Still yours whenever convenient:** item 3 (Kite login and quote check), item 4
(backup destination), item 5 (power).

---


Everything below needs your words. I did none of it. Each item is independent:
approve any subset. Reply with the item number and **"approve"** (or edits).
Nothing here touches live money; the live interlock stays HARD-LOCKED.

Not done, by design: no deletions, no production mount, restart, deploy or
ledger change, no uploads, no purchases, no launch-agent load, no relay
change, no predictive look.

---

## 1 · Spend one new predictive look on H-EAR-01 (earnings-announcement drift)

- **Action:** run `research/events/ear_study.py` once, on panel `da58279f…`,
  at the frozen protocol hash in `docs/research/h_ear_01_protocol.md`.
- **Why:** it is the best-powered genuinely new question available (10,449
  events, 1,293 issuers). It uses information (dated results releases) that no
  earlier study touched.
- **Changes:** one immutable `result.json`, plus backlog and scorecard updates.
  The look is counted in the budget ledger.
- **Protected:** PIVOT-02 and every frozen experiment; the reserve boundary
  (the runner refuses post-2025-10-31 data); production.
- **Risk:** power is moderate. INCONCLUSIVE is a likely outcome even if the
  effect is real. A positive result is discovery only and needs prospective
  confirmation (item 2).
- **Rollback:** none needed. The result is evidence either way and grants no authority.
- **Cost:** about 10 minutes of compute.
- **Acceptance:** the result file carries the protocol hash; the verdict follows the pre-stated criteria.

## 2 · Activate the research-only EOD prospective collector

- **Action:** the runbook's "Activation" block. It runs a frozen worktree at
  the approved SHA; root `/Users/apple/QuantTermResearch/prospective` (new
  folder, internal SSD); load `com.quantterm.research.prospective`.
- **Why:** an untouched prospective record is the only evidence no backtest can
  replace, and every unrecorded session is lost. It does not need Kite, and it
  tolerates this Mac's sleep and power problems.
- **Changes:** one new launch agent (a short tick every 15 min, `nice` 10, low-priority
  I/O), ~500 MB/year on the SSD, polite official-NSE requests in the evening.
- **Protected:** production desk, ledgers, agents, VS Code, ERP. No broker
  credential (the agent blanks them).
- **Risk:** disk use (intake stops at 3 GiB free); NSE rate limits (paced,
  ≤40 fetches per tick).
- **Rollback:** `launchctl bootout gui/$(id -u)/com.quantterm.research.prospective`;
  the folder can be kept or archived.
- **Cost:** none.
- **Acceptance:** first evening freeze, first h=1 maturation the next evening,
  and `verify ok`; then a 5-session soak with zero chain problems.

**Storage floor:** please also accept the **measured** floor for this
collector (stop intake at 3 GiB free; ~500 MB/year). It replaces the 12 GiB
floor, which was sized for the Kite-depth design.

## 3 · Kite: one normal login, then one quote-only check

- **Diagnosis:** the "unexplained" 403 was an **expired token**. The check ran
  about 42 h after the token was written; local logs show 138,872
  TokenException and zero PermissionException.
- **Action:** on a trading day run your normal `venv/bin/python main.py login`.
  Then I (or you) run `python -m research.autonomy.kite_preflight`. It sends one
  GET to the fixed quote endpoint, prints only a sanitized verdict, and never
  stores credentials or response text.
- **Acceptance:** verdict `QUOTES_OK` with exchange timestamps ≤30 s old during market hours.
- **Retention question:** this matters only for the later opening-depth module. A
  ready-to-send note to Kite support is below; the EOD collector does not need it.

> Subject: Kite Connect — personal research retention of quote snapshots
>
> Hello, I use Kite Connect (API key on my account) for personal, non-commercial
> research. I would like to store a small daily snapshot of full quotes (best 5
> bid/ask and the exchange timestamp) for about 600 NSE equities at the market
> open, retain it for my own research for up to 24 months, and keep one
> encrypted personal backup. Nothing would be redistributed or displayed to
> anyone else. Is this permitted under the Kite Connect terms, and is market
> quote access included in my current plan? Thank you.

## 4 · Independent backup destination (choose one)

| Option | What it takes | Cost |
| --- | --- | --- |
| a. Any spare USB drive ≥64 GB, formatted APFS | Plug it in; I verify identity, copy, restore-test | none if you have one |
| b. Encrypted cloud bucket for **public NSE data + research receipts only** (no Kite data, no account or paper-book data) | Your account; client-side encryption; separate upload/restore keys; region of your choice | ~US$0.01–0.05/month at this size |

Expansion is **not** independent: it holds the production images. I need your
choice; I will not upload or buy anything.

## 5 · Power stability (your hands)

Today: 28 AC↔battery transitions; charge fell 73%→24% in 90 minutes; Low Power
Sleep at 16:40. The adapter reports 45 W (correct for this Air), and the battery is
at 45% of design with 1,314 cycles.
- Reseat and clean the MagSafe 2 connector. If you have another 45 W
  MagSafe 2 adapter, try it for a day. Flapping that persists across adapters
  points to the port or the battery.
- Consider an Apple-authorised battery replacement (please get a quote).
- Lid-closed operation still needs `sudo pmset -a disablesleep 1`; that is your call.

## 6 · Pre-2019 official history (R5)

- **Action:** bounded backfill of official NSE legacy bhavcopies and CA rows
  back to about 2010: about 3,000 small files (~200 MB), paced, stored on
  Expansion as an immutable research archive.
- **Why:** monthly factor tests (including PIVOT-02's own gate) need 10–20
  years. This could clear PIVOT-02's gate **without changing its specification**.
- **Please confirm** this is within your data policy (same official source the
  product already uses daily).

## 7 · Not requested now

Production recovery (RPEL reconciliation, freeze-index repair, Stage 2–6), the
paper soak and relay retargeting stay as documented. They need a verified
current production copy and your stage-by-stage words, per the 22 Nov runbook.
The isolated DB copies are now also preserved on Expansion.
