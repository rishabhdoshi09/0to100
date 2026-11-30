# Decision package, 30 Nov 2026

This is everything that needs your words, in one place. Nothing here has been
done.

**Current state:**
- **Live trading is HARD-LOCKED.**
- **Desk:** shut down at 10:17 on your instruction. Paper state is
  checkpointed; Expansion is ejected.
- **Research collector:** paused at 10:16, because NSE permission is
  unresolved.

Evidence for every permission claim:
`docs/research/f1_data_routes_2026-11-30.md`, with pages hashed in
`/Users/apple/QuantTermResearch/source-terms-20261130b/`.

## Summary

| # | Decision | Cost | What it unlocks | Risk if declined |
| --- | --- | --- | --- | --- |
| **D1** | Open an **Upstox** account and generate the **Analytics Token** (free, read-only, valid for 1 year; steps in `docs/research/upstox_integration_2026-11-30.md`; token goes in `.env` through a hidden prompt) | **₹0** | Price history since 2000, daily data, index candles and intraday, **with explicit permission** to store them, keep them, backtest and paper-trade (private use) | No permitted research price source; prospective collection stays paused |
| **D2** | Confirm continued **private use of the NSE data already held** (bhavcopy, CA, identity, index, results listings, PIT, 878 XBRL) | ₹0 | Offline research on 2010–2025 history continues; the survivorship-complete panels stay usable | Those datasets are quarantined from new analysis |
| **D3** | How the **desk restarts** (see below) | ₹0 | — | — |
| **D4** | *(optional)* Ask Zerodha by email for express permission to store Kite candles for personal research | ₹0 | Kite as a second permitted store | None; Upstox covers it |
| **D5** | *(optional)* Ask **TrueData** for a quote and spec of its Corporate Data API: first release or restated? dissemination timestamps? history? price? | ₹0 to ask | The only affordable candidate for first-release fundamentals (H-SUE-01) | H-SUE-01 historical stays blocked |
| **D6** | **Store repair** (Stages 2 → 4; optionally 3b) | ₹0 | The walk-forward runs on repaired history | If the desk runs on Sat 5 Dec, its walk-forward spends an annual look on unrepaired history |
| **D7** | **Collector resumption** on permitted sources (A2-b: Upstox prices + NSE RSS clocks) | ₹0 | Genuine prospective collection restarts | Every session stays SOURCE_PERMISSION_PAUSE |

## Update (30 Nov, 21:15 IST)

**D1 is done.** The token is live, and the Upstox-only pilot ran (57 GETs;
`docs/research/upstox_pilot_2026-11-30.md`). What it changes:

**D2 matters more than before:**
- Upstox does not serve delisted ISINs.
- Its corporate actions cover only about 12 months.
- So the held NSE panels stay the only survivorship-complete history.
- Without D2, the questions only a raw reference can answer stay open:
  - is Upstox's close the official close?
  - is the history split/bonus adjusted, dividend adjusted, or both?
- The cross-source check is ready and needs `--d2-confirmed`.

**D7 is prepared** as A2-b, the Upstox collector
(`docs/runbooks/2026-11-30-collector-a2b-upstox-package.md`). It needs two
separate sets of your words:
- **"approve A2-b collector"** (deploy);
- **"approve Upstox seed"**, a one-time bulk of about 3,016 requests, about
  15 MB on the internal SSD.

## D2: what you would be confirming

NSE's copyright clause permits downloading "for personal, non-commercial or
educational purpose". Its Terms of Use separately prohibit **automated**
collection, and these datasets were collected by script.

**Confirming means:**
- the copies already held are used only privately;
- there is no new automated acquisition;
- nothing is uploaded or shared.

**Whether research for your own trading counts as "non-commercial" in NSE's
sense is your judgment.** NSE's *research-data programme* is academic-only, but
that is a different clause.

## D3: the desk restart

| Option | What happens | Trade-off |
| --- | --- | --- |
| **(a) Restart `8854780a` as is** (runbook `2026-11-30-desk-suspend-eject-restart.md`) | Full functionality. **The desk resumes its own NSE requests**: bhavcopy, CA, announcements, index snapshot | Continues automated access whose permission is unresolved, under your risk acceptance |
| **(b) Restart with NSE web paused** | Needs a **desk-side** source gate, which is **not yet built**. Only the collector's fetch point is gated today (`data/source_permissions.py`). It also needs a separate deploy approval. Kite quotes keep working. EOD history, CA and announcements stop until the Upstox adapter replaces them, and **RPEL's settlement waits for bars** (fails closed, never guessed) | Compliant, but degraded until D1 and the adapter are verified |
| **(c) Stay down** | Nothing runs. Because daily-bar catch-up replays every missed session in order (up to 45 days), RPEL's stop and target are honoured on the eventual restart | No paper activity meanwhile |

**My recommendation:**
- **(c) until D1 is done.** The adapter is then verified on real calls and (b)
  deployed.
- If you want the desk running sooner, (a) is the only full-function option,
  and it is your risk to accept.

## D6: prerequisites before I ask for "apply store repair"

1. **A fresh SSD backup tier and paper checkpoint**, taken at repair time. The
   09:51 backups pre-date 15 minutes of desk operation.
2. **The full-image backup** was refreshed today (`FINAL_PASS_OK`). It is
   refreshed again only if the desk runs further before the repair.
3. **A Stage 2 re-plan** on the current store, read-only.
4. **The rollback chain rehearsed** on a copy.
5. **Then your words:** "apply store repair", and separately "repair freeze
   index" if you want 3b.

If the desk stays down past Saturday, no walk-forward runs and no look is spent.

## Already decided, recorded for completeness

- **Portfolio limits are unchanged:** ₹1 lakh, 5 positions, 10% per name,
  existing risk limits. **The 50% ETF core is not authorized.** The structure
  comparison is ready to run when Expansion returns (D2).
- **Spent looks stay spent:** H-EAR-01, H-INS-01 and H-INS-02 (all
  INCONCLUSIVE).
- **Unspent and unauthorized:** A4 (H-SUE-01) and A5 (H-ML-01). The selection
  grading (`docs/research/experiment_selection_2026-11-30.md`) finds **no
  proposal worth a look today**.
- **Preserved:** PIVOT-02, H-EAR-02, the prospective H-INS-02 registration and
  release `537e2290`.
