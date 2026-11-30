# Compliant source substitution for the collector and desk (30 Nov 2026)

## State

**Collector.** The research collector `com.quantterm.research.prospective` was
**unloaded at 10:16:47 IST on 30 Nov**, after its tick ended.
- **Why:** every request it makes goes to NSE web hosts, and NSE's Terms of Use
  prohibit automated collection.
- **Authority:** you authorized pausing such requests.
- **Record:** `/Users/apple/QuantTermResearch/jobs/collector_pause_20261130.json`
  (write-once).
- **Preserved, untouched:** the plist, the code (`code-2804934b`),
  `CONFIG.json` and the root.

**Desk.** The production desk was shut down at 10:17 on your instruction. When
it restarts, build `8854780a` **resumes its own NSE requests**: bhavcopy,
corporate actions, announcements and the index snapshot. That is a decision in
the package (D3).

**Gate.** `data/source_permissions.py` now gives every source a capability and
permission profile. The collector's `HttpSource` refuses any source that is not
PERMITTED or INVITED and records `SOURCE_PERMISSION_<status>:<source>`. This is
on the branch and **not deployed**: it ships with A2.

## Rules while sources are paused

1. **Nothing is backfilled.** A session whose freeze could not be made from a
   permitted source is recorded as **`SOURCE_PERMISSION_PAUSE`**. It is never a
   prospective observation and never a collector failure. On resumption the
   collector's own deadline logic writes these as MISSED; a freeze is never made
   after its deadline.
2. **Nothing already held is deleted.** Receipts, raw files, freezes and backups
   stay exactly as they are.
3. **A substitute source is a new feature definition, not the old one.** If the
   collector moves from NSE bhavcopy to Upstox candles:
   - the delivery features (`deliv_pct_5`, `deliv_pct_60`) become unavailable;
   - CA handling changes.

   The new freezes carry a new `config_sha256` and code identity. The
   evaluation, including the shadow ledger, never pools across that boundary.

## Substitution procedure (each step needs the listed approval)

**1. Owner: open an Upstox account and create an API app.** This is free, under
your KYC, and the key stays in `.env`, never in a commit.

**2. Verify the substitute on the first authenticated calls, by test.** No
research use comes before this. Check that:
- daily candles for 5 liquid names over 2019–2026 match the held NSE bhavcopy
  closes within one tick;
- around a known split (for example a 2024 split in the held CA table), the
  candles are either raw or adjusted, and **which** is recorded;
- index candles (NIFTY 50, NIFTY 500) match the held index files;
- delisted names: which are available, and the answer is recorded;
- rate limits hold at 50/s, 500/min and 2,000 per 30 min, and the client paces
  below them.

**3. Code.** An Upstox price adapter, behind the existing price-store interfaces
(`data/bhavcopy_store.py` reads, `research/panel` builds). It carries the
`upstox_api` provenance on every row, and stores only for private use.

**4. Collector redeploy (A2-b).** The upgrade package
(`docs/runbooks/2026-11-30-collector-a2-package.md`) is extended to:
- take prices from `upstox_api`;
- take event clocks from `nse_rss` (invited);
- leave the NSE web hosts paused.

It needs exact-SHA CI, a rehearsal and **your words**.

**5. Desk.** Options for D3:
- (a) restart `8854780a` as is, under your risk acceptance, which resumes its
  NSE requests;
- (b) deploy the gate first, accepting degraded EOD history until the Upstox
  adapter replaces bhavcopy.

Either is a separate approval.

## What stays possible meanwhile

- **Offline work on held data**, within the use classification of
  `docs/research/f1_data_routes_2026-11-30.md` (D2).
- **Kite quotes for the desk**: permitted, on demand, with no permanent
  database.
- **NSE RSS feeds**: invited, but not yet wired. When wired, the poll interval
  will respect the feed's `ttl` of 5 minutes.


## Update (30 Nov, later): the Upstox integration is built and waiting for the token

The integration is documented in `docs/research/upstox_integration_2026-11-30.md`.

**Built:**
- `data/upstox_client.py`, a read-only client that accepts only the Analytics
  Token. Order, portfolio and user paths cannot be called. It paces at 80% of
  each rate window and attaches provenance to every response.
- `research/sources/upstox_history.py`: resumable, content-addressed
  acquisition, a bulk guard, and validation against the held bhavcopy.

**Next:**
- **Step 1 above:** generate the **Analytics Token** (free, read-only, valid for
  1 year), not a trading token. The exact steps are in the integration document.
- **Step 2:** the bounded pilot of 33 requests.
- **Collector prices:** the collector would read `market-quote/ohlc` v3 after
  the close, at 500 keys per request. That is chosen only if the pilot shows its
  closes agree with the exchange's official closes; otherwise daily candles.
