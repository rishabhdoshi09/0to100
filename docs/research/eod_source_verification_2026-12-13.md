> Research record, 13 Dec 2026. Independent verification by a research agent (session_01JGESyTEV3xecrCr3D9iqg2):
> repo files and providers' public pages only; no Upstox/Kite API call, no login, no market data. The main session
> re-checked the Kite 4(b)/2(e) and Upstox usage-policy quotes (stored copies of 12 Dec).

# EOD source verification: can Upstox API or Kite Connect satisfy QuantTerm's EOD requirement?

Date: 13 Dec 2026. Method: read the repo files and branch named below, and the providers' current public pages
(fetched 12–13 Dec 2026; WebFetch returns short verbatim quotes, capped at 125 characters each). No Upstox or
Kite API call, no login, no market-data download, and no repo edit.

Labels: **[V-text]** = verified verbatim on the provider's page. **[V-repo]** = measured and recorded in the
repo (an earlier authenticated pilot or E3 run; not re-measured here). **[INF]** = my inference.

## 1. The requirement, as stated in the repo

- `CLAUDE.md` "Data source policy": "History: **NSE bhavcopy** (official EOD + intraday overlay)". The egress
  guard makes `data/source_permissions.py` binding, and `nse_web` is UNRESOLVED, so it "fails closed".
- `docs/research/master_takeover_2026-12-08.md` §13 item 4: "**EOD data source**, required before any deploy of
  the integration branch: the egress guard stops NSE automated downloads." Line 51 lists the options: "D2,
  Upstox, or NSE's licensed EOD at ₹1 lakh/yr".
- `data/bhavcopy_store.py`: one `sec_bhavdata_full_DDMMYYYY.csv` a day covers every listed stock;
  `DEFAULT_DAYS = 500`; it carries `DELIV_PER` → `deliv_per`. (The docstring still says "~260 trading days";
  that is stale.) Corporate actions are applied on read from `logs/ca_events.json` (`data/corporate_actions.py`),
  so the store is assumed to be **raw** (unadjusted).
- Production consumers of delivery %: `scan/unified_scanner.py` (the DELIVERY_SPIKE signal and the delivery
  factor in `breakout_conviction`), `product/pit_features.py`, `gauntlet/validator.py` and `gauntlet/frontier.py`.
- Repo registry: `upstox_api` is PERMITTED, with retention "long term, no limit, private use". `kite_api` is
  PERMITTED, with retention "NO permanent database unless Zerodha expressly permits (terms 4(b))".

## 2. Provider text (current pages)

### Upstox
- API Usage Policy, https://upstox.com/developer/api-documentation/api-usage-policy (no last-updated date;
  footer "Copyright © 2026"). [V-text]
  - "You do not need a separate NSE, BSE or exchange market data licence for private use through Upstox APIs."
  - Allowed: "Store market data locally, including bid and ask depth", on the condition "For your own private use only."
  - Allowed: "Keep raw and normalised data long term", on the condition "No retention limit, for your own private use."
  - Allowed: "Use stored data for backtesting, ML research, microstructure research and slippage analysis", on
    the condition "For your own private use only."
  - Not allowed: "Sharing, selling, showing or giving third parties access to market data from Upstox APIs".
    Raw-data redistribution is barred "under any arrangement". The ban "applies to free and paid platforms alike".
  - Rate limits: "Repeatedly exceeding them can lead to a temporary suspension of API access."
  - Silent on cloud hosting, CI, open-source code and AI services.
- Historical Candle Data V3, https://upstox.com/developer/api-documentation/v3/get-historical-candle-data [V-text]
  - Days are "Available from January, 2000"; the maximum per request is "`1 decade` leading up to the to_date".
  - Fields: timestamp, OHLC, volume and OI. **There is no delivery field.**
  - **Corporate-action adjustment and delisted instruments are not mentioned.**
- Rate limits, https://upstox.com/developer/api-documentation/rate-limiting [V-text]
  - Standard APIs, historical candles included: 50/s, 500/min, 2,000 per 30 min. "Limits apply per API and per user."
  - Bulk quotes accept up to 500 instrument keys per request. A breach returns HTTP 429 (UDAPI10005).
- Analytics Token, https://upstox.com/developer/api-documentation/analytics-token/ [V-text]
  - "Each token has an expiry period of 1 year from the date of generation."
  - "only GET APIs are supported"; "free to use and does not carry any cost".
  - "Only one Analytics Token is permitted per account at a time."
  - Market data needs no static IP: "Call from any server, laptop or serverless function."
  - "Do not share this token with anyone."
- Corporate actions, https://upstox.com/developer/api-documentation/get-corporate-actions [V-text]
  - Covers "dividends, bonus issues, stock splits, and rights issues", with `expiry_date` (the ex or effective
    date) and `ratio`.
  - The only parameter is the ISIN. **History depth is not stated.**
- Expired instruments, https://upstox.com/developer/api-documentation/expired-instruments [V-text]
  - Futures and options only. Equities and delisted stocks are not covered.
  - The Backtesting page says Expired Instruments "are available on the **Upstox Plus** plan".
- `llms.txt`, the full doc index [V-text]: no page mentions delivery quantity or delivery %. The word "adjusted"
  does not appear.

### Kite Connect
- Terms, https://kite.trade/terms (no last-updated date shown). [V-text]
  - 2(e): "The APIs are not meant for placing fully automated trades (without manual intervention)."
  - 4(b): "Unless expressly permitted by Zerodha or by the applicable laws" … you will not "Scrape, build
    databases, or otherwise create permanent copies of such content", "or keep cached copies with the intent of
    redistributing". Also barred: "Copy, translate, modify, create a derivative work of, sell, lease, lend,
    convey, distribute" (and "publicly display").
  - 2(a): "You are not permitted to use the APIs and/or live market data for virtual/mock trading apps, trading
    related games". Also: "live market data obtained via Kite Connect cannot be displayed to the public at large."
  - 2(b): "Zerodha may set limits on your use of the APIs".
  - The terms never use the word "historical".
- Historical candles, https://kite.trade/docs/connect/v3/historical [V-text, paraphrased by the fetch tool]
  - Intervals: minute to 60minute, and day. History goes back "several years", with no stated start.
  - Fields: OHLCV plus optional OI. **No delivery field.**
  - **Adjustment is not mentioned.**
  - The instrument master returns live tokens only; expired tokens can't be fetched unless cached.
- Rate limits, https://kite.trade/docs/connect/v3/exceptions/ [V-text]: Historical candle "3req/second"; Quote "1req/second".
- Cost, https://support.zerodha.com/category/trading-and-markets/general-kite/kite-api/articles/what-are-the-charges-for-kite-apis [V-text]
  - "Connect - ₹500/month", which includes "Historical candle data".
  - The free Personal plan: "No historical or real-time data included."
- Forum: no express permission for a permanent database [V-text].
  - In threads 16295, 16384 and 16417 (kite.trade/forum), the staff reply only says to write to an email address.
  - One reply in 16417 (poster "VipulK", role not shown) says "For personal use, yes you can download the data".
    That is not an express permission from Zerodha under 4(b).

## 3. Verdict per requirement

| Requirement | Upstox API (standard, Analytics Token) | Kite Connect |
| --- | --- | --- |
| Daily OHLCV, full universe (~2,000 EQ) | **PARTIAL.** Permitted [V-text]. Feasible: about 2,800 per-key candle calls a day fit 2,000/30 min in about 45 min, or about 6 bulk quote calls of 500 keys [V-text limits; INF arithmetic]. Gaps [V-repo]: the day's candle is **not served the same evening** (missing at 20:07–21:00, present by 07:31 next morning). The evening quote close is the last trade: on 1 Dec, 1,397 of 2,983 names (47%) differed from the official close, median 33.6 bp. The official close arrives only as next session's `prev_close_price`. Duplicate or conflicting sessions and mixed timestamps must be handled. | **PARTIAL (fetch) / NOT SATISFIED (as a store).** Technically fetchable: 3 req/s, so about 11 min a day for 2,000 keys [INF]. Keeping the results as the desk's history is a database, which 4(b) bars unless Zerodha expressly permits [V-text]. Needs a daily interactive login [repo, CLAUDE.md]. |
| Delivery qty / % | **NOT SATISFIED.** No delivery field in the candle or doc index [V-text]. The repo also recorded it as bhavcopy-only [V-repo]. | **NOT SATISFIED.** No delivery field [V-text]. |
| Corporate actions | **PARTIAL.** The endpoint gives dated split, bonus, dividend and rights events with ratios [V-text], but covers only about the trailing 12 months, with no date parameter [V-repo pilot]. So no historical CA table; a prospective per-ISIN rotation works [INF]. Candle adjustment is undocumented [V-text]. E3 found "Only 45 suspected unadjusted corporate actions in 801 sampled names, so candles appear split/bonus adjusted" [V-repo]. **Integration risk [INF]:** the desk applies CA on read to an assumed-raw store, so adjusted Upstox candles would be double-adjusted. Adjusted history is also restated at each new action, so affected names need a re-fetch. | **NOT SATISFIED.** Kite has no CA endpoint, and adjustment is not documented [V-text]. |
| Persistent local store (~500 sessions) | **SATISFIED**, for private, single-user use: "Keep raw and normalised data long term … No retention limit" [V-text]. | **NOT SATISFIED** without Zerodha's express written permission (4(b)) [V-text]. |
| Research / backtests | **SATISFIED (permission)**: "Use stored data for backtesting, ML research…" [V-text]. **Data quality limits it** (next row; pre-2019 session gaps; per-key starts as late as 2003) [V-repo]. | **NOT SATISFIED** as a stored research panel (4(b)). On-demand fetch per backtest is not clearly excluded, but it is the same content, so this is an owner/Zerodha question [INF]. |
| Survivorship / delisted history | **NOT SATISFIED.** Delisted ISINs answer UDAPI100011 [V-repo pilot]. E3: "12 of 1,717 suspended or delisted keys served (0.7%)" [V-repo]. Expired instruments are F&O only, on the paid Plus plan [V-text]. Prospective capture from today builds a complete record going forward [INF]. | **NOT SATISFIED.** Live tokens only; expired ones are unavailable unless cached [V-text]. Caching them is itself a permanent copy [INF]. |
| CI in a public GitHub repo | **NOT SATISFIED for real data.** Public Actions logs and artifacts would be "showing or giving third parties access" [V-text clause; INF application]. "Do not share this token with anyone" [V-text] makes storing it as a GitHub secret questionable [INF]. Synthetic FIXTURE lanes are unaffected. | **NOT SATISFIED.** Same redistribution and public-display bar (4(b), 2(a)) [V-text], plus the daily interactive login [INF]. |

**Overall.** Kite Connect cannot be the persistent EOD store unless Zerodha gives express written permission;
it stays the live-quote and broker path. Upstox is the only permitted route among the two. It satisfies
permission for a private persistent store and for research. It does **not** satisfy:
- delivery %;
- historical CA events;
- survivorship-complete history;
- the same-evening official close;
- public-CI real-data use.

So it is a **partial substitute**, not a drop-in replacement for bhavcopy.

## 4. What needs an owner decision

1. **Adopt Upstox as the desk EOD source.** This is a separate deploy decision (`upstox_integration_2026-11-30.md`
   activation step 5). The Analytics Token must sit on the desk host (1-year expiry, one per account). The host
   `.env` already holds `UPSTOX_ANALYTICS_TOKEN` per the pilot doc [V-repo]. Decide whether the token may also
   run on cloud hosts (E3 used `/root/qt_upstox`). The policy is silent on hosting [V-text].
2. **Accept losing delivery %.** This removes DELIVERY_SPIKE and the delivery factor from conviction. It changes
   the feature set, so the frozen calibration and evidence gate (built on bhavcopy) need re-derivation, never
   pooling [INF].
3. **EOD timing.** Choose either the official close next morning (candle or `prev_close_price`), or an evening
   last-trade close that stays labelled as such ("stale must look stale").
4. **Corporate actions.** Choose either a prospective Upstox CA rotation plus no on-read re-adjustment of
   already-adjusted candles, or keep the held NSE CA table (D2). Historical CA is unavailable from Upstox.
5. **Survivorship-complete history.** Upstox cannot supply it. It needs D2, the licensed NSE EOD (about ₹1 lakh/yr
   per the takeover doc), or CMIE.
6. **Kite.** It would serve as a store only with express written permission from Zerodha. The forum replies are
   not that permission.
7. **CI.** Keep the public repo on FIXTURE data. Do not route Upstox raw data or the token through GitHub
   Actions [INF].

## 5. Repo observations (no edits made)

- `data/source_permissions.py::upstox_api` lists the `corporate_actions` capability with no depth caveat. The
  measured coverage is about 12 months.
- The `data/bhavcopy_store.py` docstring says "~260 trading days", but `DEFAULT_DAYS = 500`.
- An unattributed Upstox community reply (https://community.upstox.com/t/api-usage-clarification/13250) says
  "Yes, you can distribute market data to Upstox users". That conflicts with the formal policy. It was not
  relied on.

No profitability or edge claims are made here.
