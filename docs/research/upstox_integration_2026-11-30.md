# Upstox as QuantTerm's permitted research-data source (30 Nov 2026)

## How this was established

**Evidence:** every claim comes from Upstox's own documentation, read on 30 Nov.
- The pages are preserved with SHA-256 in
  `/Users/apple/QuantTermResearch/source-terms-20261130b/upstox/`, including the
  full API index (`llms.txt`).
- The real instrument masters (`NSE.json.gz`, `suspended-instrument.json.gz`)
  are in `/Users/apple/QuantTermResearch/upstox-reference-20261130/`.

**Update (30 Nov, evening):** the Analytics Token is configured and the
Upstox-only pilot has run.
- Measured results: `docs/research/upstox_pilot_2026-11-30.md`. Where they
  differ from the documented claims below, the measurement wins.
- **Delisted ISINs are not served.**
- **Corporate actions cover only about 12 months.**
- **Coverage per key can start well after January 2000.**
- The comparison with the held NSE files waits for D2.

## Permission (verified, `upstox_api_usage_policy.html`)

**Licence:** "You do not need a separate NSE, BSE or exchange market data
licence for private use through Upstox APIs."

**Allowed, "for your own private use only":**
- fetching historical, intraday and live data;
- storing it locally (including depth);
- keeping raw and normalised data long term ("No retention limit");
- backtesting and ML research on stored data;
- paper trading with virtual capital.

**Not allowed:**
- showing the data to other users of a site or app;
- redistributing raw data to third parties "under any arrangement".

**In QuantTerm** this means:
- the system stays private and single-user;
- **raw Upstox market data is never sent to external AI services** (the
  DeepSeek / JARVIS context), because that would give a third party access;
- derived, non-raw summaries need their own review before any such use.

The profile is recorded in `data/source_permissions.py::upstox_api`.

## The Analytics Token (verified, `analytics_token.html`)

- "a long-lived access token (**1-year validity**) that provides **read-only**
  access"; "cannot be used for order placement, order modification".
- "**free to use**"; "only GET APIs are supported"; "Only one Analytics Token is
  permitted per account at a time".
- **No static IP needed** for: Market Quote, Historical Data, Option Chain,
  Market Information, Fundamentals, News, IPO and WebSocket.

## What Upstox offers, against QuantTerm's needs

| Need | Upstox endpoint | Coverage (documented) | Point-in-time status |
| --- | --- | --- | --- |
| Historical daily | `GET /v3/historical-candle/{key}/days/1/{to}/{from}` | From **January 2000**; up to 1 decade per request | Exchange prices; adjustment **not stated** (pilot measures it) |
| Intraday | `/v3/historical-candle/{key}/minutes/{n}/…`; `/v3/historical-candle/intraday/{key}/…` (today) | Minutes and hours from **January 2022** | — |
| Quotes and depth | `/v3/market-quote/quotes` (full, 5-level depth), `ohlc`, `ltp` | Up to 500 keys per request | Live snapshot |
| Instruments | `assets.upstox.com/…/NSE.json.gz`, `suspended-instrument.json.gz`; `/v2/instruments/search` | **Measured:** 2,797 active NSE_EQ EQ; key = `NSE_EQ\|<ISIN>` in 2,797/2,797 | Today's master only; no historical membership |
| Calendar | `/v2/market/holidays` (current year, or one date); `/v2/market/timings/{date}`; `/v2/market/status/{ex}` | Current year | — |
| Corporate actions | `/v2/fundamentals/{isin}/corporate-actions` | Dividends, bonus, splits, rights, with **announcement, ex and record dates and amounts** | Date-stamped (day precision). This is the route to dividend-inclusive returns, to be validated |
| Financial statements | `/v2/fundamentals/{isin}/income-statement`, `balance-sheet`, `cash-flow`, `key-ratios` | Annual and quarterly; period labels like "Mar 2025" | **No publication date, no revision history: CURRENT_REVISED_UNDATED.** Current analysis only, **never historical predictive research** |
| Shareholding | `/v2/fundamentals/{isin}/share-holdings` | Quarterly percentages | Undated period labels |
| News | `/v2/news` | **Past 7 days only**; `published_time` in epoch ms | Prospective only |
| Expired contracts | expired-instrument endpoints | **Upstox Plus (paid)** | Not used |

**Limits** (rate-limiting page): standard APIs allow 50/s, 500/min and 2,000
per 30 min, per API and per user. Repeated breaches "can lead to a temporary
suspension".

## Can Upstox extend QuantTerm's qualified history? What the evidence allows

**What it can add:**
- Daily prices from **January 2000 at most**: that is the endpoint's documented
  start, not measured coverage. Coverage is reported per instrument by the
  pilot; any one key may start later or have gaps (correction, review QT-13).
- ISIN-keyed series, so a ticker rename does not break the series.
- Dated corporate actions, which could give dividend-inclusive returns.
- Index candles (Nifty 50, Nifty 500, India VIX, and many sector indices).

**What it cannot add, as of today's evidence:**
- **A survivorship-complete pre-2019 universe.**
  - The suspended-instrument file lists recent delistings, such as Mindtree
    (2022), IDFC (2024) and the Tata Motors DVR (2024).
  - But not older ones: Ranbaxy (2015), ING Vysya (2015), Cairn (2017),
    Capital First (2018) and GSK Consumer (2020) are absent.
  - Nor is it a delisting list. It also holds suspended *series* of live
    companies.
  - Whether candles are served for delisted keys at all is **unknown until the
    pilot**.
- **Historical universe membership.** Only today's master is available, with no
  dated membership.
- **ISIN changes on face-value splits.** A split creates a new ISIN and so a new
  key, and the old key's history must be linked by corporate-action evidence.
- **Index total return.** Only price indices are available.

**So the qualified approach** is that the held 2010–2025 NSE panels (subject to
D2) define survivorship and membership, and Upstox **validates and extends** them:
- price continuity;
- adjustment behaviour;
- dividends from corporate actions.

Upstox alone is not a survivorship-aware history before about 2019. **No
predictive look is involved, and PIVOT-02 is untouched.**

## The validation pilot (bounded; ready; needs the token)

`python -m research.sources.upstox_history --root <small dir> --bhav /Users/apple/0to100/logs/bhav --max-requests 60`

(`--bhav` names the held exchange files explicitly: with no CSVs there, the pilot stops before any request.)

**Scope:** 11 fixed instruments, daily from 2000 to today, **33 requests**, well
under every limit:
- 3 indices;
- 4 large caps;
- 1 renamed company (Tata Consumer, ex-TATAGLOBAL);
- 3 delisted names (Mindtree, IDFC, Tata Motors DVR).

**Each response** is stored content-addressed with provenance, and the run
resumes from its manifest.

**What it measures, per series:**
- first and last available date;
- conflicts between overlapping windows;
- against the held NSE bhavcopy (internal SSD, 2019-06 → 2026-09):
  - the share of matching closes;
  - the mismatch ratios, which reveal split/bonus adjustment;
  - sessions missing on either side.

**Decides:**
- (1) whether Upstox daily candles are adjusted;
- (2) whether delisted ISINs are served;
- (3) close-level agreement with exchange files;
- (4) how far back coverage really goes.

**Queued for when Expansion is reconnected** (not run now):
- the CA-table comparison (Upstox corporate actions against the held NSE CA
  history);
- the identity-map join for renamed symbols;
- any acquisition beyond the pilot. A bulk run is refused unless its store is
  on Expansion and `allow_bulk=True`.

## How to generate and configure the Analytics Token (you; about 3 minutes)

1. **Generate it.**
   - Sign in at **https://account.upstox.com/developer/apps#analytics** (the link on Upstox's own Analytics Token page).
   - Open the **Analytics** tab, click **Generate Token**, then **Confirm**.
   - Click the copy icon next to the truncated token.
   - Use no other token type: never an order-enabled or OAuth access token.
2. **Store it** on the Mac in the host `.env`. That file is already mode 600 and
   git-ignored. Paste the token at a hidden prompt, so it never reaches the
   screen or shell history:

   ```zsh
   read -s "T?Paste the Upstox Analytics Token: "; echo
   printf 'UPSTOX_ANALYTICS_TOKEN=%s\n' "$T" >> /Users/apple/0to100/.env; unset T
   chmod 600 /Users/apple/0to100/.env
   ```
3. **Verify** with one read-only call. It prints only ok/latency or an error
   class, never the token:

   ```zsh
   cd /Users/apple/0to100/.claude/worktrees/bridge-cse_01JGESyS9RAVLMVizRii4Ue7
   /Users/apple/0to100/.venv/bin/python -c "from data.upstox_client import UpstoxClient as C; print(C().health())"
   ```
4. **Never** paste the token into chat, GitHub, a commit or an issue. If it
   leaks, revoke it on the same page (Revoke button) and generate a new one.
   Only one token can exist at a time.
5. **Renew** it before its 1-year expiry. The expiry date is shown on the
   Analytics tab.

## Activation checklist (each step needs your words where marked)

1. The token is configured and `health()` reports ok (you).
2. The pilot runs once. It is bounded at 33 requests, makes no predictive use,
   and its report is reviewed.
3. The adjustment, coverage and close-agreement findings are recorded in this
   document.
4. **Collector substitution** (A2-b, your words). The collector would take
   prices from Upstox:
   - **Option 1:** `market-quote/ohlc` v3 after the close (500 keys per
     request, about 6 requests for the EQ universe).
   - **Option 2:** daily candles, about 2,800 requests per evening.
   - The choice follows the pilot's close-agreement result.
   - Delivery-percentage features become unavailable, and that is recorded as a
     feature-set change: a new config hash, never pooled with the old one.
5. **Desk** use of Upstox (for example, history refresh) is a separate deploy
   decision. Kite stays the broker integration. Nothing that works today is
   replaced without cause.
