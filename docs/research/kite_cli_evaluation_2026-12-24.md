# Kite CLI evaluation — 24 Dec 2026

Status labels: **[measured]** = run on the owner's Mac on 24 Dec; **[doc]** = Zerodha's
documentation or source (commit `0ff954d`, release v0.2.11); **[terms]** = preserved terms
pages; **[pending-login]** = needs the owner's own `kite auth login`, then
`QT_KITE_CLI=1 venv/bin/python -m research.kite_cli_benchmark --out <dir>`.

## What Kite CLI is

* Official Zerodha, MIT-licensed Rust binary; 22 Dec 2026 announcement. It has a TUI and a
  scriptable CLI with `--json` on every command [doc].
* It signs in with the owner's Kite user ID, password and 2FA, entered **interactively** in a
  TTY (it refuses under `--json` or without a TTY). It uses Zerodha's own embedded app
  (`api_key = "kitecli"`, `api_root = https://api-mobile.kite.trade`) [measured, `doctor --no-live`].
  **No Kite Connect subscription is needed** [doc: announcement].
* Tokens expire daily around **06:00 IST**, with no automatic renewal [doc]. That is the same
  daily-login burden as Kite Connect, but a **separate session**. QuantTerm's `KITE_API_KEY` /
  `KITE_ACCESS_TOKEN` env vars override the CLI's own session [doc], so the adapter strips them.
* The read surface is the Kite Connect REST API: `/quote`, `/quote/ohlc`, `/quote/ltp`
  (500/1000/1000 instruments per call, **1 request/s**), `/instruments/historical`
  (**3 requests/s**, documented per-interval span limits), the instrument master (public, no
  session) and option-chain snapshots built from quotes [doc].
* The write surface (orders, GTT, alerts/ATO, portfolio convert, raw POST/PUT/DELETE) is dry-run
  unless `--confirm` is passed [doc]. **QuantTerm can never reach it** (see the adapter below).
* Compatibility [measured]: the x86_64 Mach-O build has a minimum macOS of 10.12, and it ran on
  this MacBook Air (macOS 12.7.6). `kite --version` = `0.2.11`. The install was by hand: download
  pinned to v0.2.11, SHA-256 verified against the release `checksums.txt`
  (`ac7ea66f…24eebb`), placed in `~/QuantTermTools/kite-cli/v0.2.11/`, not on the shared PATH.
  The official `install.sh` was read first; it was benign (download, checksum, copy) and was
  not piped to a shell.

## Measured so far (no session)

| Item | Result |
| --- | --- |
| Instrument master | 129,731 records, 105.6 MB NDJSON in `~/Library/Caches/kite/`, refreshed after 07:00 IST |
| NSE cash instruments | 10,383, the **same count as the Kite Connect CSV**; **ISIN on 10,011**, plus `series` (EQ 3,195; BE 171; SM 479; …), circuit limits, freeze qty. **The Connect CSV has no ISIN** |
| QuantTerm active universe (2,814) | 2,814 resolved in both the CLI and Connect masters |
| Delisted universe names (703) | 15 still present: **current listings only**, so no survivorship fix |
| `market resolve` latency | 6.0 s cold (master download), **1.5 s warm**. Re-parses the master per call, so unsuitable for per-symbol bulk use; read the cache file instead |
| `doctor --no-live` | 0.03 s; `doctor` live 0.37 s (no session → `ok:false`, setup hint) |

## Pending the owner's login [pending-login]

Quote coverage and depth presence, spread distribution (re-run in market hours), LTP agreement
with Kite Connect, historical depth per interval and span limits, daily-candle accuracy against
the official NSE bhavcopy (5 sessions × 60 names), option-chain OI and two-sidedness, and latency
and error rates per command. The benchmark writes metrics only.

## Capability matrix

| Capability | Kite CLI | Kite Connect (in use) | Upstox API | NSE official | DalalOS Pro | Local datasets |
| --- | --- | --- | --- | --- | --- | --- |
| Live LTP/OHLC/quote | Yes, same endpoints as Connect [doc]; 1 req/s | Yes (desk authority) | Yes (v3 full quote; evening close = last trade [measured 1 Dec]) | Index-API snapshot (~750/call), ToU bars automation [terms] | No | — |
| 5-level depth | Yes [doc] | Yes | Yes | Partial (website) | No | — |
| Historical daily | Yes, documented span 2,000 d/request; depth [pending-login] | Yes, "several years" [terms] | Since 2000 (documented, not measured) | Bhavcopy since 2010 (held) | No prices | **Bhavcopy store: 1,780 sessions, CA-adjusted on read** |
| Historical intraday | minute…60minute; depth [pending-login] | Same API | Minute since 2022 (documented); gaps measured 21 Dec (69/90 names had no bars) | No | No | Private Upstox minute bars (selected days) |
| Futures / OI history | `--oi`, `--continuous` [doc] (current contracts; no permanent copies) | Same API | Current contracts only; **expired-contract history refused for the Analytics Token (HTTP 401 UDAPI1149, measured 25 Dec)** | F&O bhavcopy (ToU: no automated collection) | No | **None held** (corrected 25 Dec: the 24 Dec draft wrongly said held) |
| Option chain snapshot | Yes (`options chain`, ≤25 strikes/side, OI, bid/ask) [doc] | Build from quotes | Yes | Website only | No | — |
| Instrument master | Public NDJSON with **ISIN** [measured] | CSV, no ISIN | NSE_EQ\|ISIN keys | Symbol lists | — | `instruments_cache.csv` |
| Delisted / survivorship | No (current only) [measured] | No | Partial (recent only) | Bhavcopy keeps them | 0/40 delisted [measured 13 Dec] | universe_history.json (703 delisted) |
| Corporate actions | No | No | Dated CA list | Yes | Index events, market cap | `ca_events.json` |
| Fundamentals (PIT) | No | No | Undated | XBRL (ToU) | Versioned, but history is backfill | — |
| Automation allowed | Scripted reads invited by the announcement | Yes (API); not fully automated trading [terms 2(e)] | Yes [terms] | **No** (ToU) | Yes | — |
| **Permanent storage** | **No** without Zerodha's express permission (Kite terms 4(b) cover the same content) | **No** [terms 4(b)] | **Yes**, private, no limit [terms] | Personal download only | Permissive (internal) | Held copies (owner D2) |
| Auth | Interactive user/pwd/2FA, daily ~06:00 expiry | Daily login (`main.py login`) | Analytics token, 1 year | None | API key | — |
| Cost | **₹0** | ₹500/month | ₹0 | ₹0 (licensed EOD ₹5 L/yr) | ₹699/month | — |

## Decision

1. **Adopt as an optional, read-only continuity source**: `data/kite_cli.py`, behind
   `QT_KITE_CLI=1` (off by default). It is used only when Kite Connect is not the active quote
   authority, ahead of the NSE/Google scrapes (`data/live_quotes.py`). It gives the same
   exchange-grade data as Connect, with depth and a `liquidity` block (spread in bps,
   5-level notional) per quote.
2. **Not a historical-acquisition route.** The CLI reads the same Kite API content, and the
   Kite terms forbid permanent databases without Zerodha's express permission. The research
   store stays on NSE bhavcopy (held) plus Upstox (storage permitted). CLI candles are for
   on-demand, ephemeral use (charts, a one-off check), never written to the store.
3. **Possible saving (owner decision, after the benchmark):** if the logged-in benchmark shows
   quote/depth parity with Connect, the ₹500/month Connect subscription could be dropped for the
   **read** path. Two things argue against it: (a) the desk's Connect integration (ticker, GTT
   reads, auth revival) is mature and tested, while the CLI is two days old; (b) both need the
   same daily interactive login, so it saves no operator effort. Recommendation: keep Connect
   as the authority. Run the CLI as a monitored shadow for ≥ 20 sessions, recording
   availability, latency and LTP agreement, before any change.
4. **Not adopted:** the TUI, `stream` (Connect's ticker already serves the desk), `request`
   (raw escape hatch), all write commands, `upgrade` (version pinned; upgrades by deliberate
   re-pin only).

## Adapter safety (tests/test_kite_cli.py, 43 tests)

Allowlisted read commands only, with `--confirm` refused anywhere in argv. argv is re-validated
before every run, with `shell=False` and stdin closed. The child environment is rebuilt with no
`KITE_*` variables (a real child-process test proves it). The binary is pinned and its version
checked (`0.2.x`). Source permission (`kite_cli`, api-mobile.kite.trade) is checked per networked
call. Pacing is cross-process (fcntl lock files) at 1.05 s for quotes, 0.35 s for historical and
0.11 s for other calls. Retries (≤ 2) happen on rate-limit/network errors only, and a circuit
opens after 3 failures for 60 s. A missing or expired session is remembered for 300 s, with no
subprocess calls in that window. Errors are redacted. Quotes, depth, candles (OHLC consistency,
increasing timestamps, finite values), resolve and chains are schema-validated. Output is capped
at 24 MB. No market data is written to disk.

## Owner actions

* Once, in your own terminal: `~/QuantTermTools/kite-cli/v0.2.11/kite auth login`. Then
  `QT_KITE_CLI=1 venv/bin/python -m research.kite_cli_benchmark --out /Users/apple/QuantTermMaintenance/20261224_kitecli`,
  preferably once in market hours (10:00–15:00 IST) for live spreads.
* Enabling it on the desk (`QT_KITE_CLI=1` in the host `.env`) is part of a deploy and needs an
  explicit "deploy <sha>".
