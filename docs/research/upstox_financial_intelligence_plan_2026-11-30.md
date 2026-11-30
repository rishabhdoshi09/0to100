# Prospective financial intelligence from Upstox: plan and budgets (30 Nov 2026)

**Rules:**
- Everything here is captured **as observed**.
- Upstox fundamentals carry period labels only, never publication dates (pilot
  below). So a value is usable only from the moment QuantTerm first observed
  it, and never as historical point-in-time evidence.
- Nothing is overwritten. Revisions are tracked per period.
- Nothing here is bulk, and nothing is scheduled without a budgeted activation.

## What was measured (13 requests, 30 Nov 22:30 IST; raw kept privately in `/Users/apple/QuantTermResearch/upstox-fundamentals-pilot-20261130`)

| Endpoint | Shape | Periods | Size (compressed) | Dates |
| --- | --- | --- | --- | --- |
| Income statement, quarterly, `fs=true` | categories + full line items | latest 4 quarters | ~0.87 KB | none |
| Income statement, yearly | same | latest 4 years | ~0.57 KB | none |
| Balance sheet, `fs=true` | totals + line items | latest 4 years | ~0.72 KB | none |
| Cash flow | categories + line items | latest 4 years | ~0.57 KB | none |
| Key ratios | 7 current ratios with sector values | undated | ~0.45 KB | none |
| Share-holdings | promoter / FII / DII / public % | latest 4 quarters | ~0.50 KB | none |
| News (`/v2/news`, ≤ 30 keys per request) | heading, summary, link | last 7 days | ~0.8 KB per page | `published_time` (ms) |
| Full quote v3 (≤ 500 keys) | 5-level depth, circuits, `prev_close_price`, `last_trade_time` | live | ~1 KB per name | exchange time stamps |
| Corporate actions | dated events | ~12 months | <1 KB | announcement, ex and record dates |

## Priorities (information value × point-in-time integrity × cost)

| # | Dataset | Why | Cadence | Requests/day | Storage/yr | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Corporate actions (eligible names) | Needed for correct total returns | each session | ~850 | ~60 MB | **In A2-b** |
| 2 | News, eligible names | Dated (`published_time`), event clocks for prospective event studies | daily | ~30 | ~150 MB | Prepared (client); log not built |
| 3 | Full quote with depth, at 15:00 IST | Spread, depth imbalance, circuit proximity: prospective microstructure features | each session | 7 | ~150 MB | Prepared (client) |
| 4 | Quarterly income + share-holdings | First-observed time of each new quarter = a dated "results seen" clock; restatements detected | weekly per name | ~245 | ~25 MB | **Built**: `research/sources/upstox_fundamentals.py` (budgeted, not scheduled) |
| 5 | Yearly statements, balance sheet, cash flow, ratios | Slow-moving quality and value; as-observed only | monthly per name | ~115 | ~15 MB | Built (same module) |
| 6 | Company profile and competitors | Static descriptive data | quarterly | <10 | <5 MB | Not needed yet |

**Total if 2–5 were all active:** about 400 requests a day on top of the
collector's ~865, and about 350 MB a year. That is within every rate limit at
80% pacing. The snapshotter caps itself at 300 per run and 400 per IST day.

## Activation (one budgeted step each; none is bulk)

**F-A (items 4 and 5):**
- Run `upstox_fundamentals.run(...)` after the collector's evening work, at
  ≤ 100 requests per tick over the latest freeze's eligible names.
- Its observations are a **new feature family**. They enter no model until at
  least 3 months of observations exist, and are never pooled with history.

**F-B (item 2):** a news log with first-seen time and `published_time`, with
de-duplication by article link.

**F-C (item 3):** one depth snapshot per session at 15:00 IST.

All three run inside the collector's single Upstox process and its shared rate
limiter, after freezes and never near a deadline.

## Status update (30 Nov, 23:15 IST): built, gated, off

**Owner approval (30 Nov):** the staged, budgeted programme is approved after
the first five sessions pass their operational checks, with each capability
validated independently before activation.

| Capability | Module | Validation (≤ 3 requests, nothing stored) | Collector switch |
| --- | --- | --- | --- |
| F-A fundamentals (quarterly and yearly statements, balance sheet, cash flow, ratios, share-holdings) | `research/sources/upstox_fundamentals.py` | `python -m research.sources.upstox_intel fundamentals --isins ...` | `--intel fundamentals` (≤ 100 per tick, ≤ 400 per day) |
| F-B news | `research/sources/upstox_intel.py` (first sighting, event clock = later of published and seen) | `... upstox_intel news --isins ...` | `--intel news` (≤ 40 per tick, ≤ 120 per day) |
| F-C depth | same module (one snapshot per session, 15:00–15:20 IST) | `... upstox_intel depth --isins ...` | `--intel depth` (≤ 2 requests per session for about 850 eligible names) |

**Activation:**
- **Order:** after the five-session gate, one capability at a time, each only
  after its validation passes.
- **How:** add `--intel-root /Users/apple/QuantTermResearch/intel-upstox --intel <capability>`
  to the plist.
- **Runtime:** the same process and rate limiter as the collector; runs after
  every freeze; a failure is reported, never fatal.
