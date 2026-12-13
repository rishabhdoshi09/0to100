# Source permission reconciliation (13 Dec 2026)

Owner-directed engineering and permission reconciliation on `claude/cloud-20261208`, after the external
verification of 5cf43de4. Live trading HARD-LOCKED. Nothing was deployed to the Mac, no running research job was
touched, no data was acquired, no backtest was started, and no source was newly permitted. Every registry change
in this record only refuses more.

## 1. D2: one name, three different permissions

**What the two branches say**

| Branch | Record | What it says |
| --- | --- | --- |
| Host research, `claude/discovery-audit-20261212` (57a4d22, 12 Dec 22:27 IST) | `docs/research/autonomous_discovery_audit_2026-12-12.md` §4; `knowledge_catalogue/catalogue_v1.json` D-BHAV | "Information available now (D2 confirmed)"; "Held; D2 confirmed for private research"; the XS8 runner is listed RUNNING, which needs `/Users/apple/QuantTermResearch/xs8/D2_CONFIRMED_BY_OWNER.txt` (`research/xs_family.py`) |
| Cloud, `claude/cloud-20261208` | `cloud_cycle2_state.md`; workflow `Product Acceptance (real data)` | "D2 stays undecided"; the workflow failed as BLOCKED_D2 |

**What D2 is.** `master_takeover_2026-12-08.md` §13 item 2 defines the question the owner was asked: *"confirm D2"
(private research use of the held NSE archives, no new automated NSE collection)*. `f1_data_routes_2026-11-30.md`
frames it the same way: whether continued private, non-redistributed analysis of copies already held is
"non-commercial" in NSE's sense. New automated acquisition was listed as "Not allowed" independently of D2.

**Reconciled status.** The two branches do not contradict each other once the three permissions are separated:

| Permission | Status | Evidence | Where it applies |
| --- | --- | --- | --- |
| (a) Private research on the **held** NSE archives (bhavcopy 2010–2026, CA, identity, panels) on the owner's host | **CONFIRMED per the host records** (12 Dec). The only written record in the repo is model-authored (the audit and catalogue); there is no owner-authored relay comment or committed marker. | 57a4d22, catalogue D-BHAV, XS8 marker gate | Host research only (XS8, survivorship-aware autopsy, D9 re-runs). Not the desk, not CI. |
| (b) New **automated** NSE collection (`nse_web`, `nse_indices`), including the desk's own daily bhavcopy refresh | **NOT APPROVED.** D2 expressly excludes it; NSE's terms prohibit "systematic or automated data collection". | `data/source_permissions.py` (UNRESOLVED), egress guard | Everywhere. This is the open EOD-source gap (§5), not a D2 question. |
| (c) Real data in **cloud CI** (public repo, GitHub-hosted runners) | **NOT APPROVED.** It would be (b) on a third-party runner, and public logs/artifacts would expose data. | workflow gate (below) | CI. Stays on the labelled FIXTURE lane. |

**Change made so no approval can be broadened by name.** The real-data workflow treated `QT_D2_DECISION=APPROVED`
as permission to fetch with `nse_web` in CI, so an owner acting on the host D2 confirmation could have widened
(a) into (b)+(c) by setting one variable. The gate now:
- needs `QT_REALDATA_SOURCE_DECISION=APPROVED_FOR_AUTOMATED_CI_ACQUISITION` and `QT_REALDATA_SOURCE_ALLOW`;
- additionally needs `QT_NSE_AUTOMATED_COLLECTION=OWNER_APPROVED` if that value names `nse_web` or `nse_indices`;
- ignores `QT_D2_DECISION` (it says so in the failure reason if it is set);
- reports **BLOCKED_NO_PERMITTED_EOD_SOURCE** instead of BLOCKED_D2.

Checked with the gate script extracted from the workflow: 7 cases (nothing set; legacy D2 only; old variable names;
`nse_web` without the NSE flag; `upstox_api,nse_indices` without it; `nse_web` with it; `upstox_api`). Only the last
two pass.

## 2. FinTel: remaining enforcement gaps closed

`fintel/backend/app/core/source_gate.py` is now **allowlist-only**:

| Gap (after 5cf43de4) | Fix | Proof (tests/test_fintel_source_gate.py) |
| --- | --- | --- |
| Unknown hosts allowed unless `QT_EGRESS_STRICT=1` | Unknown hosts refused always; loopback/private allowed for httpx (FinTel's own services) | decisions under `QT_EGRESS_STRICT` "", "0", "1" |
| Redirect hops to unknown hosts (browser) | Chromium resolver rules end with `MAP * ~NOTFOUND`; allowed hosts map to themselves; only `localhost`/`127.0.0.1` exempt | real Chromium: redirect to refused, unknown, domain-suffix hosts → `ERR_NAME_NOT_RESOLVED`, server never sees them; negative control without the rules: every hop sent |
| WebSockets (a context route never sees them) | Same resolver rules (resolution happens per connection) | real Chromium: `new WebSocket` to each blocked host → error, no upgrade request reaches the server; control: upgrade sent |
| Unregistered subdomains / bare domain (`nseindia.com`, `www1.nseindia.com`, `beta.screener.in`) | Registry `domain_suffixes` for refused sources (below); browser `MAP d` + `MAP *.d` → NOTFOUND | unit + browser (`*.refdomain.localhost` fixture) |
| Proxy bypasses resolver rules | `--no-proxy-server` and a proxy-free browser env (was: refused hosts in `no_proxy`) | recording proxy sees nothing with the gate; control: it is asked |

Fixture hosts are `*.localhost`, which Chromium resolves to loopback itself, so the tests use the gate's own rules
unmodified and still never leave the machine. Known limits, documented in the module: Playwright's
`page.request`/`context.request` and SDKs with their own clients are not gated (the transport-inventory test
forbids both); a path-scoped source's owner override (IIMA `/iffm/`) cannot open its host in the browser (fail
closed; `check()`/httpx honour the prefix).

**Registry (QuantTerm and FinTel copy): unresolved hosts registered as blocked.** `SourceProfile.domain_suffixes`
attributes the bare domain and any unlisted subdomain to the refused source: `nse_web` (nseindia.com,
nseindia.in), `nse_indices`, `bse_web`, `screener`, `yahoo_finance` (yahoo.com), `news_web` (moneycontrol.com).
Exact host and path still decide first, so the NSE RSS feeds stay INVITED and other subdomains do not inherit that.
A test forbids suffixes on allowed sources, and a domain-matched host stays refused even under `QT_SOURCE_ALLOW` (an override opens the source's listed hosts only, never e.g. every `*.yahoo.com` host). Effect on QuantTerm's egress guard: these hosts are now refused even
with strict mode off (they were "unknown" and open). `google.com` was **not** given a suffix (it would refuse
unrelated Google hosts); the four desk RSS hosts, nasdaqtrader and Wikipedia were **not** registered, because the
owner's 12 Dec decision keeps unregistered news/US-universe hosts reachable on the desk (owner decision 4 below).

**Independent review** (fresh agent, of 17e78a75..0fe1a0b3): nothing important that lets a host through; fixed in
the next commit: the P6 audit now includes `api.app` / `terminal_product_api_parallel` (what the market_api child
actually runs; it walked clean); overrides no longer widen to a source's whole domain (and the FinTel browser needs
no global `EXCLUDE`); the real-data gate strips whitespace before looking for NSE sources; the FinTel lane also
fails if fewer than 33 tests ran. Accepted limits: the static walk does not follow `__import__`/non-constant
`import_module`/file-path loads (each such case in the reached set was checked by hand) and flags imports, not raw
HTTP calls to an LLM endpoint (the FinTel/QuantTerm egress registries are the control there).

## 3. CI lane that runs the six browser tests

New workflow **FinTel Source Gate (browser)** (`.github/workflows/fintel-source-gate.yml`): Python 3.11,
`requirements.txt` plus pinned `playwright==1.63.0` and `httpx==0.29.0`, `playwright install --with-deps chromium`,
then `tests/test_fintel_source_gate.py` and `tests/test_source_permissions.py` with
`FINTEL_BROWSER_TESTS_REQUIRED=1` (a missing Playwright/Chromium fails instead of skipping) and a JUnit check that
fails on any skip. Network: pip and the browser download only; the tests reach 127.0.0.1 only. No credentials, no
`QT_SOURCE_ALLOW`. It is a sixth workflow, separate from the five required ones; the main CI still runs the same
file (browser tests skip there).

## 4. Source decision table

Full table with verbatim terms, URLs and read dates: `source_decision_table_2026-12-13.md`. Summary (proposals;
the registry was not changed for any of these):

| Source | Proposed status | Basis (short) | Owner action |
| --- | --- | --- | --- |
| IIMA factor library | UNRESOLVED (unchanged) | citation request only, no licence; "to academics and practitioners" | email the authors, or decide |
| French data library | UNRESOLVED (unchanged) | copyright, no licence | email, or decide |
| Business Standard RSS (desk feed) | PROHIBITED | terms §1.1 ban automated collection, caching and AI/RAG use without written consent; no RSS carve-out | decide whether to register (removes 1 of the desk's 5 RSS feeds) |
| Google News RSS (`news_web`) | PROHIBITED (now UNRESOLVED) | Google News terms ban robots copying content | none needed: already refused |
| Economic Times, Mint, CNBC-TV18 RSS; Moneycontrol | UNRESOLVED | terms pages blocked from this environment, not read | read the terms in a browser |
| DuckDuckGo HTML; Marketaux API | UNRESOLVED | no grant for automated queries; Marketaux ToS bans script access | ask Marketaux in writing |
| RBI, PIB RSS paths; SEBI `/sebirss.xml` | INVITED_AUTOMATION (RSS paths only) | feeds published for automatic updates; reproduction with acknowledgement (SEBI: by emailed permission, keep headline + link) | decide (would be a widening) |
| nasdaqtrader Symbol Directory | UNRESOLVED | one personal, non-commercial copy; other use needs written consent | ask Nasdaq, or use an alternative |
| Wikipedia constituent lists | PERMITTED with conditions | CC BY-SA allows reuse; Wikimedia robot policy provides for bots (identifying UA with contact, low rate); WMF ToU/UA policy not readable here; lists are not point-in-time | read ToU/UA policy; choose a contact address; decide |

## 5. Can Upstox or Kite satisfy the EOD requirement?

Full verification: `eod_source_verification_2026-12-13.md`. **No drop-in replacement for bhavcopy.**
- **Kite Connect** cannot be the stored history: terms 4(b) bar building "databases, or otherwise creat[ing]
  permanent copies" unless Zerodha expressly permits (re-checked; the trailing "with the intent of redistributing"
  attaches to cached copies). It stays the live-quote/broker path.
- **Upstox** is permitted for a private persistent store and backtests ("Keep raw and normalised data long term …
  No retention limit, for your own private use"; re-checked). It does not provide delivery %, historical corporate
  actions (about 12 months), delisted history (12 of 1,717 served in E3), or the official close the same evening,
  and public CI use would be redistribution. Its candles appear split/bonus-adjusted, so the desk's on-read CA
  adjustment would double-adjust them unless changed.

## 6. DeepSeek and the no-LLM architecture (P6)

The registry's `deepseek_api` entry stays PERMITTED for optional owner-facing features only; its `use` field now
says so. A dependency and call-path audit (`tests/test_no_llm_native_path.py`) walks every import, lazy ones
included, from the canonical stack (desk APIs, market ops, autonomy supervisor/jobs, host supervisor, paper
autopilot, scanner, Brain, decision journal, sizer, portfolio risk, research harness, gauntlet, evidence levels)
and runs each import in a subprocess with no LLM keys and sockets refused. It found two real paths, both fixed:

1. `import risk.position_sizer` loaded `llm.deepseek_client` and the OpenAI SDK (risk/__init__ → risk_manager →
   `llm.signal_validator.TradingSignal` → llm/__init__). `TradingSignal` moved to `core/trading_signal.py`
   (re-exported, unchanged fields).
2. The stock workspace's XGBoost signal (`product.stock_workspace → screener.engine → ml.ensemble_signal →
   ml.xgboost_signal`) searched news through `news.semantic_index`, which embeds the query with OpenAI when
   `OPENAI_API_KEY` and Qdrant are configured. It now uses `news/keyword_match.py`, the keyword match the index
   already fell back to. **Behaviour change only on a host with an OpenAI key configured.**

One allowed edge remains, with its own proof test: `scan.auto_scan` (legacy, imported lazily by Brain for
`get_results`/`get_breadth`) imports the DeepSeek-polished trade coach only inside `_maybe_push_weekly_coach`,
which only the legacy `_worker` calls, and nothing on the canonical path starts that worker. Negative controls
show the walk flags `llm.dual_engine`, and flags the coach edge when the allowance is removed. Reverting the two
fixes makes the static audit and the `risk.position_sizer` import test fail with exactly these chains.

## 7. Decisions that need the owner

1. **D2 provenance.** Confirm in writing (e.g. a `quantterm-relay-v1` comment) that the host D2 confirmation
   covers (a) only: private research on the held archives on the host, with no automated NSE collection and no
   cloud/CI use. The repo has no owner-authored record of it.
2. **EOD source for the desk.** Upstox as a partial substitute (accepting no delivery %, next-morning official
   close or a labelled evening close, a CA-handling change), NSE's licensed EOD, or CMIE. Kite only with Zerodha's
   written permission.
3. **Business Standard RSS.** Register it as PROHIBITED (its terms forbid automated collection) and drop the feed,
   or obtain written consent.
4. **Unregistered desk hosts.** Keep the 12 Dec decision (ET, Mint, CNBC-TV18, nasdaqtrader, Wikipedia reachable as
   unknown), or register them per the table.
5. **Widening proposals** (none applied): RBI/PIB/SEBI RSS paths as INVITED_AUTOMATION; Wikipedia as PERMITTED with
   conditions.
6. **Permission emails** (optional): IIMA authors, Ken French, Marketaux, Nasdaq Trader.
