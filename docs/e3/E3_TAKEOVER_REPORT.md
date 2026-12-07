# QuantTerm — E3 takeover report (7 Dec 2026)

Base: `claude/takeover-20261129` @ `741c40c8`. All E3 work is uncommitted-to-remote until the owner
saves it to a new branch (suggested name `e3/takeover-20261207`). Nothing was pushed, merged, deployed,
bought or sent. **Live broker execution remains hard-locked** (see §5).

Status vocabulary: **VERIFIED** (reproduced here, evidence linked) · **FAILED** (tested, does not meet the
bar) · **BLOCKED** (cannot be tested without an owner action/credential/data) · **UNVERIFIED** (not tested).

## 1. What E3 found and changed

| # | Finding (root cause) | Evidence | Change | Status |
|---|---|---|---|---|
| F1 | **The source-permission registry was advisory.** `data/source_permissions.py` marks `nse_web`, `nse_indices`, `bse_web`, `yahoo_finance`, `google_finance`, `screener`, `news_web` as UNRESOLVED, but ~37 acquisition modules call `requests`/`yfinance` directly. On first start in this cloud pod the product downloaded 41 NSE bhavcopies automatically while D2 is unresolved. | `runtime_data/logs/bhav` had 41 CSVs after the first boot (deleted). | `data/egress_guard.py`: process-wide guard on `requests.Session.request` **and** `curl_cffi` (yfinance's transport). A registered, not-permitted host fails closed as a `ConnectionError` subclass (existing callers already treat that as "data unavailable"; nothing is substituted). Installed by every launcher process (`terminal_product_api_parallel`, `operations.market_ops`, `main.py`, `backend/server.py`). Owner re-enables a source only with `QT_SOURCE_ALLOW=<id>`. New `/api/source-permissions` + System panel. | VERIFIED (`tests/test_egress_guard.py`, 5 tests; preview shows 199 NSE + 40 Yahoo requests refused) |
| F2 | **BE/BZ sessions dropped.** `bhavcopy_store._read_day` kept `SERIES == "EQ"` only, so a stock moved to trade-for-trade lost those sessions (history gaps), and a stock currently in BE/BZ kept serving a *stale* EQ frame to the scanner. | Code read; `research/panel/fullpanel.py` already used `("EQ","BE","BZ")`. | Store keeps EQ/BE/BZ rows (EQ preferred on duplicates) for continuity; `_SERIES_LAST` records each symbol's latest official series (persisted in the pickle). `get_ohlcv()` returns `None` for a symbol whose latest official bar is not EQ (not a normal-market candidate) unless `tradable_only=False` (research). Movers stay EQ-only. | VERIFIED (`tests/test_bhavcopy_series_continuity.py`) |
| F3 | **Racy-clean bug in archive validation cache.** `_validated_disk_file` was `lru_cache`d by `(size, mtime_ns)` without the quiet-period guard, so a file rewritten within one coarse timestamp tick reused the old verdict. | `tests/test_bhavcopy_disk_listing_cache.py` failed in this environment (the first failure of the baseline run). | Only quiet files (>2 s) use the memoised verdict. | VERIFIED |
| F4 | **PR #334 — rank IC was not Spearman when outcomes are missing.** | 0.4961 vs 0.4000 on the PR's example. | Fixed; registered as amendment A-E3-1 before any look. | VERIFIED (`docs/e3/methodology_amendment_A-E3-1.md`) |
| F5 | **PR #335 — label cache accepted different content with the same calendar.** | Regression test. | Content fingerprint bound to labels; legacy/mismatched caches refused. | VERIFIED |
| F6 | **Equity paper book opened at ₹1 lakh while F&O used the account capital (₹1 crore).** `PaperBook(capital=100_000)` default in the forward book constructors. | Code read; owner directive 3 Dec. | Fresh forward books (`PaperAutonomyManager`, `decision_service`) open at `account_paper_capital()` (`TRADING_CAPITAL`). A restored book keeps its recorded capital (accounting is never silently rebased). | VERIFIED (`tests/test_crore_equity_paper_capital.py`: 1%/10%/5% limits on ₹1 cr) |
| F7 | **Per-symbol credential re-read.** `kite_client._fresh_env` resolved the repo path and re-parsed `.env` on every call; the scan calls it once per symbol. | cProfile: 2,005 calls, ~4 s of `lstat` per 2,000-symbol scan here (far worse on the host's external disk). | Parse cached by the file's stat identity (inode, size, mtime_ns); files modified <2 s ago are never memoised, so a fresh login is seen immediately. | VERIFIED (profile) |
| F8 | **Synthetic replay harness was broken.** `scripts/seed_replay_store.py` wrote CSVs without `DATE1`, which the store's integrity contract rejects, so the "fixture" scan silently fell through to the yfinance fallback (real data mixed into a synthetic benchmark). | First benchmark run fetched real Yahoo symbols. | Harness writes `DATE1`; benchmark refuses to run on an empty fixture. | VERIFIED |
| F9 | Live-lock coverage had no static proof. | — | `tests/test_live_lock_static_boundary.py`: AST scan proves `KiteConnect` is constructed only in `data/kite_client.py` (whose proxy routes every non-allowlisted SDK call through the interlock), no raw mutating HTTP to Kite exists, and the interlock ignores every env flag. | VERIFIED |

## 2. Module audit (KEEP / SIMPLIFY / REPAIR / REPLACE / REMOVE)

| Area | Verdict | Reason |
|---|---|---|
| `product/live_execution_interlock.py`, `data/kite_client.py` guarded proxy | KEEP | Single broker boundary, allowlist-of-reads design, now statically tested. |
| `data/bhavcopy_store.py`, `data/bhavcopy_integrity.py` | REPAIR (done: F2, F3) | Sound integrity design; series and cache defects fixed. |
| `data/source_permissions.py` | REPAIR (done: F1) | Registry existed but was not enforced. |
| `research/harness.py`, `research/overlap_inference.py`, `gauntlet/`, `research/factor_eval.py` | KEEP (+REPAIR F4/F5) | Dependence-aware inference, FDR, purged CV, reserve boundary — the scientific core. |
| `research/panel/fullpanel.py` | KEEP | Already EQ/BE/BZ and reserve-boundary aware. |
| `scan/unified_scanner.py` (17 chart signals) | SIMPLIFY / FREEZE | No signal or combination has a proven net edge (−0.111R, CI excludes 0). No further tuning without a new economic hypothesis; keep as a feature generator and evidence-gated (BUY gate already never fires without proof). |
| `execution/autopilot.py` + `execution/trade_executor.py` (legacy equity engine, `logs/trades.db`) vs `product/paper_autopilot.py` + `PaperBook` | REPLACE (legacy → modern) | Two equity engines share one account and only cross-check symbols/risk. Retire the legacy path once the owner confirms no live dependency (deferred: money-path, needs owner sign-off). |
| `legacy_app.py` (164 KB), `ui/` (26k lines Streamlit), `scan/auto_scan.py`, `pages/` | REMOVE (deferred) | Not started by the canonical stack; still imported by archived tests. Remove with their tests in one reviewed change. |
| `fintel/`, `ems/`, `simulator/`, `analysis/`, `signals/` | REMOVE (deferred) | Zero imports from canonical paths. |
| `terminal_product_api_parallel.py`, `_terminal_product_api_parallel_core.py` | SIMPLIFY | Compatibility shims; launcher should target `api.app:app` directly. |
| 103 modules opening their own `sqlite3` connections | SIMPLIFY (backlog) | Root of checkpoint/flush overhead on the host; consolidate behind `core/atomic_io` helpers store by store, with before/after host benchmarks. |

## 3. Performance (profile first; synthetic fixture, 16-core pod — NOT the 8 GB MacBook)

Workload: 2,000 synthetic symbols × 260 sessions (`scripts/seed_replay_store.py`, evidence class
TEST_FIXTURE), canonical `run_whole_market_scan`, egress guard on, 3 runs.

| Measure | Base `741c40c8` | E3 | Target |
|---|---|---|---|
| Full-market scan, median | 5.60 s | 5.11 s | < 5 min — VERIFIED on fixture |
| Full-market scan, max | 7.10 s | 6.79 s | |
| Store build from 260 CSV sessions | 8.2 s | 8.4 s | |
| Cached dashboard API (24 read endpoints, n=10) | — | median 0.9–6.3 ms, max ≤ 76 ms | < 1 s — VERIFIED (empty runtime) |

Interpretation: on this machine the scan's compute is seconds, so the **23-minute host scan is I/O/network
bound** (external spinning exFAT disk, Kite historical calls, per-call file reads such as F7). Paper cycle
(15 min) and settlement (73 min) on the host are **UNVERIFIED** here: they depend on the host's persisted
state and broker session. Reproduce on the host with `scripts/bench_scan.py` and `scripts/bench_api.py`.

## 4. Research and learning status (no new market look was taken)

- **Demonstrated alpha: none.** E3 found no permitted data path in this environment: NSE web/indices and
  Yahoo are UNRESOLVED (now enforced), Kite forbids building permanent databases (terms 4(b)), Upstox is
  PERMITTED for private research but needs the owner's account. Registered alpha discovery is therefore
  **BLOCKED** on (a) an Upstox token for research history or (b) the owner's D2 decision.
- Chart-pattern optimisation is stopped (no new economic hypothesis). Next hypotheses worth registering
  are listed in `docs/research/research_roadmap_2026-12-02.md`; none was run.
- **Learning ON vs OFF: BLOCKED** — needs settled forward paper outcomes (currently ~1 trade per branch).
- Calibration (Brier / reliability): **BLOCKED** — no validated probabilities exist.

## 5. Live-lock proof

`product/live_execution_interlock.get_live_execution_state()` returns `locked=True, authorized=False`
unconditionally; every non-read `KiteConnect` attribute goes through `assert_live_execution_allowed`;
`tests/test_live_lock_static_boundary.py` proves no other construction or raw mutating HTTP path exists.
Telegram taps remain paper-only (existing tests).

## 5b. Research cycle E3-1 (Upstox data, 7 Dec 2026)

Three pre-registered studies, one look each: H-TS-01 trend exposure **FAIL**, H-SR-01 sector rotation **FAIL**,
H-TOM-01 turn-of-the-month **PASS** by its rule, but the holdout is weak (p 0.054), decaying and concentrated,
so it runs only as a forward shadow (`research/tom_shadow.py`). Full report:
`docs/research/e3_research_cycle_1_2026-12-07.md`.

## 5c. Research cycle 2: stock ranking (Upstox panel, 2,315 served NSE stocks)

H-XS-E3-01 (4 models) **FAIL** in development, with frozen momentum the near miss (Holm p 0.051) and the ML
models worse. H-XS-E3-02 **FAIL** on the untouched 2022–2025 sample (+7.6–8.1%/yr, not significant, Sharpe
no better than equal-weight). Weak predictive information exists; no established net edge. See
`docs/research/e3_research_cycle_2_2026-12-07.md` and `e3_root_cause_ranking_2026-12-07.md`.

## 6. Scorecard (0–10, evidence-only; critical failures not averaged)

| Dimension | Score | Evidence |
|---|---:|---|
| Data reliability | 5 | Integrity contracts strong and now permission-enforced; BE/BZ fixed; but no permitted history source is configured, so the product cannot run on real data without owner action. |
| Research integrity | 9 | Pre-registration, overlap-robust inference, reserve boundary, failed experiments preserved; two statistic defects fixed with an amendment registered. |
| Demonstrated alpha | 2 (unchanged; momentum point estimate positive but not significant) | First registered PASS (H-TOM-01) on permitted data, but weak holdout and no forward evidence yet; trade-level −0.111R unchanged. **Still critical.** |
| Learning effectiveness | 1 | Historical ML vs frozen test done: learned models subtract 9–17 pp/yr; forward ON vs OFF still unmeasured. **Critical.** |
| Accounting | 6 | PaperBook limits verified on ₹1 cr; two equity engines still share one account. |
| Risk | 8 | 1% / 10% / 5% enforced and tested; shared equity/F&O ceiling exists. |
| Autonomy | 5 | Durable scheduler exists; host outages documented; not exercised end-to-end here. |
| Performance | 6 | Compute targets met on fixture; host paper-cycle/settlement unverified. |
| Usability | 6 | Desk loads in preview with honest empty/stale states (see test report). |
| Security | 7 | Live hard-locked and statically proven; secrets via env; permission egress now enforced. |

**Overall: not a profitable system.** Engineering readiness is moderate; trading evidence is zero. Two
critical dimensions (alpha, learning) are 0, so no average is reported.

## 7. Verification evidence (exact worktree on base `741c40c8`)

| Gate | Result |
|---|---|
| CI canonical gate, emulated locally (`scripts/run_ci_local.sh`: 12 shards, fresh interpreter per file, 604 files, 19 min) | 603 pass · 1 FAIL `tests/test_sqlite_index_repair.py` (3 cases) — **pre-existing**: fails identically on the untouched base; the fixture's freelist-damage precondition is not reported by SQLite 3.40.1 in this pod |
| Terminal UI (`tsc --noEmit`, `vitest` 181 tests, `vite build`, py_compile set) | PASS |
| Host Migration Gate (`py_compile` + `tests/test_host_install.py --noconftest`, 22 tests) | PASS |
| Product Acceptance (needs a full local stack + Playwright) | UNVERIFIED here |
| Dependency Vulnerability Advisory (`pip-audit`) | UNVERIFIED here |
| GitHub Actions at the final SHA | BLOCKED until the owner pushes the branch |
| Independent UI/API test agent (`test_reports/iteration_1.json`) | Read endpoints 12/12, all workspaces render honest states; found that preview controls were refused (403 `CROSS_SITE_MUTATION`) → fixed by adding the preview origin to `QT_DESK_ORIGINS` in `backend/.env` |

## 8. Running it

- Emergent preview: backend `backend/server.py` (adapter → `api.app`, runtime under `runtime_data/`,
  egress guard on), frontend `yarn start` (Vite on :3000, `/api` → :8001).
- Owner host (unchanged): `bash scripts/run_quantterm_complete.sh` / `scripts/install_quantterm_host.sh`.
  **Behaviour change on the host:** automated NSE/Yahoo collection now stops unless the owner sets
  `QT_SOURCE_ALLOW=nse_web,nse_indices` (only with D2 approval). Rollback: check out `741c40c8` and
  reinstall the host service (`README.md` → rollback is not atomic).
- Local CI emulation: `bash scripts/run_ci_local.sh` (12 shards, fresh interpreter per file).
