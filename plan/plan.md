# QuantTerm: Autonomous Trading Intelligence (Alpha Discovery Release)

QuantTerm becomes a self-improving Indian-market research and paper-trading system: it acquires its own data, searches for after-cost edges, learns from settled outcomes, detects when a strategy stops working, and replaces it.
This release executes all nine priorities end to end, with real-market alpha discovery receiving the deepest work. Live-money execution stays permanently locked.

## Who it's for

A single operator running QuantTerm on a 2015 MacBook Air with external USB storage, who wants useful daily trading decisions and honest evidence about whether any edge exists.

## Core features and experience

**Starting point**
- The Codex branch `codex/discovery-net-top5-20261218` (commit f54703e9) is compared with the current work and its correct parts are integrated selectively. Nothing already completed is rebuilt.
- The reported synthetic results (IC +0.636 predictable, −0.008 random, −0.698 reversed, top-five −1.63% during reversal, slow adaptation, 36-formation cold start, late unlearning) are reproduced independently first. They are engineering observations, never market evidence.

**Economic diagnosis: where the money is lost**
- Each loss is traced to its origin: missing information, weak signals, incorrect ranking, late execution, excessive costs, or unsuitable market conditions. Position sizing, exits and portfolio construction are measured alongside.
- Each origin is quantified in R per trade and in rupees a year on the ₹1 crore account, against a matched baseline. Whatever cannot be attributed is reported as unexplained, not assigned.
- Fixes are made in order of measured economic impact, and the before-and-after numbers are reported.
- A direct test of whether entries arrive too late and whether earlier executable information improves outcomes.

**Real-market alpha discovery (deepest focus)**
- A bounded automated search over economically distinct mechanisms: momentum and reversal, early breakouts and accumulation, relative strength and sector rotation, delivery and price-volume divergence, volatility contraction and expansion, overnight and intraday effects, opening-range and VWAP behaviour, event reactions, derivatives positioning, institutional participation, breadth and liquidity shocks, residual momentum, conditional interactions, and alternative entries, exits and holding periods.
- Search methods include automated hypothesis generation, formula search, genetic search and parameter optimisation, each with a fixed budget. Distinct mechanisms are preferred over many small parameter variants.
- Every search counts its trials and corrects for multiple testing. Every result is after realistic Indian costs and uses point-in-time data including delisted names where they are held.
- A discovery becomes a registered lead, then an exploration or shadow strategy. It becomes VALIDATED only by passing a pre-registered forward test.

**Prediction and profitability engine**
- Separate predictions for fill probability, probability of profit, target-before-stop, expected return after costs, expected downside, holding duration, net expectancy in rupees and R, and uncertainty.
- Simple statistical baselines are compared with regularised regression, tree ensembles, boosting, ranking models and online learners. A more complex model is adopted only when it shows a clear out-of-sample improvement.
- Chronological calibration, purged walk-forward testing with embargoes, and reporting of Brier score, log loss, ranking IC, top-five uplift, turnover, drawdown, profit factor, expectancy and capital efficiency.
- Every improvement is compared with equal weight, random selection, simple momentum and the current production ranking.

**Autonomous data acquisition**
- An inventory of all data already held, and a published data sufficiency matrix: what exists, what is missing, which hypotheses need it, where it can legally be obtained, its expected research value and whether acquiring it is worthwhile.
- Gap detection, incremental fetching, retries, deduplication, reconciliation between sources, lineage, point-in-time timestamps and corruption repair.
- Historical backfills from Upstox (free) and DalalOS (up to 5,000 additional credits). Zerodha is used read-only when a session exists.
- Targets: daily and intraday prices, delivery, delisted names, corporate actions, sector and index history, F&O open interest and participant positioning, India VIX, institutional flows, bulk and block deals, announcements, crude and USDINR.
- Research blocked on a dataset is released automatically when that dataset arrives and passes its validation gate.

**Shared credit ledger and private transfer**
- One credit ledger shared by the cloud workspace and the Mac. It records every request, its cost and a fingerprint of what came back. It holds no market data.
- Before any purchase, the ledger is checked for an existing copy of the same request and for the remaining monthly budget. An existing copy is restored, never bought again.
- Purchased data is preserved in an encrypted private copy and moved between the two machines by a resumable transfer that verifies every piece.
- Lost data is never repurchased automatically. The system first looks for a copy on the other machine and in the private copy; if none exists it stops and reports.

**Autonomous resource allocation**
- One allocator decides which hypothesis, dataset and experiment receives compute, time and credits, ranked by expected information value per unit of cost.
- The ranking uses scientific memory: how often similar ideas failed, how distinct the idea is, whether its data is ready, and how large the economic effect could be.
- Idea families that keep failing lose priority, and equivalent failed experiments are blocked.

**Native adaptive intelligence**
- Fast and slow learners, rolling and expanding windows, recency weighting, regime-specific models, and Champion/Challenger competition with automatic selection.
- Detection of regime change, drift, signal decay, calibration deterioration, crowding, abnormal volatility and liquidity, and harmful learning.
- For each strategy the system decides to trust, reduce, suspend, forget, replace or relearn, and records why.
- The adaptive learner controls the exploration lane only. A non-adaptive benchmark runs in parallel on the same inputs.
- **Rollback is a graded, evidence-based decision, not a fixed trade count.** It weighs statistical uncertainty, counts independent trading days rather than individual trades, requires the shortfall to be economically meaningful, and is judged within the current market regime. Weak evidence reduces the learner's influence; conclusive evidence rolls it back.
- **Immediate safety stops are kept** and need no statistics: a data-integrity failure, an invalid model output, any risk-limit breach, or an abnormal drawdown against the benchmark returns control to the non-adaptive ranking at once.
- Cold start is solved by training on admissible history. Frozen prospective protocols and reserved holdouts are not touched.
- No external AI model runs inside QuantTerm.

**Adaptation measurement**
- Settled outcomes are fed back in date order throughout every simulation, across gradual, sudden and recurring regime changes. The earlier experiment that withheld feedback for 90 sessions is reproduced alongside for comparison.
- Adaptation is reported on several measures together, each against the non-adaptive benchmark: detection delay, rolling ranking improvement, cumulative regret, transition loss, false alarms on unchanged and random markets, and recovery time. The ten-session measure is kept as one of them, never used alone.

**Scientific memory**
- Discover, pre-register, test, reject, remember, improve, retest on fresh evidence.
- Memory covers winners, losers, rejected opportunities, missed winners, avoided losses, late entries, premature exits, false breakouts and failed hypotheses, with mechanism, evidence quality, failure cause, regime and data requirements.
- An equivalent failed experiment cannot be re-run without genuinely new evidence.
- Learning ON versus OFF is compared continuously.

**Permanent synthetic market laboratory**
- An artificial market simulator feeding the real QuantTerm pipeline, fully isolated from real evidence.
- Scenarios: bull, bear, sideways, random walk, crashes, gaps, manipulation, fake breakouts, disappearing signals, sudden reversals, volatility shocks, liquidity failures and correlated losses, with planted signals of varying strength and duration.
- Fault injection: missing data, stale quotes, network failure, expired broker session, delayed outcomes, storage disconnection, duplicate orders and process crashes.
- Independent seeds and unseen evaluation scenarios, measured before and after each fix.

**Intelligence scorecard**
- A permanent dashboard tracking, over time: prediction accuracy, calibration, top-five uplift, net expectancy, adaptation delay, false discoveries, drawdown, learning contribution and data quality.
- Forward paper evidence, historical replay and synthetic results are shown in separate sections and never combined. The history persists across restarts.

**External knowledge**
- The cumulative study of at least 100 repositories and the relevant academic research is completed in this build. Earlier verified research is counted, not repeated.
- A register records, for every source, the mechanism, the licence, and whether it was adopted or rejected and why. Qlib, LEAN, Freqtrade, FinRL, Alphalens, vectorbt, River, LightGBM, CatBoost and XGBoost come first.
- Every adopted mechanism is re-tested independently on QuantTerm's own data before use.

**Daily terminal**
- By 09:00 IST: readiness, market outlook, regime, sector strength and up to five candidates, in intraday, swing and positional views.
- Each candidate shows symbol, strategy, direction, entry, target, stop, quantity, capital, rupee risk, probability, expectancy, holding period, rationale, invalidation and evidence quality. Where evidence is insufficient, the transparent exploration ranking is used and no probability is shown.
- Lanes stay separate: VALIDATED, EXPLORATION (at most eight paper trades a day) and SHADOW. The five decision states are unchanged.
- New panels: what was learned yesterday, what stopped working, how today's decisions changed, adaptive versus non-adaptive results, the data sufficiency matrix and the intelligence scorecard.
- Automatic paper entries, monitoring, exits, settlement, reconciliation, learning and once-only Telegram reporting continue.

**Risk and reliability**
- ₹1 crore virtual capital, 1% planned risk per trade, 10% per name, 5% aggregate open risk, and every stricter existing limit.
- F&O caps apply to every options and futures entry at full underlying value: 25% of capital per index and 50% in total. Option Greeks are monitored and displayed for each position and for the book.
- New sector and correlation concentration controls on the equity book.
- Equities central, index F&O secondary, stock F&O analysis only.
- For the Mac: bounded memory, incremental computation, resumable jobs, crash recovery, one-command start, and removal of repeated full ledger rewrites and duplicate scheduling.

**Final acceptance**
- The complete integrated pipeline is demonstrated twice: on a replay of real admissible history covering several market regimes, and on independent synthetic scenarios. Both include continuous learning in date order, realistic execution and recovery from failures.
- The replay report states its limitations: which delisted securities are missing, which datasets were unavailable in each period, and how much that could distort the results.
- The twelve listed proofs are shown: data repair, hidden-signal discovery, rejection of random signals, reversal detection and adaptation, the full paper lifecycle, learning from outcomes, retirement of decaying strategies, recovery from application and storage failures, honest benchmark comparison, working dashboard and reporting, overnight research, and learning that persists across restarts.
- Deliverables: integrated code, the reproducible laboratory, a data coverage report, strategy and model comparison reports, before-and-after intelligence measurements, dashboard screenshots, test results with unresolved failures listed, a branch ready for Save to GitHub, one-command Mac install and verification, backup and rollback, and an exact dependency list.

## User flow

1. **Nothing waits.** All independent work starts at once: Codex integration, the economic diagnosis, free Upstox backfills, alpha search on held data, the adaptive learner, the synthetic laboratory, the research register, risk controls, the scorecard and the desk.
2. **Three owner inputs, in any order, unlock the paid and private steps only:**
   - the DalalOS key, added in the secure card;
   - the Mac's existing request ledgers, exported with the command below and uploaded here;
   - a sign-in to the private Google Drive folder, with a transfer passphrase.
3. Paid DalalOS acquisitions begin only when the key and the Mac's ledgers are both present. Private uploads begin only when the Drive folder is connected.
4. Each morning by 09:00 IST, open the desk: readiness, outlook, regime, sectors, top five, and what changed since yesterday.
5. Log in to Zerodha once for the day. Qualifying exploration trades are paper traded automatically.
6. After the close, positions settle and reconcile, outcomes feed learning, and the daily report goes to Telegram.
7. Overnight, data gaps are repaired and research runs on the ideas the allocator ranks highest. Decaying strategies are reduced or retired, with the reason shown the next morning.
8. Save the release to GitHub, install it on the Mac with one command, and run the import command to bring the purchased data and the shared ledger across.

**Mac command to export the request ledgers.** Paste into Terminal on the Mac. It needs no key and never opens the stored market data. It has not been run yet.
- **Fields.** It copies only nine named fields per request, each checked for its expected shape: time, route, parameters, status, size, fingerprint, credits, how the credits were counted, and the credits header. Every other field is dropped and only its name is listed.
- **Parameters.** A parameter's value leaves the Mac only if its name is on an explicit list taken from DalalOS's published specification and the value is plain. Any other parameter is withheld and only its name is recorded.
- **Sensitive names.** Any field or parameter whose name suggests a credential is dropped and counted; neither its name nor its value is copied.
- **Credits.** They are kept on every request, so the monthly total stays complete even where a route or parameter is withheld.
- **Final check.** If any line still looks like a credential after cleaning, the export stops and writes nothing.
- **Result.** It prints what was withheld and leaves one small file on the Desktop to upload here.

```bash
python3 - <<'EOF'
import glob, io, json, os, re, tarfile, time

ROOT = os.environ.get("QT_DALALOS_LEDGER_ROOT", "/Users/apple/QuantTermResearch")
OUT = os.path.expanduser("~/Desktop/dalalos_request_ledgers.tar.gz")

# Parameter names whose values may leave this Mac: DalalOS's published spec, plus two that QuantTerm's collector sends.
SAFE_PARAMS = set("""
adjusted days limit from to fields format page_chars id status name category symbol symbols series sector kind
subject timeline from_date to_date limit_per_name include_peers include_document_coverage min_weight
only_latest_results sort_by order metric metrics direction market result_type query family role genuine_only
include_undated detail snapshot_id ttm_revision statements only_failing_condition define screen scope for
document_type from_fy to_fy include_condition_counts include_column_scales growth_caution recent min max
""".split())
KNOWN_FIELDS = {"at", "path", "params", "status", "bytes", "sha256", "credits", "credits_basis", "headers"}
BASES = {"header", "meta", "worst_case", "no_response", "unknown"}
CREDIT_HEADER = "X-Dalalos-Credits-Charged"

SENSITIVE_NAME = re.compile(r"key|token|secret|auth|passw|bearer|cookie|session|signature|credential", re.I)
SECRET_WORD = re.compile(r"\bisk_|\bsk-|bearer|authorization|api[_-]?key|password|secret", re.I)
RUN = re.compile(r"[A-Za-z0-9_]{24,}")
LONG = re.compile(r"[A-Za-z0-9_\-]{40,}")
NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_\-]{0,39}")
VALUE = re.compile(r"[A-Za-z0-9 _.,:;&|/+\-<>=()%*!']{0,2000}")
PATH = re.compile(r"/[A-Za-z0-9_.\-/&%]{0,199}")
TIME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})?")
SHA = re.compile(r"[0-9a-f]{64}")
NUM = re.compile(r"\d{1,6}(\.\d+)?")
LEDGER = re.compile(r"dalalos-[A-Za-z0-9_.\-]{1,60}")


def looks_secret(text):
    if SECRET_WORD.search(text) or LONG.search(text):
        return True
    return any(re.search(r"\d", run) for run in RUN.findall(text))


def printable(name):
    return bool(NAME.fullmatch(name)) and not looks_secret(name)


def whole(v):
    return isinstance(v, int) and not isinstance(v, bool)


def plain(v):
    if v is None or isinstance(v, bool):
        return True
    if isinstance(v, (int, float)):
        return v == v and abs(v) < 1e15
    return isinstance(v, str) and bool(VALUE.fullmatch(v)) and not looks_secret(v)


def clean(row, seen):
    out = {"at": None, "path": None, "params": {}, "status": None, "bytes": None, "sha256": None,
           "credits": None, "credits_basis": None, "headers": {}, "withheld": []}
    for k in row:
        if k in KNOWN_FIELDS:
            continue
        if SENSITIVE_NAME.search(k):
            seen["sensitive"] += 1
        else:
            seen["fields"].add(k if printable(k) else "<other>")
    v = row.get("at")
    if isinstance(v, str) and TIME.fullmatch(v):
        out["at"] = v
    v = row.get("path")
    if isinstance(v, str) and PATH.fullmatch(v) and not looks_secret(v):
        out["path"] = v
    elif v is not None:
        out["withheld"].append("path")
    v = row.get("status")
    if whole(v) and -1 <= v <= 599:
        out["status"] = v
    v = row.get("bytes")
    if whole(v) and 0 <= v < 10 ** 12:
        out["bytes"] = v
    v = row.get("sha256")
    if isinstance(v, str) and SHA.fullmatch(v):
        out["sha256"] = v
    v = row.get("credits")
    if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v < 10 ** 6:
        out["credits"] = v
    v = row.get("credits_basis")
    if isinstance(v, str) and v in BASES:
        out["credits_basis"] = v
    v = row.get("headers")
    if isinstance(v, dict):
        for k, charge in v.items():
            if k.lower() == CREDIT_HEADER.lower() and NUM.fullmatch(str(charge).strip()):
                out["headers"] = {CREDIT_HEADER: str(charge).strip()}
            elif SENSITIVE_NAME.search(k):
                seen["sensitive"] += 1
    v = row.get("params")
    if isinstance(v, dict):
        for k, value in v.items():
            if SENSITIVE_NAME.search(k):
                seen["sensitive"] += 1
                out["withheld"].append("param:<sensitive>")
            elif k in SAFE_PARAMS and plain(value):
                out["params"][k] = value
            else:
                label = k if printable(k) else "<other>"
                out["withheld"].append("param:" + label)
                seen["params"].add(label)
    elif v is not None:
        out["withheld"].append("params")
    return out


def checked_line(row):
    text = json.dumps(row, sort_keys=True)
    probe = text.replace(row["sha256"], "") if row["sha256"] else text
    return None if looks_secret(probe) else text


seen = {"fields": set(), "params": set(), "sensitive": 0}
files = sorted(glob.glob(os.path.join(ROOT, "dalalos-*", "requests.jsonl")))
if not files:
    raise SystemExit("No request ledgers found under %s. Nothing exported." % ROOT)
members, skipped = [], 0
manifest = {"format": "quantterm-dalalos-ledger-export/2",
            "exported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "ledgers": {}}
for p in files:
    folder = os.path.dirname(p)
    name = os.path.basename(folder)
    if not LEDGER.fullmatch(name) or SECRET_WORD.search(name) or os.path.islink(folder) or os.path.islink(p):
        skipped += 1
        continue
    lines, months = [], {}
    stats = {"rows": 0, "unreadable_lines": 0, "rows_with_withheld_parts": 0}
    with open(p, encoding="utf-8", errors="replace") as fh:
        for number, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw) if len(raw) < 1000000 else None
            except ValueError:
                row = None
            if not isinstance(row, dict):
                stats["unreadable_lines"] += 1
                continue
            safe = clean(row, seen)
            text = checked_line(safe)
            if text is None:
                raise SystemExit("STOPPED: %s line %d still looked sensitive after cleaning. Nothing was written."
                                 % (name, number))
            lines.append(text)
            stats["rows"] += 1
            stats["rows_with_withheld_parts"] += bool(safe["withheld"])
            charged = safe["headers"].get(CREDIT_HEADER)
            credits = int(float(charged)) if charged is not None else int(safe["credits"] or 0)
            month = safe["at"][:7] if safe["at"] else "unknown"
            months[month] = months.get(month, 0) + credits
    members.append((name + "/requests.jsonl", "\n".join(lines) + "\n"))
    manifest["ledgers"][name] = dict(stats, credits_by_month=months)
    print("%s: %d requests, %d credits, %d with withheld parts, %d unreadable lines"
          % (name, stats["rows"], sum(months.values()), stats["rows_with_withheld_parts"], stats["unreadable_lines"]))
if not members:
    raise SystemExit("No ledger passed the checks. Nothing exported.")
manifest["parameter_values_withheld"] = sorted(seen["params"])
manifest["fields_not_exported"] = sorted(seen["fields"])
manifest["sensitive_named_fields_dropped"] = seen["sensitive"]
manifest["folders_skipped"] = skipped
summary = json.dumps(manifest, indent=1, sort_keys=True) + "\n"
probe = summary
for name in manifest["ledgers"]:
    probe = probe.replace(name, "")
if looks_secret(probe):
    raise SystemExit("STOPPED: the summary looked sensitive. Nothing was written.")
members.append(("MANIFEST.json", summary))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with tarfile.open(OUT, "w:gz") as tar:
    for member, text in members:
        data = text.encode("utf-8")
        info = tarfile.TarInfo(member)
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
print("Parameter values withheld (names only): %s" % (", ".join(manifest["parameter_values_withheld"]) or "none"))
print("Fields not exported (names only): %s" % (", ".join(manifest["fields_not_exported"]) or "none"))
print("Sensitive-named fields dropped: %d. Folders skipped: %d." % (seen["sensitive"], skipped))
print("Exported %d ledger(s) to %s" % (len(members) - 1, OUT))
EOF
```

## UI/UX feel

Professional, simple, light theme, dense but readable. One daily desk with intraday, swing and positional tabs. Colour-coded decision states. Every number carries its evidence quality. Exploration is visibly different from validated. Synthetic and replay results are never shown as observed results.

## Implementation phases

**Phase 1 (built first): the complete loop across all nine priorities, deepest on real-market alpha**
- Integrate the Codex branch and reproduce the reported weaknesses.
- Economic diagnosis of current strategies, and fixes in order of measured impact.
- Data inventory, sufficiency matrix, shared credit ledger, private transfer, and backfills from Upstox, with DalalOS following its authorisations.
- Resource allocator in charge of hypotheses, datasets and experiments.
- Alpha search on real data, with the prediction-model comparison and benchmark reports.
- Adaptive learner with drift detection, the parallel non-adaptive benchmark, graded rollback and immediate safety stops, and adaptation measured with continuous feedback.
- Scientific memory with duplicate-experiment prevention and continuous learning ON versus OFF.
- Synthetic laboratory with fault injection and before-and-after measurements.
- The 100-source research register.
- F&O caps on every entry, Greeks monitoring and concentration controls.
- Intelligence scorecard and the new desk panels.
- Acceptance on the multi-regime historical replay and on synthetic scenarios, the Mac performance fixes, the release package and all achievable tests.

**Phase 2: depth and breadth**
- Wider hypothesis search and further model families on the enlarged data set.
- Additional datasets as their validation gates pass, including intraday and derivatives history where a permitted source serves them.
- Larger synthetic scenario batches and longer historical replays.
- Follow-up fixes for the next-largest causes found by the economic diagnosis.

**Phase 3: qualification and operations**
- Forward shadow and exploration lanes registered for every lead that survives.
- Forward paper evidence, and promotion of any lead that passes into VALIDATED.
- Verification on the physical Mac, remote GitHub checks, and the economic-readiness scorecard.

By the owner's instruction, work continues from Phase 1 into Phase 2 and every achievable Phase 3 task without a new planning round. A persistent checkpoint records progress so unfinished work resumes without repetition.

## Assumptions

- **No promise of profit.** No edge is validated today. This build can produce registered leads with honest after-cost evidence, not a VALIDATED strategy: that needs a forward test. Engineering completion and economic validation are reported separately.
- **Holdouts.** The reserved period (November 2025 to November 2026) and all frozen protocols stay untouched. History already used by earlier studies serves for training and discovery only, with multiple-testing correction, and is never called confirmation.
- **Replay period.** "Beyond October 2025" is read as beyond the single month of October 2025, not later in time, because the following twelve months are the reserved holdout. The replay runs from the earliest date that leaves two years of prior data for training up to October 2025, and reports each market regime separately. Models and leads used in any segment are fitted only on data before it.
- **Replay status.** The replay is a historical simulation and a demonstration of the pipeline. It is not evidence of an edge, because earlier studies already used those years.
- **Replay limitations.** The free price history covers few delisted names, so survivorship bias is expected. The report measures how many are missing and, where the held official archive allows, bounds the effect. Delivery, intraday, bid/ask and derivatives history are absent for periods where no permitted source serves them, and each such gap is listed.
- **Rollback defaults.** Evidence is counted in independent trading days, with at least 20 inside the current regime. A full rollback needs the adaptive lane to trail the benchmark with 95% confidence and by at least 0.10R per trade. A negative but inconclusive result halves the learner's influence instead. The comparison restarts after a detected regime change, and losses the benchmark suffered equally do not count against the learner.
- **Immediate safety stops.** Triggered by a data-integrity failure, an invalid model output, any risk-limit breach, or an adaptive-lane drawdown more than 1% of capital deeper than the benchmark's. Control returns to the non-adaptive ranking until the graded rule clears it.
- **Adaptation measures.** Regret is measured against the best fixed choice in hindsight and against a learner that is told the regime. False alarms are counted per 100 sessions on unchanged and random markets. Feedback reaches the learner only when each trade's holding period ends, as it would in live use.
- **Adaptive authority.** It never raises size above existing limits, never labels anything VALIDATED and never touches frozen prospective lanes.
- **No cloud purchase before the Mac's ledgers arrive.** The cloud workspace makes no DalalOS purchase until the Mac's existing request ledgers have been imported. Everything else proceeds meanwhile.
- **Budget order.** The Mac's forward-collection budget for the month is reserved first. The cloud spends at most 5,000 credits in total, inside the existing 17,000 monthly cap.
- **Repurchase.** Buying again something the ledger shows as already bought always needs the owner's confirmation.
- **Transfer route.** The owner's private Google Drive folder, connected by a sign-in card with no key. The bundle is encrypted with a passphrase the owner sets. Connecting the folder authorises automatic uploads to it after each acquisition batch; nothing is uploaded before that. If Drive is never connected, the bundle is offered as a resumable download from this workspace instead.
- **What travels.** Purchased data always travels by transfer. Free Upstox data may be re-fetched on the Mac at no cost. No raw market data goes to GitHub.
- **Ledger export.** The Mac command assumes the ledgers are in the usual research folder; a different location is given through `QT_DALALOS_LEDGER_ROOT`.
- **DalalOS datasets.** Those that failed their earlier validation gates (historical fundamentals, corporate actions, identity history, results clocks, price-band hits) are not used. Datasets waiting on reference files only the owner can download stay quarantined.
- **Other sources.** Automated collection from NSE stays barred. No new paid service is introduced.
- **Data that may remain unavailable.** Historical bid/ask and depth, historical option chains with IV and Greeks, global market series, and survivorship-complete historical fundamentals are acquired only if a permitted source serves them. Otherwise they are collected forward only or marked unavailable with the reason.
- **Intraday storage.** Bounded for the USB disk: finer bars for indices and F&O underlyings, coarser bars for the liquid universe, with a default 15 GB cap.
- **Improvement targets.** Synthetic targets are set before the fixes and reported whether met or not.
- **Research register depth.** Every source gets an entry with its mechanism, licence and verdict. In-depth study and independent re-testing are reserved for sources whose mechanisms are candidates for adoption. Code is reused only where the licence allows; otherwise the idea is re-implemented.
- **Allocator budgets.** Compute and time stay inside the existing resource limits on the Mac; credits follow the shared ledger.
- **Scorecard at the start.** Forward-evidence measures stay empty until paper trades settle with a Zerodha session. Replay and synthetic measures fill first.
- **New software libraries.** Methods already installed are used first. A heavier library is added only if it clearly beats them out of sample and installs on the 2015 MacBook Air.
- **Concentration controls.** Defaults: at most 25% of capital and 2% open risk per sector, and a new position is refused when it is highly correlated with an open one and their combined risk would exceed 1.5%.
- **Greeks.** Monitored and displayed with warnings. They add no automatic action beyond the existing exits and caps.
- **F&O sizing effect.** Counting options at full underlying value allows roughly one option lot per index. This is accepted.
- **Simulation scale.** Synthetic scenarios run in bounded batches sized to finish on available resources; the count run is reported.
- **Ledger persistence.** Repeated full rewrites are replaced only where crash safety is preserved, and disk writes are measured before and after.
- **Phase 3 limits.** Verification on the physical Mac, remote GitHub checks and forward paper evidence cannot be completed from the cloud workspace. They are prepared here and reported as pending.
- **Unchanged.** Live-money lock, credentials, licensed data, ₹1 crore capital, existing risk limits, the eight-trade exploration cap and the Telegram setup.
