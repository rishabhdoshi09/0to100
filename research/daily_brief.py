"""Owner daily brief: one read-only report per session across the research programme (owner directive, 14 Dec 2026).

The owner asked for a daily report of:
1. stocks selected and the reasons;
2. experimental trades taken;
3. opportunities rejected and missed;
4. net returns after costs;
5. benchmark-relative performance;
6. newly discovered hypotheses;
7. what QuantTerm learned and how it adapted.

Items 1-5 are already measured by the v5 prospective ledger's own daily report
(``research.prospective.shadow_research_v5 daily-report``). Items 6-7 live in native discovery: the experiment
registry, the mechanism posterior (``mechanisms.json``), the LORD++ stream (``lord.json``) and Scientific Memory.
Nothing combined them. This module composes those RECORDED outputs into one brief and computes only differences
against the previous brief (what is new, what changed).

Rules, in the spirit of ``product/daily_operating_report.py``:
- Read-only. Ledger roots are never written; SQLite databases are opened in read-only mode and never created
  (the registry's own helpers create the database when it is missing).
- Every section says whether it is available. A missing input is UNAVAILABLE with the reason, never a zero,
  a neutral default or yesterday's numbers presented as today's.
- No market truth is computed here. Numbers are repeated from the files that recorded them. The one comparison
  made here (a name the AVOID overlay dropped vs the names added instead) uses recorded 10-session outcomes and
  shows unknown outcomes as unknown, never imputed.
- Lanes are separate experimental books and are never summed or pooled.
- No authority: the brief changes no status, creates no BUY, touches no capital or limit. It is interim,
  operational and never statistical confirmation. It contains stock names, so it stays on the host.
- No LLM (P6): mathematics and file reads only.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "research.daily-brief/1"
UNAVAILABLE = "UNAVAILABLE"
V5_REPORT_SCHEMA = "research.prospective.shadow-research/5/daily-report"
DISCOVERY_PROGRAMMES = ("native-screen-v1", "native-search-v1")
LABEL = ("OPERATIONAL INTERIM BRIEF - experimental shadow research and native discovery. Not statistical "
         "confirmation and not a recommendation. No authority: it creates no BUY and changes no status, capital or "
         "limit. Lane statuses change only at their registered checkpoints; discovery leads need a pre-registered "
         "confirmation on unseen data.")
NOT_COVERED = (
    "v3 and v4 shadow research ledgers (they have no daily report; their verdicts come from their own evaluate)",
    "the deployed desk's paper engines (see product/daily_operating_report.py on the desk)",
)
#: a fill state that is not a refusal: the position is waiting for its entry or its confirmation
_WAITING = {"FILLED", "PENDING_ENTRY", "AWAITING_CONFIRMATION"}


# ------------------------------------------------------------------- inputs --
def _read_json(path: Path):
    """(object, None) or (None, reason). Never raises for a missing or unreadable file."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8")), None
    except FileNotFoundError:
        return None, f"{path} not found"
    except (OSError, ValueError) as exc:
        return None, f"{path} unreadable ({type(exc).__name__})"


def _mtime(path: Path) -> str | None:
    try:
        return datetime.fromtimestamp(Path(path).stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
    except OSError:
        return None


def _ro_rows(db_path, sql: str):
    """Rows of a read-only query, or (None, reason). The database is never created or modified."""
    if db_path is None:
        return None, "not given"
    p = Path(db_path)
    if not p.is_file():
        return None, f"{p} not found"
    try:
        conn = sqlite3.connect(p.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)
    except sqlite3.Error as exc:
        return None, f"{p} could not be opened read-only ({type(exc).__name__})"
    try:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql).fetchall()], None
    except sqlite3.Error as exc:
        return None, f"{p} could not be read ({type(exc).__name__}: {exc})"
    finally:
        conn.close()


def _unavailable(reason: str) -> dict:
    return {"available": False, "status": UNAVAILABLE, "reason": reason}


def _v5_report(v5_root, as_of: str | None):
    """The v5 ledger's own daily report for ``as_of`` (default: its latest), or (None, reason)."""
    if v5_root is None:
        return None, "no v5 ledger root given"
    rdir = Path(v5_root) / "reports"
    dates = sorted(p.stem for p in rdir.glob("*.json")) if rdir.is_dir() else []
    if not dates:
        return None, (f"no v5 daily report in {rdir} (v5 not activated yet, or its first report is not written)")
    want = as_of or dates[-1]
    if want not in dates:
        older = [d for d in dates if d < want]
        return None, (f"no v5 daily report for {want}" +
                      (f"; the latest earlier one is {older[-1]} and is not shown as today's" if older else ""))
    rep, err = _read_json(rdir / f"{want}.json")
    if rep is None:
        return None, err
    if rep.get("schema") != V5_REPORT_SCHEMA:
        return None, f"unexpected v5 report schema {rep.get('schema')!r}"
    if rep.get("status") == "NOT_REGISTERED" or not isinstance(rep.get("lanes"), dict):
        return None, rep.get("note") or "the v5 ledger is not registered yet"
    return rep, None


def previous_briefs(out_root, as_of: str) -> list[dict]:
    """Briefs written for sessions before ``as_of`` (the brief's own output), newest first."""
    bdir = Path(out_root) / "briefs"
    out = []
    for p in sorted(bdir.glob("*.json"), reverse=True) if bdir.is_dir() else []:
        if p.stem < as_of:
            prev, _ = _read_json(p)
            if isinstance(prev, dict) and prev.get("schema") == SCHEMA and prev.get("as_of") == p.stem:
                out.append(prev)
    return out


def _prev_part(prevs: list[dict], section: str, part: str | None = None) -> dict:
    """The newest earlier state of a section (or one part of it) that was AVAILABLE, with ``_as_of`` set, else {}.
    Comparing with the last day the input could be read keeps a one-day outage from relabelling old items new."""
    for b in prevs:
        sec = (b.get("sections") or {}).get(section) or {}
        got = (sec.get(part) or {}) if part else sec
        if isinstance(got, dict) and got.get("available"):
            return {**got, "_as_of": b.get("as_of")}
    return {}


# ----------------------------------------------------------- sections 1-5 --
def selected(rep: dict) -> dict:
    lanes = {}
    for lid, L in rep["lanes"].items():
        t = L.get("today") or {}
        e = {"role": L.get("role"), "primitive": L.get("primitive"), "session": t.get("session"),
             "prediction": t.get("prediction"), "eligible": t.get("eligible"), "scored": t.get("scored"),
             "enter_at": t.get("enter_at")}
        if t.get("picks"):
            e["picks"] = [{k: p.get(k) for k in ("symbol", "rank", "of", "value", "momentum_percentile", "reason")}
                          for p in t["picks"]]
        else:
            e["reason"] = t.get("reason") or "no prediction for this session in the v5 report"
        e["benchmark_B1_mom_12_1"] = [b.get("symbol") for b in t.get("benchmark_B1_mom_12_1") or []]
        if t.get("benchmark_note"):
            e["benchmark_note"] = t["benchmark_note"]
        if t.get("overlay"):
            e["overlay_book"] = list(t["overlay"].get("book") or [])
            e["overlay_rule"] = t["overlay"].get("rule")
        lanes[lid] = e
    return {"available": True, "source": "v5 daily report", "lanes": lanes}


def experimental_trades(rep: dict, prevs: list[dict]) -> dict:
    prior = _prev_part(prevs, "experimental_trades")
    seen = prior.get("completed_seen") or {}
    lanes, completed_seen = {}, {}
    for lid, L in rep["lanes"].items():
        o = L.get("open_formation")
        open_f = None
        if o:
            open_f = {"formed": o.get("formed"), "entry_session": o.get("entry_session"),
                      "sessions_held": o.get("sessions_held"), "of": o.get("of"), "marked_at": o.get("marked_at"),
                      "unrealised_gross_pct": o.get("unrealised_gross_pct"), "note": o.get("note"),
                      "positions": [{k: p.get(k) for k in ("symbol", "isin", "entry_session", "simulated_entry_price",
                                                           "fill", "mark_gross_to_date")}
                                    for p in o.get("positions") or []]}
        done = []
        before = set(seen.get(lid) or [])
        for f in L.get("completed_formations") or []:
            done.append({"formed": f.get("formed"), "window": f.get("window"),
                         "new_since_previous_brief": (f.get("formed") not in before) if prior else None,
                         "scored_in_evaluation": f.get("scored_in_evaluation"),
                         "book_net_pct": f.get("book_net_pct"), "book_net_rupees": f.get("book_net_rupees"),
                         "positions": [{k: p.get(k) for k in ("symbol", "isin", "simulated_entry_price", "fill",
                                                              "exit_status", "gross", "net_rupees")}
                                       for p in f.get("positions") or []]})
        completed_seen[lid] = sorted(f["formed"] for f in done if f["formed"])
        lanes[lid] = {"open_formation": open_f, "completed_formations": done}
    return {"available": True, "source": "v5 daily report", "lanes": lanes, "completed_seen": completed_seen,
            "compared_with": prior.get("_as_of")}


def _outcome_gross(collector_root: Path, session: str, horizon: int = 10):
    """isin -> recorded gross (None when the name has no usable outcome), or (None, reason)."""
    res, err = _read_json(collector_root / "outcomes" / session / f"h{horizon:02d}.json")
    if res is None:
        return None, err
    return {r["isin"]: (r.get("gross") if r.get("status") == "OK" else None) for r in res.get("rows") or []}, None


def _symbols(collector_root: Path, session: str) -> dict:
    fr, _ = _read_json(collector_root / "freezes" / f"{session}.json")
    return {r["isin"]: r.get("symbol") or r["isin"] for r in (fr or {}).get("rows") or []}


def resolved_exclusions(rep: dict, v5_root, collector_root) -> dict:
    """For each completed formation of an AVOID lane: the momentum names the overlay dropped, against the names
    added instead, on their RECORDED 10-session outcomes. Unknown stays unknown (no worst-gross imputation)."""
    if collector_root is None:
        return _unavailable("no collector root given: recorded outcomes cannot be read")
    croot, oroot = Path(collector_root), Path(v5_root)
    lanes = {}
    for lid, L in rep["lanes"].items():
        if L.get("role") != "AVOID":
            continue
        rows = []
        for f in L.get("completed_formations") or []:
            s = f.get("formed")
            pred, err = _read_json(oroot / "predictions" / f"{s}.json")
            if pred is None:
                rows.append({"formed": s, "status": UNAVAILABLE, "reason": err})
                continue
            m = (pred.get("lanes") or {}).get(lid) or {}
            b1, ov = list(pred.get("baseline_book_B1") or []), list(m.get("overlay_book") or [])
            dropped, added = [i for i in b1 if i not in ov], [i for i in ov if i not in b1]
            gross, gerr = _outcome_gross(croot, s)
            if gross is None:
                rows.append({"formed": s, "status": UNAVAILABLE, "reason": gerr})
                continue
            sym = _symbols(croot, s)
            known_added = [gross.get(i) for i in added if gross.get(i) is not None]
            repl = (sum(known_added) / len(known_added)) if known_added and len(known_added) == len(added) else None
            names = []
            for i in dropped:
                g = gross.get(i)
                verdict = ("UNKNOWN" if g is None or repl is None else
                           "DROPPED_NAME_DID_BETTER" if g > repl else "EXCLUSION_HELPED")
                names.append({"symbol": sym.get(i, i), "isin": i, "gross": g, "verdict": verdict})
            rows.append({"formed": s, "status": "RESOLVED", "dropped": names,
                         "added_instead": [{"symbol": sym.get(i, i), "isin": i, "gross": gross.get(i)} for i in added],
                         "replacement_mean_gross": repl})
        tally = {"DROPPED_NAME_DID_BETTER": 0, "EXCLUSION_HELPED": 0, "UNKNOWN": 0}
        for r in rows:
            for n in r.get("dropped") or []:
                tally[n["verdict"]] += 1
        lanes[lid] = {"formations": rows, "tally": tally}
    return {"available": True, "source": "v5 predictions + collector outcomes (h10)", "lanes": lanes,
            "note": "gross 10-session outcomes as recorded; a single formation is anecdote, not evidence"}


def rejected_and_missed(rep: dict, v5_root, collector_root, prevs: list[dict]) -> dict:
    prior = _prev_part(prevs, "experimental_trades")
    seen = prior.get("completed_seen") or {}
    not_predicting, not_filled, filtered = [], [], []
    for lid, L in rep["lanes"].items():
        t = L.get("today") or {}
        if t and t.get("prediction") != "PREDICTED":
            not_predicting.append({"lane": lid, "session": t.get("session"), "status": t.get("prediction"),
                                   "reason": t.get("reason")})
        o = L.get("open_formation") or {}
        for p in o.get("positions") or []:
            if p.get("fill") not in _WAITING:
                not_filled.append({"lane": lid, "formed": o.get("formed"), "symbol": p.get("symbol"),
                                   "status": p.get("fill"), "reason": "no simulated fill at the entry open",
                                   "new_since_previous_brief": True})
        for f in L.get("completed_formations") or []:
            for p in f.get("positions") or []:
                if p.get("refusal"):
                    not_filled.append({"lane": lid, "formed": f.get("formed"), "symbol": p.get("symbol"),
                                       "status": p.get("exit_status"), "reason": p["refusal"],
                                       "new_since_previous_brief": (f.get("formed") not in set(seen.get(lid) or []))
                                       if prior else None})
        ov = t.get("overlay")
        if ov:
            filtered.append({"lane": lid, "session": t.get("session"), "rule": ov.get("rule"),
                             "dropped_from_momentum": [{k: d.get(k) for k in ("symbol", "value", "reason")}
                                                       for d in ov.get("dropped_from_momentum") or []],
                             "added_instead": list(ov.get("added_instead") or [])})
    return {"available": True, "source": "v5 daily report", "lanes_not_predicting": not_predicting,
            "not_filled_or_refused": not_filled, "filtered_today": filtered,
            "resolved_exclusions": resolved_exclusions(rep, v5_root, collector_root)}


def net_returns(rep: dict) -> dict:
    lanes = {}
    for lid, L in rep["lanes"].items():
        P = L.get("portfolio") or {}
        curves = P.get("curves") or {}
        if not P.get("scored_formations"):
            # the v5 report writes Rs 0.00 for a lane with no scored formation; that is no result, not a zero result
            lanes[lid] = {"scored_formations": P.get("scored_formations"), "skipped": P.get("skipped"),
                          "status": "NO_SCORED_FORMATION", "realised_net_rupees": None, "B1_realised_net_rupees": None,
                          "cumulative_net": None, "max_drawdown": None,
                          "capital_per_formation_rupees": P.get("capital_per_formation_rupees")}
            continue
        lanes[lid] = {"scored_formations": P.get("scored_formations"), "skipped": P.get("skipped"),
                      "capital_per_formation_rupees": P.get("capital_per_formation_rupees"),
                      "realised_net_rupees": P.get("realised_net_rupees"),
                      "B1_realised_net_rupees": P.get("B1_realised_net_rupees"),
                      "cumulative_net": (curves.get("book") or {}).get("cumulative_net"),
                      "max_drawdown": (curves.get("book") or {}).get("max_drawdown"),
                      **({"overlay_cumulative_net": curves["overlay"].get("cumulative_net")}
                         if "overlay" in curves else {})}
    return {"available": True, "source": "v5 daily report", "lanes": lanes,
            "note": "net of the registered 45.6 bp round trip; each lane is a separate book and lanes are never summed"}


def benchmark_relative(rep: dict) -> dict:
    lanes = {}
    for lid, L in rep["lanes"].items():
        P = L.get("portfolio") or {}
        done = L.get("completed_formations") or []
        last = done[-1] if done else {}
        o = L.get("open_formation") or {}
        lanes[lid] = {"mean_vs_B1_pct": P.get("mean_vs_B1_pct"), "mean_rank_ic": P.get("mean_rank_ic"),
                      "mean_incremental_ic": P.get("mean_incremental_ic"), "next_checkpoint": P.get("next_checkpoint"),
                      "latest_completed": {k: last.get(k) for k in ("formed", "vs_B1_pct", "vs_basket_pct",
                                                                    "vs_beta_matched_pct", "overlay_vs_B1_pct")}
                      if last else None,
                      "open_unrealised_gross_pct": o.get("unrealised_gross_pct")}
    return {"available": True, "source": "v5 daily report", "lanes": lanes,
            "benchmarks": "B1 = plain 12-1 momentum top 5 (same rule and cost); basket = equal-weight eligible "
                          "names; beta-matched = book minus beta x basket"}


# ----------------------------------------------------------- sections 6-7 --
def discovery_trials(registry_db, discovery_root):
    """Native discovery and confirmation trials: from the registry (authority) when given, else the cycle files.
    Returns (trials, source, reason)."""
    rows, err = _ro_rows(registry_db, "SELECT hypothesis_id, name, registered_at, data_window, status, result, "
                                      "evaluated_at FROM experiments ORDER BY registered_at, hypothesis_id")
    if rows is not None:
        out = []
        for r in rows:
            try:
                w = json.loads(r.get("data_window") or "{}")
                res = json.loads(r.get("result") or "null") or {}
            except ValueError:
                continue
            if w.get("programme") not in DISCOVERY_PROGRAMMES and w.get("stage") != "CONFIRMATORY":
                continue
            out.append({"hypothesis_id": r["hypothesis_id"], "name": r.get("name"),
                        "programme": w.get("programme") or "confirmation", "stage": w.get("stage"),
                        "mechanism": w.get("mechanism"), "primitive": w.get("primitive"), "expr": w.get("expr"),
                        "registered_at": r.get("registered_at"), "status": r.get("status"),
                        "evaluated_at": r.get("evaluated_at"),
                        **{k: res.get(k) for k in ("p_two_sided", "lord_level", "rank_ic_mean", "rank_ic_se",
                                                   "independent_sessions")}})
        return out, "experiment registry (read-only)", None
    if discovery_root is None:
        return None, None, f"registry: {err}; no discovery root given"
    cdir = Path(discovery_root) / "cycles"
    files = sorted(cdir.glob("cycle_*.json")) if cdir.is_dir() else []
    if not files:
        return None, None, f"registry: {err}; no cycle files in {cdir}"
    out = []
    for f in files:
        cyc, _ = _read_json(f)
        for t in (cyc or {}).get("trials") or []:
            out.append({"hypothesis_id": t.get("hypothesis_id"), "name": f"Native screen · {t.get('primitive')}",
                        "programme": (cyc or {}).get("programme"), "stage": "DISCOVERY",
                        "mechanism": t.get("mechanism"), "primitive": t.get("primitive"), "expr": None,
                        "registered_at": None, "status": t.get("status"), "evaluated_at": None,
                        **{k: t.get(k) for k in ("p_two_sided", "lord_level", "rank_ic_mean", "rank_ic_se",
                                                 "independent_sessions")}})
    return out, f"cycle files in {cdir} (registry: {err}; search runs are recorded only in the registry)", None


def new_hypotheses(trials, source: str | None, reason: str | None, prevs: list[dict]) -> dict:
    if trials is None:
        return _unavailable(reason or "no discovery trials could be read")
    prior = _prev_part(prevs, "new_hypotheses")
    known_before = set(prior.get("known_ids") or [])
    baseline = not prior
    new = [t for t in trials if baseline or t["hypothesis_id"] not in known_before]
    counts = {}
    for t in trials:
        counts[t.get("status") or "UNKNOWN"] = counts.get(t.get("status") or "UNKNOWN", 0) + 1
    return {"available": True, "source": source, "baseline": baseline, "compared_with": prior.get("_as_of"),
            "note": ("first brief with discovery data: every recorded trial is listed as the baseline"
                     if baseline else f"trials recorded since the brief of {prior.get('_as_of')}"),
            "new": new, "promising_new": [t["hypothesis_id"] for t in new if t.get("status") == "PROMISING"],
            "counts_by_status": counts, "total": len(trials),
            "known_ids": sorted(t["hypothesis_id"] for t in trials if t.get("hypothesis_id")),
            "authority": "a PROMISING trial is a lead for a pre-registered confirmation, never a strategy or evidence"}


def _posteriors(discovery_root):
    raw, err = _read_json(Path(discovery_root) / "mechanisms.json")
    if raw is None:
        return None, err
    out = {}
    for mid, s in raw.items():
        try:
            a, b = float(s["prior_a"]) + int(s.get("successes", 0)), float(s["prior_b"]) + int(s.get("failures", 0))
        except (KeyError, TypeError, ValueError):
            return None, f"mechanisms.json entry {mid!r} malformed"
        out[mid] = {"mean": round(a / (a + b), 6), "successes": int(s.get("successes", 0)),
                    "failures": int(s.get("failures", 0)), "trials": [t[0] for t in s.get("trials") or []],
                    "outcomes": {t[0]: t[1] for t in s.get("trials") or []}}
    return out, None


def _exploration_plan(discovery_root, trials) -> tuple[list | None, str | None]:
    """The order in which the engine would screen next (value of information), computed by the engine's own plan()
    from the recorded posterior and the completed screens. Read-only: no registry or memory write."""
    try:
        from research.native_discovery import catalogue as CAT
        from research.native_discovery import engine as ENG
        from research.native_discovery.learning import Learner
        pri = CAT.priors(CAT.load())
        learner = Learner(Path(discovery_root) / "mechanisms.json", pri)
        done = {t["primitive"]: t for t in trials or [] if t.get("programme") == ENG.PROGRAMME and t.get("primitive")}
        todo = ENG.plan(learner, pri, done)
    except Exception as exc:                                       # noqa: BLE001 - a broken input is UNAVAILABLE
        return None, f"plan unavailable ({type(exc).__name__}: {exc})"
    out = []
    for p in todo[:5]:
        same = [q for q in ENG.PR.PRIMITIVES if q.mechanism == p.mechanism]
        untested = sum(1 for q in same if q.name not in done) / len(same)
        out.append({"primitive": p.name, "mechanism": p.mechanism,
                    "value_of_information": round(learner.value_of_information(p.mechanism, untested), 6)})
    return out, None


def _decaying(memory_db):
    rows, err = _ro_rows(memory_db, "SELECT belief_id, statement, signal, status, drift_status, notes, "
                                    "last_validated_at FROM beliefs WHERE drift_status='DECAYING' ORDER BY belief_id")
    return rows, err


def learned_and_adapted(rep: dict | None, discovery_root, trials, memory_db, prevs: list[dict]) -> dict:
    def prior(part):
        return _prev_part(prevs, "learned_and_adapted", part)
    adaptations, parts = [], {}
    # mechanism posteriors
    if discovery_root is None:
        parts["mechanisms"] = _unavailable("no discovery root given")
    else:
        post, err = _posteriors(discovery_root)
        if post is None:
            parts["mechanisms"] = _unavailable(err)
        else:
            before = prior("mechanisms").get("posterior") or {}
            changed = {}
            for mid, s in post.items():
                old = before.get(mid)
                new_trials = [t for t in s["trials"] if t not in set((old or {}).get("trials") or [])]
                if old is not None and (new_trials or abs(s["mean"] - old["mean"]) > 1e-12):
                    changed[mid] = {"mean_before": old["mean"], "mean_now": s["mean"],
                                    "new_trials": {t: s["outcomes"][t] for t in new_trials}}
                    adaptations.append(f"{mid}: posterior {old['mean']:.3f} -> {s['mean']:.3f} after "
                                       f"{len(new_trials)} new trial(s) ("
                                       + ", ".join(sorted(set(s['outcomes'][t] for t in new_trials))) + ")")
            parts["mechanisms"] = {
                "available": True, "state_written_at": _mtime(Path(discovery_root) / "mechanisms.json"),
                "posterior": {mid: {k: s[k] for k in ("mean", "successes", "failures", "trials")}
                              for mid, s in post.items()},
                "tested": {mid: s["mean"] for mid, s in sorted(post.items(), key=lambda kv: -kv[1]["mean"])
                           if s["trials"]},
                "changed_since_previous_brief": changed if before else None}
        # online FDR stream
        lord, lerr = _read_json(Path(discovery_root) / "lord.json")
        if lord is None:
            parts["lord"] = _unavailable(lerr)
        else:
            try:
                from research.native_discovery import fdr as FDR
                st = FDR.LordState(**lord)
                parts["lord"] = {"available": True, "tests": st.tests, "rejections": len(st.rejections),
                                 "alpha": st.alpha, "next_level": st.level(),
                                 "state_written_at": _mtime(Path(discovery_root) / "lord.json")}
                old = prior("lord")
                if old and old.get("tests") != st.tests:
                    adaptations.append(f"LORD++ stream: {old.get('tests')} -> {st.tests} counted tests, "
                                       f"{old.get('rejections')} -> {len(st.rejections)} discoveries; next test level "
                                       f"{st.level():.2e}")
            except (TypeError, ValueError) as exc:
                parts["lord"] = _unavailable(f"lord.json malformed ({type(exc).__name__})")
        # what the engine would explore next, and whether that order moved
        plan, perr = _exploration_plan(discovery_root, trials)
        if plan is None:
            parts["next_exploration"] = _unavailable(perr)
        else:
            parts["next_exploration"] = {"available": True, "order": plan,
                                         "basis": "engine.plan: posterior mean x untested share of the mechanism"}
            old = [x["primitive"] for x in prior("next_exploration").get("order") or []]
            now = [x["primitive"] for x in plan]
            if old and old != now:
                adaptations.append("next screening order changed: " + (", ".join(now) or "nothing left") +
                                   " (was " + ", ".join(old) + ")")
    # v5 registered statuses (they move only at checkpoints)
    if rep is None:
        parts["v5_status"] = _unavailable("no v5 daily report for this session")
    else:
        statuses = {lid: L.get("status_registered") for lid, L in rep["lanes"].items()}
        parts["v5_status"] = {"available": True, "statuses": statuses}
        old = prior("v5_status").get("statuses") or {}
        for lid, s in statuses.items():
            if lid in old and old[lid] != s:
                adaptations.append(f"v5 {lid}: registered status {old[lid]} -> {s} (checkpoint decision)")
    # decay recorded in Scientific Memory (P5)
    rows, err = _decaying(memory_db)
    if rows is None:
        parts["decaying_beliefs"] = _unavailable(f"Scientific Memory: {err}")
    else:
        parts["decaying_beliefs"] = {"available": True, "beliefs": rows}
        old = prior("decaying_beliefs")
        before = {b.get("belief_id") for b in old.get("beliefs") or []}
        if old:
            for b in rows:
                if b["belief_id"] not in before:
                    adaptations.append(f"marked DECAYING: {b.get('statement')}")
    if not prevs:
        summary = "first brief: no previous brief to compare against; this one is the baseline"
    elif adaptations:
        summary = f"{len(adaptations)} change(s) since the previous brief ({prevs[0].get('as_of')})"
    else:
        summary = (f"no new trial, posterior change, status change or decay since the previous brief "
                   f"({prevs[0].get('as_of')}), among the inputs that could be read")
    return {"available": any(isinstance(v, dict) and v.get("available") for v in parts.values()),
            "summary": summary, "adaptations": adaptations, **parts}


# ------------------------------------------------------------------ compose --
def compose(*, out_root, as_of: str | None = None, v5_root=None, collector_root=None, discovery_root=None,
            registry_db=None, memory_db=None, now: datetime | None = None) -> dict:
    rep, rep_err = _v5_report(v5_root, as_of)
    as_of = as_of or (rep or {}).get("as_of") or (now or datetime.now(timezone.utc)).date().isoformat()
    prevs = previous_briefs(out_root, as_of)
    trials, tsource, terr = discovery_trials(registry_db, discovery_root)
    if rep is None:
        s15 = {k: _unavailable(rep_err) for k in ("selected", "experimental_trades", "rejected_and_missed",
                                                   "net_returns", "benchmark_relative")}
    else:
        s15 = {"selected": selected(rep), "experimental_trades": experimental_trades(rep, prevs),
               "rejected_and_missed": rejected_and_missed(rep, v5_root, collector_root, prevs),
               "net_returns": net_returns(rep), "benchmark_relative": benchmark_relative(rep)}
    inputs = {"v5_report": {"path": str(Path(v5_root) / "reports") if v5_root else None,
                            "available": rep is not None, "as_of": (rep or {}).get("as_of"),
                            "spec_sha256": (rep or {}).get("spec_sha256"), "reason": rep_err},
              "collector_root": {"path": str(collector_root) if collector_root else None},
              "discovery_root": {"path": str(discovery_root) if discovery_root else None},
              "registry_db": {"path": str(registry_db) if registry_db else None},
              "memory_db": {"path": str(memory_db) if memory_db else None}}
    return {"schema": SCHEMA, "as_of": as_of,
            "generated_at": (now or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
            "label": LABEL, "previous_brief": prevs[0].get("as_of") if prevs else None, "inputs": inputs,
            "sections": {**s15,
                         "new_hypotheses": new_hypotheses(trials, tsource, terr, prevs),
                         "learned_and_adapted": learned_and_adapted(rep, discovery_root, trials, memory_db, prevs)},
            "not_covered": list(NOT_COVERED)}


def _inside(child: Path, parent: Path) -> bool:
    try:
        Path(child).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


def write(brief: dict, out_root, *, protected=()) -> dict:
    """Write briefs/<as_of>.json and .md under ``out_root``. Refuses a location inside a ledger root."""
    bdir = Path(out_root) / "briefs"
    for p in protected:
        if p is not None and (_inside(bdir, Path(p)) or _inside(Path(p), bdir)):
            raise ValueError(f"the brief must live outside the ledger and state roots ({p})")
    from core.atomic_io import atomic_write_text
    bdir.mkdir(parents=True, exist_ok=True)
    j, m = bdir / f"{brief['as_of']}.json", bdir / f"{brief['as_of']}.md"
    atomic_write_text(j, json.dumps(brief, indent=1, sort_keys=True, default=str))
    atomic_write_text(m, render_markdown(brief))
    return {"json": str(j), "markdown": str(m)}


# ----------------------------------------------------------------- markdown --
def _f(x, nd=2, pct=False, scale=1.0, signed=True):
    if x is None:
        return "-"
    v = x * scale
    if pct:
        return f"{v:+.{nd}f}%" if signed else f"{v:.{nd}f}%"
    return f"{v:,.{nd}f}" if isinstance(v, float) else str(v)


def _na(sec: dict) -> list[str]:
    return [f"_{UNAVAILABLE}: {sec.get('reason')}_", ""]


def render_markdown(b: dict) -> str:
    S = b["sections"]
    out = [f"# QuantTerm daily brief, session {b['as_of']}", "", f"> {b['label']}", "",
           f"Generated {b['generated_at']}; previous brief: {b['previous_brief'] or 'none'}.", ""]

    out += ["## 1. Stocks selected and why", ""]
    if not S["selected"]["available"]:
        out += _na(S["selected"])
    else:
        for lid, e in S["selected"]["lanes"].items():
            out.append(f"**{lid}** ({e['role']}, `{e['primitive']}`), session {e['session']}: {e['prediction']}.")
            for p in e.get("picks") or []:
                out.append(f"- {p['symbol']} (rank {p['rank']}/{p['of']}): {p['reason']}")
            if e.get("reason"):
                out.append(f"- nothing selected: {e['reason']}")
            if e.get("overlay_book"):
                out.append(f"- momentum overlay book: {', '.join(e['overlay_book'])}")
            out.append("- plain 12-1 momentum benchmark: " +
                       (", ".join(x for x in e["benchmark_B1_mom_12_1"] if x) or e.get("benchmark_note") or "-"))
            out.append("")

    out += ["## 2. Experimental trades", ""]
    if not S["experimental_trades"]["available"]:
        out += _na(S["experimental_trades"])
    else:
        for lid, e in S["experimental_trades"]["lanes"].items():
            o = e["open_formation"]
            if o:
                out += [f"**{lid}** open formation (formed {o['formed']}, entered {o['entry_session']}, day "
                        f"{o['sessions_held']}/{o['of']}):", "",
                        "| Name | Simulated entry | Fill | Mark (gross) |", "| --- | --- | --- | --- |"]
                out += [f"| {p['symbol']} | {_f(p['simulated_entry_price'])} | {p['fill']} | "
                        f"{_f(p['mark_gross_to_date'], 2, True, 100)} |" for p in o["positions"]]
                out.append("")
            new = [f for f in e["completed_formations"] if f["new_since_previous_brief"] is not False]
            for f in new:
                out.append(f"**{lid}** formation {f['formed']} completed: book net {_f(f['book_net_pct'], 3, True)} "
                           f"(Rs {_f(f['book_net_rupees'])}).")
            if not o and not new:
                out.append(f"**{lid}**: no open formation and no newly completed one.")
            out.append("")

    out += ["## 3. Opportunities rejected and missed", ""]
    R = S["rejected_and_missed"]
    if not R["available"]:
        out += _na(R)
    else:
        for x in R["lanes_not_predicting"]:
            out.append(f"- {x['lane']} predicted nothing ({x['status']}): {x['reason']}")
        older = 0
        for x in R["not_filled_or_refused"]:
            if x.get("new_since_previous_brief") is False:
                older += 1
                continue
            out.append(f"- {x['lane']} {x['symbol']} (formed {x['formed']}): {x['status']}, {x['reason']}")
        if older:
            out.append(f"- {older} earlier refusal(s) already reported (all are listed in the JSON)")
        for x in R["filtered_today"]:
            for d in x["dropped_from_momentum"]:
                out.append(f"- {x['lane']} overlay dropped {d['symbol']}: {d['reason']}")
            if x["added_instead"]:
                out.append(f"- {x['lane']} added instead: {', '.join(x['added_instead'])}")
        RE = R["resolved_exclusions"]
        if not RE["available"]:
            out.append(f"- resolved exclusions: {UNAVAILABLE} ({RE['reason']})")
        else:
            for lid, e in RE["lanes"].items():
                t = e["tally"]
                out.append(f"- {lid} resolved exclusions so far: {t['EXCLUSION_HELPED']} helped, "
                           f"{t['DROPPED_NAME_DID_BETTER']} dropped names did better, {t['UNKNOWN']} unknown")
                for r in e["formations"][-3:]:
                    if r["status"] != "RESOLVED":
                        out.append(f"  - {r['formed']}: {UNAVAILABLE} ({r['reason']})")
                        continue
                    for n in r["dropped"]:
                        out.append(f"  - {r['formed']}: dropped {n['symbol']} {_f(n['gross'], 2, True, 100)} vs "
                                   f"replacements {_f(r['replacement_mean_gross'], 2, True, 100)}: {n['verdict']}")
        if not (R["lanes_not_predicting"] or R["not_filled_or_refused"] or R["filtered_today"]):
            out.append("- nothing rejected, refused or filtered in this session's report")
        out.append("")

    out += ["## 4. Net returns after costs", ""]
    if not S["net_returns"]["available"]:
        out += _na(S["net_returns"])
    else:
        out += ["| Lane | Scored formations | Realised net Rs | Momentum Rs | Cumulative | Max drawdown |",
                "| --- | --- | --- | --- | --- | --- |"]
        for lid, e in S["net_returns"]["lanes"].items():
            if e.get("status") == "NO_SCORED_FORMATION":
                out.append(f"| {lid} | 0 | no scored formation yet | - | - | - |")
                continue
            out.append(f"| {lid} | {e['scored_formations']} | {_f(e['realised_net_rupees'])} | "
                       f"{_f(e['B1_realised_net_rupees'])} | {_f(e['cumulative_net'], 2, True, 100)} | "
                       f"{_f(e['max_drawdown'], 2, True, 100, signed=False)} |")
        out += ["", f"_{S['net_returns']['note']}_", ""]

    out += ["## 5. Benchmark-relative performance", ""]
    if not S["benchmark_relative"]["available"]:
        out += _na(S["benchmark_relative"])
    else:
        out += ["| Lane | Mean vs momentum | Latest vs momentum | vs basket | vs beta-matched | Next checkpoint |",
                "| --- | --- | --- | --- | --- | --- |"]
        for lid, e in S["benchmark_relative"]["lanes"].items():
            last = e["latest_completed"] or {}
            out.append(f"| {lid} | {_f(e['mean_vs_B1_pct'], 3, True)} | {_f(last.get('vs_B1_pct'), 3, True)} | "
                       f"{_f(last.get('vs_basket_pct'), 3, True)} | {_f(last.get('vs_beta_matched_pct'), 3, True)} | "
                       f"{e['next_checkpoint']} |")
        out += ["", f"_{S['benchmark_relative']['benchmarks']}_", ""]

    out += ["## 6. Newly discovered hypotheses", ""]
    H = S["new_hypotheses"]
    if not H["available"]:
        out += _na(H)
    else:
        out.append(f"{H['note']} (source: {H['source']}). {H['total']} recorded trials: "
                   + ", ".join(f"{k} {v}" for k, v in sorted(H["counts_by_status"].items())) + ".")
        for t in H["new"]:
            what = t.get("primitive") or t.get("expr") or t.get("name")
            out.append(f"- {t['status']}: {what} ({t.get('mechanism') or t['programme']}), p "
                       f"{_f(t.get('p_two_sided'), 4)}, LORD level {_f(t.get('lord_level'), 6)}, mean rank IC "
                       f"{_f(t.get('rank_ic_mean'), 4)}")
        if not H["new"]:
            out.append("- no new trial since the previous brief")
        out += ["", f"_{H['authority']}_", ""]

    out += ["## 7. What QuantTerm learned and how it adapted", ""]
    A = S["learned_and_adapted"]
    out.append(A["summary"] + ".")
    out += [f"- {a}" for a in A["adaptations"]]
    m = A.get("mechanisms") or {}
    if m.get("available") and m.get("tested"):
        out.append("- tested mechanisms, posterior mean: " +
                   ", ".join(f"{k} {v:.3f}" for k, v in m["tested"].items()))
    for key, title in (("mechanisms", "mechanism posterior"), ("lord", "LORD++ stream"),
                       ("next_exploration", "next exploration"), ("v5_status", "v5 statuses"),
                       ("decaying_beliefs", "decay")):
        part = A.get(key) or {}
        if part and not part.get("available"):
            out.append(f"- {title}: {UNAVAILABLE} ({part.get('reason')})")
    nx = A.get("next_exploration") or {}
    if nx.get("available"):
        out.append("- next screens: " + (", ".join(f"{x['primitive']} ({x['mechanism']})" for x in nx["order"])
                                         or "none left"))
    v5 = A.get("v5_status") or {}
    if v5.get("available"):
        out.append("- v5 registered statuses: " + ", ".join(f"{k} {v}" for k, v in v5["statuses"].items()))
    out += ["", "Not covered: " + "; ".join(b["not_covered"]) + ".", ""]
    return "\n".join(out)


# ---------------------------------------------------------------------- cli --
def summary_line(brief: dict, paths: dict) -> str:
    """For logs and notifications: availability and the file location only, never names or prices."""
    av = {k: ("ok" if v.get("available") else UNAVAILABLE) for k, v in brief["sections"].items()}
    return f"daily brief {brief['as_of']} written to {paths['markdown']}; " + ", ".join(f"{k} {v}" for k, v in av.items())


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m research.daily_brief",
                                 description="Compose the owner's daily brief from recorded research outputs "
                                             "(read-only; host only: it contains stock names)")
    ap.add_argument("--out-root", required=True, help="where briefs/<session>.json and .md are written")
    ap.add_argument("--as-of", default=None, help="session date; default: the latest v5 daily report")
    ap.add_argument("--v5-root", default=None, help="the v5 shadow research ledger root (reads reports/, predictions/)")
    ap.add_argument("--collector-root", default=None, help="the Upstox collector root (reads outcomes/, freezes/)")
    ap.add_argument("--discovery-root", default=None, help="native discovery state root (mechanisms.json, lord.json)")
    ap.add_argument("--registry-db", default=None, help="the experiment registry SQLite file (opened read-only)")
    ap.add_argument("--memory-db", default=None, help="the Scientific Memory SQLite file (opened read-only)")
    a = ap.parse_args(argv)
    brief = compose(out_root=a.out_root, as_of=a.as_of, v5_root=a.v5_root, collector_root=a.collector_root,
                    discovery_root=a.discovery_root, registry_db=a.registry_db, memory_db=a.memory_db)
    paths = write(brief, a.out_root, protected=(a.v5_root, a.collector_root, a.discovery_root))
    print(summary_line(brief, paths))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
