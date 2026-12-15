"""🔁 The autonomous research lifecycle: one bounded, restart-safe step at a time. No LLM, no developer.

The pieces existed (P2-P5: catalogue priors, native screening under LORD++, frozen confirmation, Beta
learning, CUSUM decay and cross-family replacement); nothing joined them, so every step needed a person.
This module is the join. The research supervisor (research/prospective/ops_supervisor.py) launches
`python -m research.native_discovery.lifecycle step` as a detached worker only when its resource governor
allows heavy work, and stops it when collection or a prediction becomes due.

One step, in this order, all state on disk (the step can be killed at any point and simply runs again):

0. INGEST   the results ledger into the registry (idempotent) so the gate knows every recorded look. Found on
            15 Dec: the research registry predated six Gauntlet looks, so the gate called confirmations of
            reversal / delivery / overnight on their consumed 2024-08..2025-10 window FRESH.
1. LEARN    every finished frozen confirmation -> the mechanism's confirmation posterior (learning.py), once.
2. FORWARD  every CONFIRMED finding -> a write-once forward lane (forward/lanes/<id>.json), predicted from the
            first collector freeze after its registration (research/prospective/shadow_research_auto.py).
            A primitive already forward-tested by a frozen ledger (v5) gets no duplicate lane.
3. DECAY    each lane's forward rank ICs (forward/observations/<lane>.jsonl, written by that ledger) are replayed
            through decay.DecayMonitor; on decay the belief is marked DECAYING (never deleted) and a replacement
            from ANOTHER mechanism family is nominated (nominations/<lane>.json).
4. HEAVY    (only when the governor allows) the first of:
   a. RESUME   a confirmation interrupted before its statistic (registry RUNNING, no result), with a disclosed
               note, at most MAX_RESUMES times; after that it stays spent with no statistic (ABANDONED).
   b. CONFIRM  the best eligible lead: nominations first, then discovery leads (PROMISING) ordered by
               P(screen pass) x P(confirm | pass) of their mechanism, one look per mechanism per validation
               window (distinctness). The settled-hypothesis gate decides eligibility (consumed periods,
               variants, the reserved holdout); a refusal is recorded once and never retried. The
               preregistration is written write-once with its level fixed BEFORE any data is read: the next
               LORD++ level of a confirmation stream separate from discovery's, so an unending series of
               automatic confirmations keeps its false-discovery rate at alpha.
   c. DISCOVER one screening cycle of untested primitives (engine.run_cycle); when none is left, at most one
               bounded expression search per SEARCH_EVERY_DAYS (engine.run_search, part A select / part B once).
   d. IDLE.
Every action is appended to actions.jsonl. Nothing here trades, promotes, sizes or touches live money; a
CONFIRMED finding is information, and its forward lane is shadow research with no authority.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from research.native_discovery import catalogue as CAT
from research.native_discovery import decay as DEC
from research.native_discovery import fdr as FDR
from research.native_discovery import primitives as PR
from research.native_discovery.learning import Learner

SCHEMA = "native-lifecycle/1"
VALIDATION = ("2024-11-01", "2025-10-31")         # outcome windows of a confirmation (reserve starts 2025-11-01)
RESERVE = "2025-11-01"
CONFIRM_PROGRAMME = "native-confirm-v1"
MAX_RESUMES = 2
SEARCH_EVERY_DAYS = 7
CONFIRM_ALPHA = 0.05                              # mFDR target of the confirmation stream
FROZEN_FILES = ("research/native_discovery/primitives.py", "research/factor_eval.py",
                "research/overlap_inference.py")
REPO = Path(__file__).resolve().parents[2]


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha_file(p: Path) -> str:
    return _sha_bytes(Path(p).read_bytes())


class Paths:
    def __init__(self, root):
        self.root = Path(root)
        self.actions = self.root / "actions.jsonl"
        self.preregs = self.root / "preregs"
        self.lanes = self.root / "forward" / "lanes"
        self.observations = self.root / "forward" / "observations"
        self.nominations = self.root / "nominations"
        self.confirm_lord = self.root / "confirm_lord.json"
        self.mechanisms = self.root / "mechanisms.json"
        self.lock = self.root / "lifecycle.lock"


def _act(P: Paths, kind: str, now: datetime, **fields) -> dict:
    rec = {"schema": SCHEMA, "at": now.isoformat(), "kind": kind, **fields}
    P.root.mkdir(parents=True, exist_ok=True)
    with open(P.actions, "a") as f:
        f.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
        f.flush()
    return rec


def actions(root) -> list[dict]:
    p = Paths(root).actions
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue                                  # a torn last line from a kill: ignored, never fatal
    return out


def _write_once(path: Path, text: str) -> bool:
    from core.atomic_io import atomic_write_text
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, text)
    return True


@contextmanager
def _locked(P: Paths):
    P.root.mkdir(parents=True, exist_ok=True)
    fd = open(P.lock, "a")
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fd.close()
        yield False
        return
    try:
        yield True
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        fd.close()


# ------------------------------------------------------------------ registry views --
def _window(row) -> dict:
    try:
        return json.loads(row.get("data_window") or "{}")
    except (TypeError, ValueError):
        return {}


def _primitive_of(w: dict) -> str | None:
    if w.get("primitive"):
        return w["primitive"]
    sig = str((w.get("gate") or {}).get("signature") or "")
    return sig.split(":")[1] if sig.startswith("primitive:") else None


def confirmations() -> list[dict]:
    """Every frozen confirmatory look of a primitive: manual preregistrations (MAX) and automatic ones."""
    from research import registry
    out = []
    for row in registry.list_experiments():
        w = _window(row)
        if w.get("stage") != "CONFIRMATORY" or not w.get("preregistration"):
            continue
        prim = _primitive_of(w)
        if prim not in PR.BY_NAME:
            continue
        res = json.loads(row["result"]) if row.get("result") else None
        out.append({"hypothesis_id": row["hypothesis_id"], "preregistration": w["preregistration"],
                    "primitive": prim, "mechanism": PR.BY_NAME[prim].mechanism, "status": row.get("status"),
                    "result": res, "window": w})
    return out


def leads() -> list[dict]:
    """Discovery screens of primitives with their outcome (PROMISING / INCONCLUSIVE / interrupted)."""
    from research import registry
    from research.native_discovery import engine as ENG
    out = []
    for row in registry.list_experiments():
        w = _window(row)
        if w.get("programme") != ENG.PROGRAMME or w.get("primitive") not in PR.BY_NAME:
            continue
        res = json.loads(row["result"]) if row.get("result") else {}
        out.append({"hypothesis_id": row["hypothesis_id"], "name": w["primitive"],
                    "mechanism": w.get("mechanism") or PR.BY_NAME[w["primitive"]].mechanism,
                    "status": res.get("status") or ("INTERRUPTED" if row.get("status") == "RUNNING" else "NONE"),
                    "p_two_sided": res.get("p_two_sided"), "rank_ic_mean": res.get("rank_ic_mean"),
                    "rank_ic_se": res.get("rank_ic_se")})
    return out


# ------------------------------------------------------------------ 1. learn --
def learn(P: Paths, learner: Learner, now: datetime) -> list[dict]:
    done = []
    for c in confirmations():
        res = c["result"]
        if not res or "confirmed" not in res:
            continue
        st = learner.state.get(c["mechanism"])
        if st is None or any(t[0] == c["hypothesis_id"] for t in st.confirm_trials):
            continue
        confirmed = bool(int(res["confirmed"]))
        learner.record_confirmation(c["mechanism"], c["hypothesis_id"], confirmed)
        done.append(_act(P, "LEARNED_CONFIRMATION", now, hypothesis_id=c["hypothesis_id"], primitive=c["primitive"],
                         mechanism=c["mechanism"], confirmed=confirmed,
                         confirm_posterior_mean=round(st.confirm_mean, 4)))
    return done


# ------------------------------------------------------------------ 2. forward --
def register_forward(P: Paths, now: datetime, *, existing: dict | None = None) -> list[dict]:
    """``existing``: primitive -> name of a frozen ledger lane already forward-testing it (no duplicate)."""
    existing = existing or {}
    out = []
    for c in confirmations():
        res = c["result"] or {}
        if not int(res.get("confirmed") or 0):
            continue
        lane_id = f"L-{c['primitive']}-{c['hypothesis_id'][:8]}"
        if (P.lanes / f"{lane_id}.json").exists() or any(a.get("lane_id") == lane_id for a in actions(P.root)):
            continue
        if c["primitive"] in existing:
            out.append(_act(P, "FORWARD_ALREADY_COVERED", now, lane_id=lane_id, primitive=c["primitive"],
                            by=existing[c["primitive"]]))
            continue
        sign = int(res.get("sign") or c["window"].get("sign") or -1)
        n_ind = res.get("independent_sessions") or 0
        se = res.get("rank_ic_se")
        lane = {"schema": "native-forward-lane/1", "lane_id": lane_id, "primitive": c["primitive"],
                "mechanism": c["mechanism"], "sign": sign, "role": "LONG" if sign > 0 else "AVOID",
                "confirmed_by": c["hypothesis_id"], "preregistration": c["preregistration"],
                "confirmed_rank_ic": res.get("rank_ic_mean"), "confirmed_rank_ic_se": se,
                "window_ic_scale": (se * math.sqrt(n_ind)) if (se and n_ind) else None,
                "registered_at": now.isoformat(),
                "first_session_rule": "the first collector freeze committed after registered_at; never backfilled"}
        _write_once(P.lanes / f"{lane_id}.json", json.dumps(lane, indent=1, sort_keys=True))
        out.append(_act(P, "FORWARD_REGISTERED", now, lane_id=lane_id, primitive=c["primitive"]))
    return out


# ------------------------------------------------------------------ 3. decay --
def check_decay(P: Paths, learner: Learner, pri: dict, now: datetime) -> list[dict]:
    out = []
    done = {a.get("lane_id") for a in actions(P.root) if a["kind"] == "DECAYED"}
    for lf in sorted(P.lanes.glob("*.json")) if P.lanes.exists() else []:
        lane = json.loads(lf.read_text())
        lid = lane["lane_id"]
        if lid in done or lane.get("confirmed_rank_ic") is None:
            continue
        of = P.observations / f"{lid}.jsonl"
        obs = [json.loads(x) for x in of.read_text().splitlines() if x.strip()] if of.exists() else []
        mon = DEC.DecayMonitor(finding=lid, family=pri.get(lane["mechanism"], {}).get("family", ""),
                               expected=float(lane["confirmed_rank_ic"]),
                               scale=float(lane.get("window_ic_scale") or 0.1))
        decayed = False
        for o in sorted(obs, key=lambda o: o["session"]):
            if o.get("rank_ic") is not None and mon.observe(float(o["rank_ic"])):
                decayed = True
                break
        if not decayed:
            continue
        statement = (f"Primitive {lane['primitive']} ({lane['mechanism']}) ranks executable 10-session forward "
                     f"returns (confirmatory, {VALIDATION[0]}..{VALIDATION[1]})")
        DEC.mark_decayed(statement, f"primitive:{lane['primitive']}:h10:confirmed", mon)
        nom = DEC.nominate_replacement(mon.family, [x for x in leads() if x["name"] != lane["primitive"]],
                                       {m: s.mean * s.confirm_mean for m, s in learner.state.items()},
                                       {m: p.get("family") for m, p in pri.items()})
        if nom:
            _write_once(P.nominations / f"{lid}.json", json.dumps({**nom, "decayed_lane": lid,
                                                                   "at": now.isoformat()}, indent=1))
        out.append(_act(P, "DECAYED", now, lane_id=lid, windows=mon.decayed_at, cusum=mon.path[-1],
                        nominee=(nom or {}).get("nominee")))
    return out


# ------------------------------------------------------------------ 4a. resume --
def _prereg_path(P: Paths, prereg_id: str) -> Path | None:
    for p in (P.preregs / f"{prereg_id}.json", REPO / "research" / "preregistered" /
              f"{prereg_id.lower().replace('pr-', 'pr_', 1).replace('-', '_')}.json"):
        if p.exists():
            return p
    return None


def resume(P: Paths, panel_dir, now: datetime, *, n_boot: int, _evaluate=None) -> dict | None:
    from research.native_discovery import confirm as C
    for c in confirmations():
        if c["result"] or c["status"] != "RUNNING":
            continue
        tries = sum(1 for a in actions(P.root) if a["kind"] == "RESUMED" and a.get("hypothesis_id") ==
                    c["hypothesis_id"])
        if any(a["kind"] == "ABANDONED_INTERRUPTED" and a.get("hypothesis_id") == c["hypothesis_id"]
               for a in actions(P.root)):
            continue
        if tries >= MAX_RESUMES:
            return _act(P, "ABANDONED_INTERRUPTED", now, hypothesis_id=c["hypothesis_id"],
                        note="interrupted before its statistic more than MAX_RESUMES times; stays spent, no result")
        path = _prereg_path(P, c["preregistration"])
        if path is None:
            continue                                   # a look whose preregistration is not on this host
        note = (f"interrupted before any statistic was computed; resumed by the autonomous lifecycle at "
                f"{now.isoformat()} (resume {tries + 1} of at most {MAX_RESUMES})")
        _act(P, "RESUMED", now, hypothesis_id=c["hypothesis_id"], preregistration=c["preregistration"], note=note)
        out = C.run(path, panel_dir, freeze_commit="lifecycle", n_boot=n_boot, _evaluate=_evaluate,
                    resume_interrupted=note)
        return _finish_confirmation(P, path, out, now)


def _confirm_lord(P: Paths) -> FDR.LordState:
    """The confirmation stream's LORD++ state: alpha CONFIRM_ALPHA, front-loaded schedule, fixed at creation."""
    if P.confirm_lord.exists():
        return FDR.load(P.confirm_lord)
    return FDR.LordState(alpha=CONFIRM_ALPHA, schedule="short")


def _finish_confirmation(P: Paths, prereg_path: Path, out: dict, now: datetime) -> dict:
    pre = json.loads(Path(prereg_path).read_text())
    rec = {"hypothesis_id": out.get("hypothesis_id"), "preregistration": pre["id"],
           "confirmed": bool(out.get("confirmed")), "rank_ic_mean": out.get("rank_ic_mean"),
           "one_sided_p": out.get("one_sided_p"), "alpha": out.get("alpha")}
    if pre.get("generated_by") == SCHEMA and out.get("one_sided_p") is not None:
        lord = _confirm_lord(P)
        if not any(h[1] == out["hypothesis_id"] for h in lord.history):
            rejected, level = lord.test(out["hypothesis_id"], float(out["one_sided_p"]))
            FDR.save(lord, P.confirm_lord)
            rec.update(lord_rejected=rejected, lord_level=level,
                       consistent=bool(rejected) == rec["confirmed"])
    return _act(P, "CONFIRMATION_RESULT", now, **rec)


# ------------------------------------------------------------------ 4b. confirm --
def candidates(P: Paths, learner: Learner) -> list[dict]:
    """Eligible-looking leads, best first; the gate is asked before anything is written."""
    looked = {c["primitive"] for c in confirmations()}
    looked_mech = {c["mechanism"] for c in confirmations()}
    refused = {a.get("primitive") for a in actions(P.root) if a["kind"] == "CONFIRM_REFUSED"}
    pool = {x["name"]: x for x in leads() if x["status"] == "PROMISING"}
    noms = []
    for nf in sorted(P.nominations.glob("*.json")) if P.nominations.exists() else []:
        n = json.loads(nf.read_text())
        if n.get("nominee") in pool:
            noms.append({**pool[n["nominee"]], "nominated_by": n.get("decayed_lane")})
    rest = [x for x in pool.values() if x["name"] not in {n["name"] for n in noms}]

    def score(x):
        st = learner.state.get(x["mechanism"])
        return (-(st.mean * st.confirm_mean) if st else 0.0, x.get("p_two_sided") or 1.0, x["name"])
    out = []
    for x in noms + sorted(rest, key=score):
        if x["name"] in looked or x["name"] in refused:
            continue
        x = dict(x)
        x["distinct"] = x["mechanism"] not in looked_mech
        out.append(x)
    return out


def _proposal(prim: PR.Primitive, panel_dir):
    from research.knowledge_ledger import gate as G
    from research.native_discovery import engine as ENG
    return G.Proposal(signature=f"primitive:{prim.name}:h10", stage=G.CONFIRMATORY,
                      dataset_id=Path(panel_dir).name, start=VALIDATION[0], end=VALIDATION[1],
                      definition_hash=ENG._definition_hash(prim),
                      related=(f"mechanism:{prim.mechanism}",) + G.MECHANISM_LINKS.get(prim.mechanism, ()))


def confirm_next(P: Paths, learner: Learner, panel_dir, now: datetime, *, n_boot: int,
                 _evaluate=None) -> dict | None:
    from research.knowledge_ledger import gate as G
    from research.native_discovery import confirm as C
    from research.native_discovery import engine as ENG
    for x in candidates(P, learner):
        prim = PR.BY_NAME[x["name"]]
        if not x["distinct"]:
            if not any(a["kind"] == "CONFIRM_DEFERRED_NOT_DISTINCT" and a.get("primitive") == prim.name
                       for a in actions(P.root)):
                _act(P, "CONFIRM_DEFERRED_NOT_DISTINCT", now, primitive=prim.name, mechanism=prim.mechanism,
                     note="a look of this mechanism already used this validation window")
            continue
        d = G.check(_proposal(prim, panel_dir))
        if not d.allowed:
            _act(P, "CONFIRM_REFUSED", now, primitive=prim.name, code=d.code, reasons=d.reasons)
            continue
        ic = x.get("rank_ic_mean")
        if ic is None or ic == 0:
            _act(P, "CONFIRM_REFUSED", now, primitive=prim.name, code="NO_DIRECTION",
                 reasons=["the discovery result carries no signed rank IC"])
            continue
        lord = _confirm_lord(P)
        level = lord.level()
        n = lord.tests + 1
        pid = f"PR-AUTO-{now:%Y%m%d}-{prim.name}-{n:03d}"
        sign = 1 if ic > 0 else -1
        pre = {"id": pid, "kind": "CONFIRMATORY", "generated_by": SCHEMA,
               "frozen_before_any_validation_data_was_read": True,
               "hypothesis": f"{prim.description} (direction {'+' if sign > 0 else '-'}: the sign found in "
                             f"discovery) ranks executable 10-session returns on data it never used.",
               "origin": {"discovery_hypothesis_id": x["hypothesis_id"], "rank_ic": ic,
                          "p_two_sided": x.get("p_two_sided"), "nominated_by": x.get("nominated_by")},
               "signature": f"primitive:{prim.name}:h10",
               "definition": {"primitive": prim.name, "definition_hash": ENG._definition_hash(prim), "sign": sign,
                              "code_sha256": {f: _sha_file(REPO / f) for f in FROZEN_FILES},
                              "universe": "point-in-time: 20-session median turnover >= 100 lacs and an OK return",
                              "label": "executable 10-session forward return from the next open", "horizon": 10},
               "sample": {"dataset": Path(panel_dir).name, "first_outcome_on_or_after": VALIDATION[0],
                          "reserve_boundary": RESERVE},
               "primary_statistic": "mean daily cross-sectional rank IC, overlap-robust test",
               "decision_rule": {"alpha": level, "confirmed": "sign x mean rank IC > 0 AND one-sided p < alpha",
                                 "alpha_source": f"LORD++ over the automatic confirmation stream, test {n}, "
                                                 f"target mFDR {lord.alpha}",
                                 "single_test": "one look, no parameter changes, no re-run on this window"},
               "gate": {"code": d.code, "disclosures": d.disclosures}}
        path = P.preregs / f"{pid}.json"
        text = json.dumps(pre, indent=1, sort_keys=True)
        _write_once(path, text)
        _act(P, "PREREGISTERED", now, preregistration=pid, primitive=prim.name, alpha=level,
             sha256=_sha_bytes(path.read_bytes()), lord_test=n)
        try:
            out = C.run(path, panel_dir, freeze_commit="lifecycle", n_boot=n_boot, _evaluate=_evaluate)
        except C.Refused as exc:
            return _act(P, "CONFIRM_REFUSED", now, primitive=prim.name, code="REFUSED_AT_RUN", reasons=[str(exc)])
        return _finish_confirmation(P, path, out, now)
    return None


# ------------------------------------------------------------------ 4c. discover --
def discover(P: Paths, panel_dir, now: datetime, *, budget: int, n_boot: int) -> dict:
    from research.native_discovery import engine as ENG
    rep = ENG.run_cycle(panel_dir, P.root, budget=budget, n_boot=n_boot)
    if rep.get("planned"):
        return _act(P, "DISCOVERY_CYCLE", now, planned=rep["planned"],
                    trials=[{k: t.get(k) for k in ("primitive", "status", "p_two_sided", "rank_ic_mean")}
                            for t in rep.get("trials", [])], refused=rep.get("refused"))
    last = [a for a in actions(P.root) if a["kind"] == "DISCOVERY_SEARCH"]
    if last and now - datetime.fromisoformat(last[-1]["at"]) < timedelta(days=SEARCH_EVERY_DAYS):
        return _act(P, "IDLE", now, note="every primitive screened; next expression search not yet due")
    seed = 7 + len(last)
    s = ENG.run_search(panel_dir, P.root, seed=seed, n_boot=n_boot)
    return _act(P, "DISCOVERY_SEARCH", now, seed=seed, result=s.get("result") or s.get("status"),
                hypothesis_id=s.get("hypothesis_id"), winner=(s.get("winner") or {}).get("expr"))


# ------------------------------------------------------------------ the step --
def step(root, panel_dir, *, heavy: bool = True, now: datetime | None = None, budget: int = 1,
         n_boot: int = 500, existing_forward: dict | None = None, _evaluate=None,
         ingest_ledger: bool = True) -> dict:
    """``ingest_ledger=False`` only for synthetic FIXTURE demonstrations (isolated stores, not market data)."""
    P = Paths(root)
    now = now or _now()
    with _locked(P) as ok:
        if not ok:
            return {"action": "BUSY"}
        out: dict = {"schema": SCHEMA, "at": now.isoformat()}
        if ingest_ledger:
            from research.knowledge_ledger import ingest as ING
            out["ledger"] = {k: v for k, v in ING.ingest().items() if k in ("records", "registry", "conflicts")}
        cat = CAT.load()
        pri = CAT.priors(cat)
        learner = Learner(P.mechanisms, pri)
        out["learned"] = learn(P, learner, now)
        learner.save()
        out["forward"] = register_forward(P, now, existing=existing_forward)
        out["decay"] = check_decay(P, learner, pri, now)
        if not heavy:
            out["heavy"] = _act(P, "HEAVY_DEFERRED", now, note="the governor did not allow heavy work")
            return out
        out["heavy"] = (resume(P, panel_dir, now, n_boot=n_boot, _evaluate=_evaluate)
                        or confirm_next(P, learner, panel_dir, now, n_boot=n_boot, _evaluate=_evaluate)
                        or discover(P, panel_dir, now, budget=budget, n_boot=n_boot))
        learner = Learner(P.mechanisms, pri)                       # a confirmation just finished: learn it now
        out["learned"] += learn(P, learner, now)
        learner.save()
        out["forward"] += register_forward(P, now, existing=existing_forward)
        return out


def status(root) -> dict:
    P = Paths(root)
    acts = actions(root)
    kinds: dict = {}
    for a in acts:
        kinds[a["kind"]] = kinds.get(a["kind"], 0) + 1
    lord = _confirm_lord(P)
    return {"actions": len(acts), "by_kind": kinds, "last": acts[-1] if acts else None,
            "confirmation_stream": {"tests": lord.tests, "rejections": len(lord.rejections), "alpha": lord.alpha},
            "lanes": sorted(p.stem for p in P.lanes.glob("*.json")) if P.lanes.exists() else []}


V5_FORWARD = {"max5_of_21": "v5:N1_max_avoid", "overnight_mean_21": "v5:N2_overnight_avoid",
              "delivery_z_60": "v5:N3_delivery_long", "reversal_5": "v5:N4_reversal_long"}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m research.native_discovery.lifecycle")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("step")
    s.add_argument("--root", required=True)
    s.add_argument("--panel", required=True)
    s.add_argument("--budget", type=int, default=1)
    s.add_argument("--n-boot", type=int, default=500)
    s.add_argument("--light-only", action="store_true")
    t = sub.add_parser("status")
    t.add_argument("--root", required=True)
    d = sub.add_parser("demo")
    d.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "step":
        out = step(a.root, a.panel, heavy=not a.light_only, budget=a.budget, n_boot=a.n_boot,
                   existing_forward=V5_FORWARD)
    elif a.cmd == "status":
        out = status(a.root)
    else:
        from research.native_discovery import lifecycle_demo
        out = lifecycle_demo.run(a.out)
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
