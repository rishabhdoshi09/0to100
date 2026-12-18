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
        self.linked = self.root / "forward" / "linked"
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


XGP = "X-GP"                    # the expression-search family: learned like a mechanism, outside the catalogue
RELATED_RHO = 0.3               # |mean daily rank corr| >= this with a primitive: a VARIANT of that mechanism
DISTINCT_RHO = 0.7              # >= this with an idea already looked at on the window: not distinct (search's rule)
EXPR_FROZEN_FILES = FROZEN_FILES + ("research/native_discovery/search.py",)


def confirmations() -> list[dict]:
    """Every frozen confirmatory look: manual preregistrations (MAX) and automatic ones, primitives and expressions."""
    from research import registry
    out = []
    for row in registry.list_experiments():
        w = _window(row)
        if w.get("stage") != "CONFIRMATORY" or not w.get("preregistration"):
            continue
        sig = str((w.get("gate") or {}).get("signature") or "")
        if w.get("expr") or sig.startswith("expr:"):
            kind, name, mech = "expr", w.get("expr"), w.get("mechanism") or XGP
            if not name:
                continue
        else:
            kind, name = "primitive", _primitive_of(w)
            if name not in PR.BY_NAME:
                continue
            mech = PR.BY_NAME[name].mechanism
        res = json.loads(row["result"]) if row.get("result") else None
        out.append({"hypothesis_id": row["hypothesis_id"], "preregistration": w["preregistration"], "kind": kind,
                    "name": name, "primitive": name if kind == "primitive" else None, "signature": sig,
                    "mechanism": mech, "description": row.get("description") or "", "status": row.get("status"),
                    "result": res, "window": w})
    return out


def leads() -> list[dict]:
    """Discovery leads with their outcome: primitive screens and expression-search winners (PROMISING /
    INCONCLUSIVE / INTERRUPTED)."""
    from research import registry
    from research.native_discovery import engine as ENG
    out = []
    for row in registry.list_experiments():
        w = _window(row)
        res = json.loads(row["result"]) if row.get("result") else {}
        st = res.get("status") or ("INTERRUPTED" if row.get("status") == "RUNNING" else "NONE")
        common = {"hypothesis_id": row["hypothesis_id"], "status": st, "p_two_sided": res.get("p_two_sided"),
                  "rank_ic_mean": res.get("rank_ic_mean"), "rank_ic_se": res.get("rank_ic_se")}
        if w.get("programme") == ENG.PROGRAMME and w.get("primitive") in PR.BY_NAME:
            out.append({**common, "kind": "primitive", "name": w["primitive"],
                        "mechanism": w.get("mechanism") or PR.BY_NAME[w["primitive"]].mechanism})
        elif w.get("programme") == ENG.SEARCH_PROGRAMME and w.get("expr"):
            out.append({**common, "kind": "expr", "name": w["expr"], "mechanism": XGP})
    return out


def _idea(a: dict) -> str | None:
    return a.get("idea") or a.get("primitive")


# ------------------------------------------------------------------ 1. learn --
def learn(P: Paths, learner: Learner, now: datetime) -> list[dict]:
    done = []
    learner.ensure(XGP)
    for c in confirmations():
        res = c["result"]
        if not res or "confirmed" not in res:
            continue
        st = learner.ensure(c["mechanism"])
        if any(t[0] == c["hypothesis_id"] for t in st.confirm_trials):
            continue
        confirmed = bool(int(res["confirmed"]))
        learner.record_confirmation(c["mechanism"], c["hypothesis_id"], confirmed)
        done.append(_act(P, "LEARNED_CONFIRMATION", now, hypothesis_id=c["hypothesis_id"], primitive=c["primitive"],
                         idea=c["name"], mechanism=c["mechanism"], confirmed=confirmed,
                         confirm_posterior_mean=round(st.confirm_mean, 4)))
    # expression-search winners teach the X-GP screen posterior (a pass = LORD++ rejection on part B)
    st = learner.state[XGP]
    for x in leads():
        if x["kind"] != "expr" or x["status"] not in ("PROMISING", "INCONCLUSIVE"):
            continue
        if any(t[0] == x["hypothesis_id"] for t in st.trials):
            continue
        learner.record(XGP, x["hypothesis_id"], x["status"] == "PROMISING")
        done.append(_act(P, "LEARNED_SEARCH", now, hypothesis_id=x["hypothesis_id"], idea=x["name"],
                         discovered=x["status"] == "PROMISING", screen_posterior_mean=round(st.mean, 4)))
    return done


# ------------------------------------------------------------------ 2. forward --
def _look_period(c: dict) -> tuple:
    """The outcome period confirm.py wrote into the look's belief: the gate window of the look itself (a historical
    confirmation has its own window), else the validation window of the automatic looks."""
    g = (c.get("window") or {}).get("gate") or {}
    return (g["start"], g["end"]) if g.get("start") and g.get("end") else VALIDATION


def _lane_core(c: dict, lane_id: str, now: datetime) -> dict:
    res = c["result"] or {}
    sign = int(res.get("sign") or c["window"].get("sign") or -1)
    n_ind = res.get("independent_sessions") or 0
    se = res.get("rank_ic_se")
    return {"schema": "native-forward-lane/2", "lane_id": lane_id, "primitive": c["primitive"],
            "expr": c["name"] if c["kind"] == "expr" else None, "mechanism": c["mechanism"], "sign": sign,
            "role": "LONG" if sign > 0 else "AVOID", "confirmed_by": c["hypothesis_id"],
            "preregistration": c["preregistration"], "confirmed_rank_ic": res.get("rank_ic_mean"),
            "confirmed_rank_ic_se": se, "window_ic_scale": (se * math.sqrt(n_ind)) if (se and n_ind) else None,
            # the exact belief confirm.py wrote, so a decay marks THAT belief (never a new one)
            "belief": {"statement": f"{c['description']} (confirmatory, {_look_period(c)[0]}..{_look_period(c)[1]})",
                       "signal": f"{c['signature']}:confirmed"},
            "registered_at": now.isoformat()}


def register_forward(P: Paths, now: datetime, *, existing: dict | None = None) -> list[dict]:
    """``existing``: primitive -> "<ledger>:<lane>" of a frozen ledger already forward-testing it. Such a finding
    gets no duplicate lane but a write-once LINKED lane, so its forward evidence still reaches the decay monitor."""
    existing = existing or {}
    out = []
    for c in confirmations():
        if not int((c["result"] or {}).get("confirmed") or 0):
            continue
        slug = c["primitive"] or f"expr-{c['signature'].split(':')[1] if c['signature'] else 'x'}"
        lane_id = f"L-{slug}-{c['hypothesis_id'][:8]}"
        if c["primitive"] in existing:
            lf = P.linked / f"{lane_id}.json"
            if lf.exists():
                continue
            ledger, lane = existing[c["primitive"]].split(":", 1)
            _write_once(lf, json.dumps({**_lane_core(c, lane_id, now), "linked": {"ledger": ledger, "lane": lane}},
                                       indent=1, sort_keys=True))
            out.append(_act(P, "FORWARD_LINKED", now, lane_id=lane_id, primitive=c["primitive"], by=existing[c["primitive"]]))
            continue
        if (P.lanes / f"{lane_id}.json").exists():
            continue
        lane = {**_lane_core(c, lane_id, now),
                "first_session_rule": "the first collector freeze committed after registered_at; never backfilled"}
        _write_once(P.lanes / f"{lane_id}.json", json.dumps(lane, indent=1, sort_keys=True))
        out.append(_act(P, "FORWARD_REGISTERED", now, lane_id=lane_id, primitive=c["primitive"], idea=c["name"]))
    return out


# ------------------------------------------------------------------ 3. decay --
def linked_observations(P: Paths, linked: dict) -> list[dict]:
    """A linked lane's forward rank ICs, computed by that ledger's OWN frozen checkout (`evaluate`, read-only).
    Where it lives is data in <root>/linked_roots.json: {ledger: {code, root, collector, module, python}}."""
    import subprocess
    cfg_p = P.root / "linked_roots.json"
    if not cfg_p.exists():
        return []
    cfg = json.loads(cfg_p.read_text()).get(linked["ledger"])
    if not cfg:
        return []
    env = {"PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "PYTHONPATH": cfg["code"], "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        r = subprocess.run([cfg["python"], "-m", cfg["module"], "evaluate", "--collector-root", cfg["collector"],
                            "--out-root", cfg["root"]], cwd=cfg["code"], env=env, capture_output=True, text=True,
                           timeout=600)
        lane = json.loads(r.stdout)["lanes"][linked["lane"]]
    except Exception:                                   # noqa: BLE001 - no observation is never a fake one
        return []
    return [{"session": f["session"], "window_end": (f.get("window") or [None])[-1], "rank_ic": f.get("rank_ic")}
            for f in lane.get("formations") or []]


def check_decay(P: Paths, learner: Learner, pri: dict, now: datetime, *, provider=None) -> list[dict]:
    """CUSUM on the SIGNED forward rank IC (score = sign x primitive, as v5 and the auto ledger measure it)
    against sign x the confirmed IC; ``provider(P, linked)`` supplies a linked lane's observations."""
    out = []
    done = {a.get("lane_id") for a in actions(P.root) if a["kind"] == "DECAYED"}
    files = [(lf, "auto") for lf in (sorted(P.lanes.glob("*.json")) if P.lanes.exists() else [])]
    files += [(lf, "linked") for lf in (sorted(P.linked.glob("*.json")) if P.linked.exists() else [])]
    for lf, kind in files:
        lane = json.loads(lf.read_text())
        lid = lane["lane_id"]
        if lid in done or lane.get("confirmed_rank_ic") is None:
            continue
        expected = int(lane["sign"]) * float(lane["confirmed_rank_ic"])
        if expected <= 0:
            continue                                     # cannot happen for a confirmed finding; never guessed
        if kind == "auto":
            of = P.observations / f"{lid}.jsonl"
            obs = [json.loads(x) for x in of.read_text().splitlines() if x.strip()] if of.exists() else []
        else:
            obs = (provider or linked_observations)(P, lane["linked"])
        mon = DEC.DecayMonitor(finding=lid, family=pri.get(lane["mechanism"], {}).get("family", ""),
                               expected=expected, scale=float(lane.get("window_ic_scale") or 0.1))
        decayed = False
        for o in sorted(obs, key=lambda o: o["session"]):
            if o.get("rank_ic") is not None and mon.observe(float(o["rank_ic"])):
                decayed = True
                break
        if not decayed:
            continue
        belief = lane.get("belief") or {}
        DEC.mark_decayed(belief.get("statement") or lid, belief.get("signal") or f"{lid}:confirmed", mon)
        nom = DEC.nominate_replacement(mon.family, [x for x in leads() if x["name"] != (lane.get("primitive") or
                                                                                     lane.get("expr"))],
                                       {m: s.mean * s.confirm_mean for m, s in learner.state.items()},
                                       {m: p.get("family") for m, p in pri.items()})
        if nom:
            _write_once(P.nominations / f"{lid}.json", json.dumps({**nom, "decayed_lane": lid,
                                                                   "at": now.isoformat()}, indent=1))
        out.append(_act(P, "DECAYED", now, lane_id=lid, lane_kind=kind, windows=mon.decayed_at, cusum=mon.path[-1],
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
VALIDATION_SOURCE = "validation"


def sources(P: Paths, panel_dir) -> list[dict]:
    """Confirmation sources, tried in order: the validation window of the configured panel, then any registered
    historical window (``<root>/confirm_sources.json``, written by the operator with the owner's authorization:
    a panel, its outcome window and boundary). A source is only a place a look MAY happen: the gate still
    decides every look, and a window is never past the reserved holdout."""
    out = [{"name": VALIDATION_SOURCE, "panel": str(panel_dir), "first": VALIDATION[0], "last": VALIDATION[1],
            "reserve": RESERVE}]
    f = P.root / "confirm_sources.json"
    if f.exists():
        for s in json.loads(f.read_text()):
            if not (s["first"] <= s["last"] < s["reserve"] <= RESERVE) or s["name"] == VALIDATION_SOURCE:
                raise ValueError(f"invalid confirmation source {s.get('name')}")
            out.append({k: str(s[k]) for k in ("name", "panel", "first", "last", "reserve")})
    return out


def _refused_everywhere(P: Paths, names: list[str]) -> set:
    """Ideas refused on EVERY current source (an old refusal without a source was on the validation window)."""
    by = {}
    for a in actions(P.root):
        if a["kind"] == "CONFIRM_REFUSED":
            by.setdefault(_idea(a), set()).add(a.get("source") or VALIDATION_SOURCE)
    return {i for i, s in by.items() if set(names) <= s}


def candidates(P: Paths, learner: Learner, source_names: list[str] | None = None) -> list[dict]:
    """Eligible-looking leads, best first; the gate is asked before anything is written."""
    looks = confirmations()
    looked = {c["name"] for c in looks}
    looked_mech = {c["mechanism"] for c in looks if c["kind"] == "primitive"}
    refused = _refused_everywhere(P, source_names or [VALIDATION_SOURCE])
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
        # primitives: one look per mechanism per window; expressions: measured on development data (heavy step)
        x["distinct"] = x["kind"] == "expr" or x["mechanism"] not in looked_mech
        out.append(x)
    return out


def _proposal(prim: PR.Primitive, panel_dir, src: dict | None = None):
    from research.knowledge_ledger import gate as G
    from research.native_discovery import engine as ENG
    src = src or {"panel": str(panel_dir), "first": VALIDATION[0], "last": VALIDATION[1]}
    return G.Proposal(signature=f"primitive:{prim.name}:h10", stage=G.CONFIRMATORY,
                      dataset_id=Path(src["panel"]).name, start=src["first"], end=src["last"],
                      definition_hash=ENG._definition_hash(prim),
                      related=(f"mechanism:{prim.mechanism}",) + G.MECHANISM_LINKS.get(prim.mechanism, ()))


def expression_relations(expr, panel_dir, looked_exprs: list[str], *, _dev=None) -> dict:
    """Mean daily cross-sectional rank correlation of the expression with every primitive and with every
    expression already looked at, on DEVELOPMENT data only (decisions <= 2024-10-31; features, no outcomes)."""
    from research.native_discovery import engine as ENG
    from research.native_discovery import search as SR
    import pandas as pd
    _, wide = _dev if _dev is not None else PR.load_panel(panel_dir, ENG.DEV_END)
    pairs = PR.eligible(wide)                     # LONG (date, symbol) pairs, not a wide mask (bug found 16 Dec)
    elig = (pd.Series(True, index=pd.MultiIndex.from_frame(pairs[["date", "symbol"]]))
            .unstack(fill_value=False).reindex(index=wide["ret"].index, columns=wide["ret"].columns,
                                               fill_value=False).astype(bool))
    data = SR.grammar_inputs(wide)
    if any(data.get(f) is None for f in SR._fields(expr)):
        return {"available": False}
    dates = list(wide["ret"].index)[63::10]
    feat = SR.evaluate(expr, data).where(elig)
    prims = {}
    for p in PR.PRIMITIVES:
        try:
            prims[p.name] = SR.mean_rank_corr(feat, PR.compute(p.name, wide).where(elig), dates)
        except Exception:                               # noqa: BLE001 - a primitive the panel cannot compute
            prims[p.name] = None
    exprs = {}
    for e2 in looked_exprs:
        try:
            exprs[e2] = SR.mean_rank_corr(feat, SR.evaluate(SR.parse(e2), data).where(elig), dates)
        except Exception:                               # noqa: BLE001
            exprs[e2] = None
    return {"available": True, "primitives": prims, "expressions": exprs, "dates": len(dates)}


def _expression_gate(P: Paths, x: dict, panel_dir, now: datetime, dev, src: dict | None = None) -> tuple | None:
    """(expr, proposal, decision, relations) for an expression lead, or None after recording why not."""
    from research.knowledge_ledger import gate as G
    from research.native_discovery import search as SR
    try:
        expr = SR.parse(x["name"])
    except ValueError as exc:
        _act(P, "CONFIRM_REFUSED", now, primitive=None, idea=x["name"], code="UNPARSEABLE", reasons=[str(exc)],
             source=(src or {}).get("name", VALIDATION_SOURCE))
        return None
    looks = confirmations()
    rel = expression_relations(expr, panel_dir, [c["name"] for c in looks if c["kind"] == "expr"], _dev=dev)
    if not rel.get("available"):
        _act(P, "CONFIRM_REFUSED", now, primitive=None, idea=x["name"], code="FIELDS_UNAVAILABLE",
             reasons=["the confirmation panel lacks a field the expression uses"],
             source=(src or {}).get("name", VALIDATION_SOURCE))
        return None
    looked_prims = {c["name"] for c in looks if c["kind"] == "primitive"}
    close = [k for k, r in {**rel["primitives"], **rel["expressions"]}.items()
             if r is not None and abs(r) >= DISTINCT_RHO and (k in looked_prims or k in rel["expressions"])]
    if close:
        if not any(a["kind"] == "CONFIRM_DEFERRED_NOT_DISTINCT" and _idea(a) == x["name"] for a in actions(P.root)):
            _act(P, "CONFIRM_DEFERRED_NOT_DISTINCT", now, primitive=None, idea=x["name"], too_close_to=close,
                 note=f"|mean daily rank corr| >= {DISTINCT_RHO} with an idea already looked at on this window")
        return None
    related = set()
    for name, r in rel["primitives"].items():
        if r is not None and abs(r) >= RELATED_RHO:
            mech = PR.BY_NAME[name].mechanism
            related |= {f"mechanism:{mech}", f"primitive:{name}:h10", *G.MECHANISM_LINKS.get(mech, ())}
    src = src or {"name": VALIDATION_SOURCE, "panel": str(panel_dir), "first": VALIDATION[0], "last": VALIDATION[1]}
    proposal = G.Proposal(signature=f"expr:{expr.key()}:h10", stage=G.CONFIRMATORY,
                          dataset_id=Path(src["panel"]).name, start=src["first"], end=src["last"],
                          definition_hash=SR.definition_hash(expr), related=tuple(sorted(related)))
    d = G.check(proposal)
    if not d.allowed:
        _act(P, "CONFIRM_REFUSED", now, primitive=None, idea=x["name"], code=d.code, reasons=d.reasons,
             related=sorted(related), source=src["name"])
        return None
    return expr, proposal, d, rel


def _note_replacement(P: Paths, x: dict, now: datetime, outcome: str) -> None:
    """A nominated replacement's investigation is on the record once per decayed lane, whatever it concluded."""
    lane = x.get("nominated_by")
    if lane and not any(a["kind"] == "REPLACEMENT_INVESTIGATED" and a.get("lane_id") == lane for a in actions(P.root)):
        _act(P, "REPLACEMENT_INVESTIGATED", now, lane_id=lane, idea=x["name"], outcome=outcome)


def confirm_next(P: Paths, learner: Learner, panel_dir, now: datetime, *, n_boot: int,
                 _evaluate=None) -> dict | None:
    from research.knowledge_ledger import gate as G
    from research.native_discovery import confirm as C
    from research.native_discovery import engine as ENG
    from research.native_discovery import search as SR
    dev = None
    srcs = sources(P, panel_dir)
    refused_on = {}
    for a in actions(P.root):
        if a["kind"] == "CONFIRM_REFUSED":
            refused_on.setdefault(_idea(a), set()).add(a.get("source") or VALIDATION_SOURCE)
    for x in candidates(P, learner, [s["name"] for s in srcs]):
        ic = x.get("rank_ic_mean")
        if x["kind"] == "primitive":
            prim = PR.BY_NAME[x["name"]]
            if not x["distinct"]:
                if not any(a["kind"] == "CONFIRM_DEFERRED_NOT_DISTINCT" and _idea(a) == prim.name
                           for a in actions(P.root)):
                    _act(P, "CONFIRM_DEFERRED_NOT_DISTINCT", now, primitive=prim.name, mechanism=prim.mechanism,
                         note="a look of this mechanism already used a confirmation window")
                _note_replacement(P, x, now, "NOT_DISTINCT: a look of this mechanism already used a window")
                continue
        got_src = None
        for src in srcs:
            if src["name"] in refused_on.get(x["name"], set()):
                continue
            if x["kind"] == "primitive":
                d = G.check(_proposal(prim, panel_dir, src))
                if not d.allowed:
                    _act(P, "CONFIRM_REFUSED", now, primitive=prim.name, code=d.code, reasons=d.reasons,
                         source=src["name"])
                    _note_replacement(P, x, now, f"REFUSED on {src['name']}: {d.code}")
                    continue
                extra, ident = {}, {"primitive": prim.name, "definition_hash": ENG._definition_hash(prim),
                                    "code_sha256": {f: _sha_file(REPO / f) for f in FROZEN_FILES}}
                hypothesis_core, signature, label = prim.description, f"primitive:{prim.name}:h10", prim.name
            else:
                if dev is None:
                    dev = PR.load_panel(panel_dir, ENG.DEV_END)         # once per step; development data only
                got = _expression_gate(P, x, panel_dir, now, dev, src)
                if got is None:
                    _note_replacement(P, x, now, "NOT_ELIGIBLE: see the expression's refusal or deferral record")
                    continue
                expr, proposal, d, rel = got
                extra = {"related": list(proposal.related), "mechanism": XGP, "relations": rel}
                ident = {"expr": str(expr), "definition_hash": SR.definition_hash(expr),
                         "code_sha256": {f: _sha_file(REPO / f) for f in EXPR_FROZEN_FILES}}
                hypothesis_core, signature, label = f"Expression {expr}", proposal.signature, f"expr-{expr.key()}"
            got_src = src
            break
        if got_src is None:
            continue
        src = got_src
        if ic is None or ic == 0:
            _act(P, "CONFIRM_REFUSED", now, primitive=x["name"] if x["kind"] == "primitive" else None,
                 idea=x["name"], code="NO_DIRECTION", reasons=["the discovery result carries no signed rank IC"],
                 source=src["name"])
            continue
        lord = _confirm_lord(P)
        level = lord.level()
        n = lord.tests + 1
        pid = f"PR-AUTO-{now:%Y%m%d}-{label}-{n:03d}"
        sign = 1 if ic > 0 else -1
        sample = {"dataset": Path(src["panel"]).name, "first_outcome_on_or_after": src["first"],
                  "reserve_boundary": src["reserve"], "source": src["name"]}
        if src["name"] != VALIDATION_SOURCE:
            sample["last_outcome_on_or_before"] = src["last"]
        pre = {"id": pid, "kind": "CONFIRMATORY", "generated_by": SCHEMA,
               "frozen_before_any_validation_data_was_read": True,
               "hypothesis": f"{hypothesis_core} (direction {'+' if sign > 0 else '-'}: the sign found in "
                             f"discovery) ranks executable 10-session returns on data it never used.",
               "origin": {"discovery_hypothesis_id": x["hypothesis_id"], "rank_ic": ic,
                          "p_two_sided": x.get("p_two_sided"), "nominated_by": x.get("nominated_by")},
               "signature": signature,
               "definition": {**ident, "sign": sign,
                              "universe": "point-in-time: 20-session median turnover >= 100 lacs and an OK return",
                              "label": "executable 10-session forward return from the next open", "horizon": 10},
               "sample": sample,
               "primary_statistic": "mean daily cross-sectional rank IC, overlap-robust test",
               "decision_rule": {"alpha": level, "confirmed": "sign x mean rank IC > 0 AND one-sided p < alpha",
                                 "alpha_source": f"LORD++ over the automatic confirmation stream, test {n}, "
                                                 f"target mFDR {lord.alpha}",
                                 "single_test": "one look, no parameter changes, no re-run on this window"},
               "gate": {"code": d.code, "disclosures": d.disclosures}, **extra}
        path = P.preregs / f"{pid}.json"
        _write_once(path, json.dumps(pre, indent=1, sort_keys=True, default=str))
        _note_replacement(P, x, now, f"PREREGISTERED: {pid}")
        _act(P, "PREREGISTERED", now, preregistration=pid, primitive=x["name"] if x["kind"] == "primitive" else None,
             idea=x["name"], alpha=level, sha256=_sha_bytes(path.read_bytes()), lord_test=n, source=src["name"])
        try:
            out = C.run(path, src["panel"], freeze_commit="lifecycle", n_boot=n_boot, _evaluate=_evaluate)
        except C.Refused as exc:
            return _act(P, "CONFIRM_REFUSED", now, primitive=x["name"] if x["kind"] == "primitive" else None,
                        idea=x["name"], code="REFUSED_AT_RUN", reasons=[str(exc)], source=src["name"])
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
                hypothesis_id=s.get("hypothesis_id"), winner=(s.get("winner") or {}).get("expr"),
                top5_diagnostic=s.get("top5_diagnostic"))


# ------------------------------------------------------------------ the step --
def step(root, panel_dir, *, heavy: bool = True, now: datetime | None = None, budget: int = 1,
         n_boot: int = 500, existing_forward: dict | None = None, _evaluate=None,
         ingest_ledger: bool = True, decay_provider=None) -> dict:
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
        out["decay"] = check_decay(P, learner, pri, now, provider=decay_provider)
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
