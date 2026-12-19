"""Research allocator: one queue for hypotheses, datasets and experiments, ranked by expected information value per unit of cost.

    PYTHONPATH=. python -m research.allocator [--write]

For each idea:  value = P(it survives) x economic size if it does x how distinct it is from what was tried
                cost  = compute hours + credits (one credit counted as CREDIT_HOURS of compute)
                score = value / cost, zero while the data it needs is not held and validated.

P(it survives) comes from scientific memory: every family starts at 1 in 10; each failed experiment in the family
lowers it, each lead raises it (a Beta posterior). A family that keeps failing therefore sinks in the queue.
An idea whose fingerprint (family, mechanism, data it ran on) already failed is BLOCKED until the data fingerprint
changes: an equivalent failed experiment cannot be re-run without genuinely new evidence.
A dataset's score is the summed value of the ideas it would release, per credit.

The memory is an append-only JSONL in the runtime folder, started from the experiments this release ran.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

RELEASE = Path(__file__).resolve().parents[1] / "docs" / "research" / "alpha_release_2026-12"
SNAPSHOT = RELEASE / "allocator_queue.json"
SEED_MEMORY = RELEASE / "experiment_memory.jsonl"
PRIOR_SUCCESS, PRIOR_FAIL = 1.0, 9.0
CREDIT_HOURS = 0.01                    # 100 credits weigh like one compute hour
RISK_BUDGET = 50_000.0
TRADES_A_YEAR = 250.0

# id, family, mechanism, data needed, compute hours, credits, R per slot if true, distinctness (0..1), how it runs
BACKLOG: tuple[dict, ...] = (
    {"id": "ALR-L1-FORWARD", "family": "momentum", "mechanism": "momentum-ranked scanner candidates, wide stop: registered forward test",
     "needs": ["daily_prices"], "hours": 0.1, "credits": 0, "size_r": 0.034, "distinct": 0.5, "runs": "automatic (adaptive service, every close)"},
    {"id": "DELIVERY-DIVERGENCE", "family": "delivery", "mechanism": "rising delivery share on quiet price: accumulation before a breakout",
     "needs": ["daily_prices", "delivery_volume"], "hours": 1.5, "credits": 1200, "size_r": 0.06, "distinct": 1.0, "runs": "research.alpha_lab.discover (new family)"},
    {"id": "DELISTED-REPLAY", "family": "data_validity", "mechanism": "re-run the replay and ALR-L1 with delisted names: bound the survivorship bias",
     "needs": ["daily_prices", "delisted_names"], "hours": 2.0, "credits": 1500, "size_r": 0.05, "distinct": 1.0, "runs": "research.replay (all stages)"},
    {"id": "FNO-POSITIONING", "family": "derivatives_positioning", "mechanism": "participant-wise index futures positioning and next-day index direction",
     "needs": ["index_sector_history", "fno_open_interest"], "hours": 1.0, "credits": 900, "size_r": 0.05, "distinct": 1.0, "runs": "research.alpha_lab.intraday (index arm)"},
    {"id": "FLOW-BREADTH-SHOCK", "family": "institutional_flows", "mechanism": "FII/DII flow shocks and breadth: conditional entries",
     "needs": ["daily_prices", "institutional_flows"], "hours": 0.7, "credits": 300, "size_r": 0.03, "distinct": 0.8, "runs": "research.alpha_lab.discover (market state)"},
    {"id": "BLOCK-DEAL-DRIFT", "family": "event_reactions", "mechanism": "drift after bulk and block deals",
     "needs": ["daily_prices", "bulk_block_deals", "delisted_names"], "hours": 1.0, "credits": 600, "size_r": 0.04, "distinct": 0.9, "runs": "research.prospective.event_study"},
    {"id": "EARNINGS-DRIFT", "family": "event_reactions", "mechanism": "post-result drift with session-accurate timestamps",
     "needs": ["daily_prices", "announcements_results"], "hours": 1.0, "credits": 0, "size_r": 0.06, "distinct": 0.9, "runs": "research.prospective.event_study"},
    {"id": "CAPACITY-SELECTION", "family": "portfolio_construction", "mechanism": "the open-risk cap admits trades mostly after stop-outs: test a slot reserve",
     "needs": ["daily_prices"], "hours": 0.5, "credits": 0, "size_r": 0.05, "distinct": 0.8, "runs": "research.replay.diagnosis.portfolio"},
    {"id": "PRE-CLOSE-ENTRY", "family": "execution", "mechanism": "enter at the signal session's close instead of the next day's trigger (needs a scan before the close)",
     "needs": ["daily_prices", "bid_ask_depth"], "hours": 0.5, "credits": 0, "size_r": 0.032, "distinct": 0.7, "runs": "forward only: Zerodha session before the close"},
    {"id": "DAILY-PV-MORE", "family": "price_volume_daily", "mechanism": "more daily price-volume formula variants on the same history",
     "needs": ["daily_prices"], "hours": 2.0, "credits": 0, "size_r": 0.03, "distinct": 0.1, "runs": "research.alpha_lab.discover"},
    {"id": "INTRADAY-FINER", "family": "intraday", "mechanism": "opening range and VWAP on 5-minute bars",
     "needs": ["intraday_bars"], "hours": 3.0, "credits": 0, "size_r": 0.03, "distinct": 0.3, "runs": "research.alpha_lab.intraday"},
    {"id": "OPTIONS-VRP", "family": "volatility_premium", "mechanism": "index option volatility risk premium by regime",
     "needs": ["option_chains_iv"], "hours": 1.5, "credits": 0, "size_r": 0.05, "distinct": 1.0, "runs": "forward collection only"},
)


def memory_path() -> Path:
    from core.runtime_paths import logs_dir
    return logs_dir() / "research" / "experiment_memory.jsonl"


def fingerprint(family: str, mechanism: str, data: str) -> str:
    return hashlib.sha256(json.dumps([family.strip().lower(), " ".join(mechanism.lower().split()), data], sort_keys=True).encode()).hexdigest()[:16]


def memory() -> list[dict]:
    rows, seen = [], set()
    for path in (SEED_MEMORY, memory_path()):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            key = (r.get("fingerprint"), r.get("verdict"), r.get("at"))
            if key not in seen:
                seen.add(key)
                rows.append(r)
    return rows


def remember(*, family: str, mechanism: str, data: str, verdict: str, trials: int = 1, result: dict | None = None, failure_cause: str = "",
             regime: str = "", evidence_class: str = "", source: str = "", path: Path | None = None) -> dict:
    """Append one experiment. verdict: LEAD, FAILED or INCONCLUSIVE."""
    row = {"at": datetime.now(timezone.utc).isoformat(), "fingerprint": fingerprint(family, mechanism, data), "family": family,
           "mechanism": mechanism, "data": data, "verdict": verdict, "trials": int(trials), "result": result or {},
           "failure_cause": failure_cause, "regime": regime, "evidence_class": evidence_class, "source": source}
    p = path or memory_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return row


def blocked_duplicate(family: str, mechanism: str, data: str, rows: list[dict] | None = None) -> dict | None:
    """The failed experiment that an identical new one would repeat, or None. New data changes the fingerprint."""
    fp = fingerprint(family, mechanism, data)
    for r in rows if rows is not None else memory():
        if r.get("fingerprint") == fp and r.get("verdict") == "FAILED":
            return r
    return None


def family_posterior(rows: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in rows:
        f = out.setdefault(r["family"], {"leads": 0, "failed": 0, "trials": 0})
        f["trials"] += int(r.get("trials") or 1)
        if r["verdict"] == "LEAD":
            f["leads"] += 1
        elif r["verdict"] == "FAILED":
            f["failed"] += 1
    for f in out.values():
        f["p_survives"] = (PRIOR_SUCCESS + f["leads"]) / (PRIOR_SUCCESS + PRIOR_FAIL + f["leads"] + f["failed"])
    return out


def data_fingerprint(needs: list[str], matrix: list[dict]) -> str:
    cover = {r["dataset"]: r["coverage"] for r in matrix}
    return "|".join(f"{d}:{cover.get(d, '?')}" for d in sorted(needs))


def queue(matrix: list[dict] | None = None, rows: list[dict] | None = None) -> dict:
    from data import sufficiency
    matrix = matrix if matrix is not None else (sufficiency.desk_view().get("matrix") or sufficiency.matrix())
    rows = rows if rows is not None else memory()
    post = family_posterior(rows)
    ideas, release = [], {}
    for b in BACKLOG:
        p = post.get(b["family"], {}).get("p_survives", PRIOR_SUCCESS / (PRIOR_SUCCESS + PRIOR_FAIL))
        value = p * b["size_r"] * RISK_BUDGET * TRADES_A_YEAR * b["distinct"]
        cost = b["hours"] + b["credits"] * CREDIT_HOURS
        missing = [d for d in b["needs"] if not sufficiency.ready(d, matrix)]
        dup = blocked_duplicate(b["family"], b["mechanism"], data_fingerprint(b["needs"], matrix), rows)
        status = "BLOCKED: DUPLICATE OF A FAILED EXPERIMENT" if dup else "WAITING FOR DATA" if missing else "READY"
        fam = post.get(b["family"], {})
        why = (f"family '{b['family']}': {fam.get('failed', 0)} failed, {fam.get('leads', 0)} lead(s) so far, chance of surviving {p:.0%}; "
               f"worth about Rs {b['size_r'] * RISK_BUDGET * TRADES_A_YEAR:,.0f} a year if true; distinctness {b['distinct']:.1f}; "
               f"cost {b['hours']:g} h" + (f" and {b['credits']} credits" if b["credits"] else ""))
        ideas.append({"id": b["id"], "family": b["family"], "mechanism": b["mechanism"], "status": status, "waiting_for": missing,
                      "score": 0.0 if status != "READY" else round(value / cost, 1), "score_if_released": round(value / cost, 1),
                      "expected_value_rupees": round(value), "cost_hours": b["hours"], "credits": b["credits"], "p_survives": round(p, 3),
                      "runs": b["runs"], "why": why})
        for d in missing:
            release.setdefault(d, []).append((b["id"], value, b["credits"]))
    ideas.sort(key=lambda r: (-r["score"], -r["score_if_released"], r["id"]))
    datasets = []
    for d, items in release.items():
        row = next((r for r in matrix if r["dataset"] == d), {})
        credits = max((c for _, _, c in items), default=0)
        value = sum(v for _, v, _ in items)
        datasets.append({"dataset": d, "releases": [i for i, _, _ in items], "value_released_rupees": round(value), "credits": credits,
                         "value_per_credit": round(value / credits, 1) if credits else None, "lawful_source": row.get("lawful_source", ""),
                         "state": row.get("state", ""), "blocked_on": row.get("blocked_on", ""),
                         "obtainable": bool(credits) and row.get("state") not in ("UNAVAILABLE", "QUARANTINED")})
    datasets.sort(key=lambda r: (not r["obtainable"], -(r["value_per_credit"] or 0.0), r["dataset"]))
    return {"schema": "research-allocator/1", "built_utc": datetime.now(timezone.utc).isoformat(), "ideas": ideas, "datasets": datasets,
            "families": {k: {a: (round(v, 3) if isinstance(v, float) else v) for a, v in f.items()} for k, f in sorted(post.items())},
            "experiments_remembered": len(rows),
            "rule": "Score = chance of surviving x rupees a year if true x distinctness, per compute hour (100 credits = one hour). "
                    "A family's chance falls with every failure. A failed experiment is not repeated on the same data."}


def next_ready(n: int = 3) -> list[dict]:
    return [i for i in queue()["ideas"] if i["status"] == "READY"][:n]


def desk_view() -> dict:
    try:
        q = queue()
    except Exception as exc:
        return {"available": False, "text": f"Allocator unavailable ({type(exc).__name__})."}
    return {"available": True, "ideas": q["ideas"][:8], "datasets": q["datasets"][:6], "families": q["families"],
            "experiments_remembered": q["experiments_remembered"], "rule": q["rule"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    q = queue()
    if a.write:
        SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
        SNAPSHOT.write_text(json.dumps(q, indent=1), encoding="utf-8")
    for i in q["ideas"]:
        print(f"{i['score']:>10.1f}  {i['status']:<42s} {i['id']:<22s} p={i['p_survives']:.2f}  {i['waiting_for']}")
    for d in q["datasets"]:
        print(f"   dataset {d['dataset']:<22s} releases {d['releases']} value/credit {d['value_per_credit']} obtainable={d['obtainable']}")
