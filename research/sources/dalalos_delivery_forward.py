"""Forward delivery collection for the 200 most liquid NSE stocks (owner authorization, 18 Dec 2026).

Hard monthly cap 500 credits (``research.sources.dalalos_client``, monthly ledger ``dalalos-forward-delivery``).
Collection only: no prediction, no lane, no BUY. NSE is never contacted (D2 is not widened).

Per session:
- **target session:** the latest NSE session that has closed (data/nse_holidays.json; a year missing from the
  calendar fails closed);
- **universe:** the top 200 eligible names by ``turnover_med_20_lacs`` in the latest Upstox collector freeze at
  selection time; selected once per calendar quarter, written once, with the freeze's sha256;
- **acceptance:** every ``/quotes`` row must carry ``as_of == target`` and a non-null ``deliv_pct``; a batch whose
  ``as_of`` is earlier means "not yet published" and the attempt stops (nothing stored);
- **finality check:** one name a day (rotating) is compared with ``/security-history`` for the same trade date;
  a difference > 0.01 pp rejects the whole session for this attempt (a later attempt may retry);
- **write-once:** an accepted session file is never rewritten; ``fetched_at`` records publication timing.
"""
from __future__ import annotations

import json
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))
MONTHLY_CAP = 500
SESSION_CREDIT_GUARD = 30           # never spend more than this on one session (all attempts)
BATCH = 20
CLOSE_READY = time(18, 0)           # a session counts as closed for collection from 18:00 IST
REPO = Path(__file__).resolve().parents[2]
ROOT = Path("/Users/apple/QuantTermResearch/delivery-forward")
LEDGER_DIR = Path("/Users/apple/QuantTermResearch/dalalos-forward-delivery")
FREEZES = Path("/Users/apple/QuantTermResearch/prospective-upstox/freezes")


def holidays(path: Path = REPO / "data" / "nse_holidays.json") -> set[str]:
    return set(json.loads(path.read_text()))


def target_session(now: datetime, hol: set[str]) -> str:
    now = now.astimezone(IST)
    d = now.date() if now.time() >= CLOSE_READY else now.date() - timedelta(days=1)
    for _ in range(15):
        if str(d.year) not in {h[:4] for h in hol}:
            raise RuntimeError(f"no NSE holiday calendar for {d.year}: fails closed")
        if d.weekday() < 5 and d.isoformat() not in hol:
            return d.isoformat()
        d -= timedelta(days=1)
    raise RuntimeError("no session found in 15 days")


def select_universe(root: Path, session: str, freezes: Path = FREEZES, n: int = 200) -> dict:
    q = f"{session[:4]}Q{(int(session[5:7]) - 1) // 3 + 1}"
    f = root / "universe" / f"{q}.json"
    if f.exists():
        return json.loads(f.read_text())
    cands = sorted(p for p in freezes.glob("*.json") if p.stem <= session)
    if not cands:
        raise RuntimeError("no collector freeze to select from")
    src = cands[-1]
    import hashlib
    raw = src.read_bytes()
    rows = [r for r in json.loads(raw)["rows"] if r.get("eligible")]
    rows = [r for r in rows if (r.get("features") or {}).get("turnover_med_20_lacs") is not None]
    rows.sort(key=lambda r: (-float(r["features"]["turnover_med_20_lacs"]), r["symbol"]))
    sel = {"quarter": q, "selected_from": src.name, "freeze_sha256": hashlib.sha256(raw).hexdigest(),
           "rule": "top 200 eligible names by turnover_med_20_lacs in the latest Upstox freeze; ties by symbol",
           "symbols": [r["symbol"] for r in rows[:n]], "selected_at": datetime.now(IST).isoformat()}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(sel, indent=1))
    return sel


def _rows(js) -> list:
    d = js.get("data", js) if isinstance(js, dict) else {}
    return d if isinstance(d, list) else ((d.get("results") or []) if isinstance(d, dict) else [])


def collect(client, root: Path, *, now: datetime | None = None, hol: set[str] | None = None,
            freezes: Path = FREEZES) -> dict:
    now = now or datetime.now(IST)
    hol = hol if hol is not None else holidays()
    session = target_session(now, hol)
    out = root / "sessions" / f"{session}.json"
    if out.exists():
        return {"session": session, "status": "ALREADY_COLLECTED"}
    state_f = root / "state.json"
    state = json.loads(state_f.read_text()) if state_f.exists() else {}
    spent_s = int(state.get(session, {}).get("credits", 0))
    if spent_s + BATCH // 10 > SESSION_CREDIT_GUARD:
        return {"session": session, "status": "SESSION_GUARD", "credits": spent_s}
    uni = select_universe(root, session, freezes)
    syms = uni["symbols"]
    accepted, start = {}, client.spent()
    status = "ACCEPTED"
    for i in range(0, len(syms), BATCH):
        chunk = syms[i:i + BATCH]
        st, js, _ = client.get("/quotes", {"symbols": ",".join(chunk)}, worst_case=(len(chunk) + 9) // 10)
        if st != 200:
            status = f"HTTP_{st}"
            break
        rows = _rows(js)
        stale = [r for r in rows if str(r.get("as_of") or "")[:10] != session]
        if stale and len(stale) == len(rows):
            status = "NOT_PUBLISHED"
            break
        for r in rows:
            q = r.get("quote") or {}
            sym = str(q.get("nse_symbol") or r.get("query") or "").upper()
            if str(r.get("as_of") or "")[:10] == session and q.get("deliv_pct") is not None:
                accepted[sym] = {"deliv_pct": float(q["deliv_pct"]), "volume": q.get("volume"), "isin": q.get("isin")}
    verify = None
    if status == "ACCEPTED" and accepted:
        probe = sorted(accepted)[date.fromisoformat(session).toordinal() % len(accepted)]
        st, js, _ = client.get(f"/security-history/{probe}", {"series": "EQ", "from": session, "to": session,
                                                             "fields": "trade_date,series,deliv_qty,deliv_pct"}, worst_case=1)
        hist = [r for r in _rows(js) if str(r.get("trade_date"))[:10] == session and r.get("series") == "EQ"]
        ok = bool(hist) and hist[0].get("deliv_pct") is not None and abs(float(hist[0]["deliv_pct"]) - accepted[probe]["deliv_pct"]) <= 0.01
        verify = {"symbol": probe, "quote": accepted[probe]["deliv_pct"], "history": hist[0].get("deliv_pct") if hist else None, "ok": ok}
        if not ok:
            status = "FINALITY_UNVERIFIED"
    spent = client.spent() - start
    state[session] = {"credits": spent_s + spent, "attempts": int(state.get(session, {}).get("attempts", 0)) + 1,
                      "last_status": status, "last_attempt": now.isoformat()}
    root.mkdir(parents=True, exist_ok=True)
    from core.atomic_io import atomic_write_text as _aw
    _aw(state_f, json.dumps(state, indent=1))
    result = {"session": session, "status": status, "accepted": len(accepted), "universe": len(syms),
              "credits": spent, "verify": verify}
    if status == "ACCEPTED":
        from core.atomic_io import atomic_write_text
        out.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(out, json.dumps({"session": session, "fetched_at": now.isoformat(),
                                           "universe_quarter": uni["quarter"], "universe_freeze_sha256": uni["freeze_sha256"],
                                           "finality_check": verify, "missing": sorted(set(syms) - set(accepted)),
                                           "rows": accepted}, indent=0))
    return result


def main(argv=None) -> int:
    from research.sources.dalalos_client import Client
    c = Client(LEDGER_DIR, cap=MONTHLY_CAP, cap_period="month")
    try:
        r = collect(c, ROOT)
    except Exception as exc:                       # cap reached, calendar missing, network: logged, fails closed
        r = {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}
    r["at"] = datetime.now(IST).isoformat()
    ROOT.mkdir(parents=True, exist_ok=True)
    with open(ROOT / "ticks.jsonl", "a") as fh:
        fh.write(json.dumps(r) + "\n")
    print(json.dumps(r))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
