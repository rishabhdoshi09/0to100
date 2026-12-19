"""One-symbol cloud pilot. Offline plan by default. No data promoted here."""
import argparse
import fcntl
import json
import math
import os
import re
import sys
from datetime import date, datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.credit_ledger import SharedLedger, CLOUD_TOTAL_CAP


def requests_for(symbol, start, end, days):
    if not re.fullmatch(r"[A-Z0-9&-]{1,24}", symbol):
        raise ValueError("Invalid EQ symbol")
    if not date.fromisoformat(start) <= date.fromisoformat(end) <= date(2025, 10, 31):
        raise ValueError("History must end before the holdout")
    if not 1 <= days <= 30:
        raise ValueError("Use a short participant snapshot")
    period = {"from": start, "to": end}
    return [
        ("delivery", "/security-history/" + symbol,
         dict(period, series="EQ", fields="trade_date,series,volume,deliv_qty,deliv_pct")),
        ("cash", "/market-fii-dii-flow", period),
        ("participant", "/fo-participant-activity", {"days": days}),
    ]


def validate(kind, params, response):
    """Initial shape and consistency checks. All passing rows remain quarantined."""
    data = response["data"]
    rows = data if isinstance(data, list) else data["results"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("Empty batch")
    seen = set()
    for r in rows:
        d = date.fromisoformat(r["trade_date"])
        client = ""
        if kind == "participant":
            if d < date(2026, 12, 1) or d > datetime.now(timezone.utc).date():
                raise ValueError("Outside forward window")
            client = r["client_type"].strip().upper()
            if client not in {"FII", "DII", "CLIENT", "PRO", "TOTAL"}:
                raise ValueError("Unknown participant")
            for field in ("fut_idx_long", "fut_idx_short"):
                value = r["oi"][field]
                if type(value) is not int or value < 0:
                    raise ValueError("Bad participant OI")
        elif not date.fromisoformat(params["from"]) <= d <= date.fromisoformat(params["to"]):
            raise ValueError("Out of period")
        elif kind == "delivery":
            qty, vol, pct = (float(r[k]) for k in ("deliv_qty", "volume", "deliv_pct"))
            if (r["series"] != "EQ" or not 0 < vol < math.inf or not 0 <= qty <= vol
                    or not 0 <= pct <= 100 or abs(100 * qty / vol - pct) > .011):
                raise ValueError("Inconsistent delivery")
        elif kind == "cash":
            for group in ("fii", "dii"):
                b, s, n = (float(r[group + "_" + k]) for k in ("buy", "sell", "net"))
                if not (b >= 0 and s >= 0 and abs(b - s - n) <= .021):
                    raise ValueError("Invalid cash flow")
        else:
            raise ValueError("Unknown batch")
        if (d, client) in seen:
            raise ValueError("Duplicate observation")
        seen.add((d, client))
    if kind == "participant" and any((d, c) not in seen for d, _ in seen for c in ("FII", "DII", "CLIENT", "PRO")):
        raise ValueError("Incomplete participant snapshot")
    return len(seen)


def plan(ledger, batch, maximum):
    if type(maximum) is not int or maximum < 1:
        raise ValueError("Require verified positive credit ceiling per call")
    pending = 0
    result = []
    for kind, path, params in batch:
        decision = ledger.authorise(path, params, pending + maximum)
        result.append(dict(dataset=kind, path=path, params=params, action=decision.action, reason=decision.reason))
        if decision.may_buy:
            pending += maximum
    return result


def pilot(root, batch, maximum, key):
    """Run only with owner authorisation, permitted private storage and exclusive access."""
    from research.sources.dalalos_client import Client
    ledger = SharedLedger(root, "cloud")
    if not key or not ledger.imported_from_other():
        raise ValueError("Secure key and imported Mac ledgers required")
    with (root / ".pilot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = json.loads((root / "last_import.json").read_text())
        stamp = datetime.fromisoformat(report["exported_at"].replace("Z", "+00:00"))
        if (report["from"] != "mac" or not report["ledgers"]
                or not 0 <= (datetime.now(timezone.utc) - stamp).total_seconds() <= 86400
                or any(v["unreadable"] for v in report["ledgers"].values())):
            raise ValueError("Refresh and reconcile the Mac export")
        marker = root / ".pilot-pending"
        if marker.exists() or not all(r["action"] == "BUY" for r in plan(ledger, batch, maximum)):
            raise ValueError("Resolve prior request, restore copy or reconcile budget first")
        client = Client(root / "dalalos-cloud-pilot", CLOUD_TOTAL_CAP, cap_period="lifetime", root=root, _key=key)
        for kind, path, params in batch:
            if not ledger.authorise(path, params, maximum).may_buy:
                raise ValueError("Shared ledger blocked purchase")
            with marker.open("x") as f:
                json.dump([kind, path, params], f)
                f.flush()
                os.fsync(f.fileno())
            status, body, row = client.get(path, params, worst_case=maximum)
            if status != 200 or row["credits_basis"] not in {"header", "meta"} or not 0 <= row["credits"] <= maximum:
                raise ValueError("Reconcile response and debit before retrying")
            count = validate(kind, params, body)
            print(kind, "QUARANTINED", count, row["sha256"], row["credits"])
            marker.unlink()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--symbol", default="RELIANCE")
    p.add_argument("--start", default="2025-10-01")
    p.add_argument("--end", default="2025-10-31")
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--max-credits-per-call", type=int, required=True)
    p.add_argument("--dataset", choices=["cash", "participant", "delivery"])
    p.add_argument("--authorised-exclusive-pilot", action="store_true")
    a = p.parse_args()
    batch = [r for r in requests_for(a.symbol, a.start, a.end, a.days) if not a.dataset or a.dataset == r[0]]
    print(json.dumps(plan(SharedLedger(a.root, "cloud"), batch, a.max_credits_per_call), indent=2))
    if a.authorised_exclusive_pilot:
        if not a.root.is_absolute() or Path(__file__).resolve().parents[1] in a.root.resolve().parents or a.root.resolve() == Path(__file__).resolve().parents[1]:
            p.error("Use an absolute private directory outside the repository")
        os.umask(0o077)
        pilot(a.root, batch, a.max_credits_per_call, os.environ.get("DALALOS_API_KEY"))


if __name__ == "__main__":
    main()
