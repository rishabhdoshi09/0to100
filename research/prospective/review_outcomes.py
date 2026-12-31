"""Descriptive follow-up for company reviews. No inference, tuning or promotion."""
from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from statistics import mean

from core.atomic_io import atomic_write_text
from research.sources.upstox_fundamentals import IST
from research.prospective import decision_sheet as sheet, shadow, shadow_upstox
from research.prospective.company_review import SCHEMA, clock, number


def follow_up(collector_root, ledger_root, out_root, session):
    c, ledger = Path(collector_root), Path(ledger_root)
    freeze, pred, spec, digest, published = sheet._inputs(c, ledger, session)
    if shadow_upstox._rehearsal(c):
        raise ValueError("rehearsal excluded")
    review, sealed = sheet.verify_review(Path(out_root) / "reviews", session)
    if (review["review_schema"] != SCHEMA or review["session"] != session
            or review["prediction_sha256"] != digest or review["features_as_of"] != pred["features_as_of"]
            or not clock(freeze["committed_at"]) == clock(review["features_as_of"])
            <= clock(pred["computed_at"]) <= published <= clock(review["recorded_at"]) <= sealed):
        raise ValueError("review lineage mismatch")
    report = {"session": session, "label": "DESCRIPTIVE ONLY", "candidates": {}}
    for cid, candidate in spec["candidates"].items():
        model = pred["models"].get(cid, {})
        if model.get("status") != "PREDICTED":
            continue
        h = int(candidate["horizon"])
        item = report["candidates"][cid] = {"status": "PENDING", "horizon": h}
        path = c / "outcomes" / session / f"h{h:02d}.json"
        if not path.exists():
            continue
        outcome = json.loads(path.read_bytes())
        window = outcome.get("window", [])
        if (h in pred["outcomes_present_at_prediction"] or outcome.get("status") != "MATURED"
                or outcome.get("session") != session or outcome.get("horizon") != h
                or outcome.get("freeze_sha256") != pred["freeze_sha256"]
                or not shadow_upstox._verified_formation(c, session, pred["freeze_sha256"], window, h)
                or sealed >= shadow._cutoff(window[0])):
            item["status"] = "INADMISSIBLE"
            continue
        rows = {r["isin"]: r for r in outcome["rows"]}
        book = model["book"]
        if len(rows) != len(outcome["rows"]) or not book or len(set(book)) != len(book):
            raise ValueError("invalid outcome or portfolio identities")
        missing = [i for i in book if rows.get(i, {}).get("status") != "OK"
                   or number(rows[i].get("gross")) is None]
        if missing:
            item.update(status="INCOMPLETE", unresolved=missing)
            continue
        # Never drop a loser or fill a missing name with cash. Charge the same
        # slot cost used at decision time, independently of collector defaults.
        net = {i: number(rows[i]["gross"]) - sheet.ROUND_TRIP for i in book}
        groups = {}
        for isin, ret in net.items():
            state = review["company_reviews"][isin]["state"]
            groups.setdefault(state, []).append(ret)
        baseline = mean(net.values())
        item.update(status="OBSERVED", book_net=baseline, round_trip=sheet.ROUND_TRIP,
                    groups={s: {"names": len(v), "mean_net": mean(v), "vs_book": mean(v) - baseline}
                            for s, v in groups.items()})
    return report


def daily(collector_root, ledger_root, out_root, intel_root):
    """Review today's shadow book and refresh one status per previously sealed session.

    Run after the research ledger publishes. A missed day never becomes a
    retrospective review. Older outcomes can still settle without today's file.
    """
    out = Path(out_root)
    today = datetime.now(IST).date().isoformat()
    status = "AWAITING_PREDICTION"
    if (Path(ledger_root) / "predictions" / f"{today}.json").is_file():
        sheet.write(collector_root, ledger_root, out, today, intel_root=intel_root)
        status = "RECORDED"
    summary = {"session": today, "status": status, "sessions": {}, "errors": {}}
    for p in sorted((out / "reviews").glob("*.json")):
        try:
            if date.fromisoformat(p.stem).isoformat() != p.stem or p.stem > today:
                raise ValueError("invalid review date")
            summary["sessions"][p.stem] = follow_up(collector_root, ledger_root, out, p.stem)
        except (OSError, KeyError, ValueError, TypeError) as error:
            summary["errors"][p.stem] = type(error).__name__
    if summary["sessions"] or summary["errors"]:
        atomic_write_text(out / "review_status.json", json.dumps(summary, sort_keys=True, allow_nan=False))
    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("collector-root", "ledger-root", "out-root"):
        parser.add_argument("--" + arg, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--session")
    mode.add_argument("--intel-root", help="Daily mode, after the research ledger has published")
    args = vars(parser.parse_args())
    if args["session"]:
        args.pop("intel_root")
        result = follow_up(**args)
    else:
        args.pop("session")
        result = daily(**args)
    print(json.dumps(result, indent=2, allow_nan=False))
    if result.get("errors"):
        raise SystemExit(1)
