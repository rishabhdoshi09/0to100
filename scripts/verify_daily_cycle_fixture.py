#!/usr/bin/env python3
"""End-to-end daily cycle on the isolated SYNTHETIC fixture runtime. TEST_FIXTURE evidence, never product evidence.

    QT_RUNTIME_ROOT=/root/qt_bench PYTHONPATH=. python scripts/verify_daily_cycle_fixture.py [--symbols 2000]

scan -> decision funnel -> daily desk (top five, states, lanes) -> freeze scorecard once -> alert once -> settle.
"""
from __future__ import annotations

import argparse
import json
import os
import time


class _Notifier:
    def __init__(self):
        self.seen: set[str] = set()
        self.sent = 0

    def notify_daily_desk(self, desk):
        if desk["session"] in self.seen:
            return {"sent": False, "reason": "already_sent"}
        self.seen.add(desk["session"])
        self.sent += 1
        return {"sent": True}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", type=int, default=2000)
    a = ap.parse_args()
    root = (os.environ.get("QT_RUNTIME_ROOT") or "").strip()
    if not root or os.path.realpath(root).startswith(os.path.realpath(os.path.dirname(os.path.dirname(__file__))) + os.sep):
        raise SystemExit("QT_RUNTIME_ROOT must be an isolated fixture runtime outside the checkout")
    from data import egress_guard
    egress_guard.install()
    from data import bhavcopy_store as BS
    from product import daily_desk, selection_scorecard
    from product.decision_funnel import build_funnel
    from scan.market_scan_service import run_whole_market_scan

    BS.build_from_local()
    syms = sorted(BS.store_symbols())[: a.symbols]
    if not syms:
        raise SystemExit("fixture store is empty: seed it with scripts/seed_replay_store.py first")
    t = time.perf_counter()
    report = run_whole_market_scan(universe_provider=lambda: {s: s for s in syms}, save=False)
    scan_s = time.perf_counter() - t
    scan = dict(getattr(report, "payload", {}) or {})
    funnel = build_funnel(scan)
    t = time.perf_counter()
    desk = daily_desk.collect(scan=scan, funnel=funnel)
    desk_s = time.perf_counter() - t
    notifier = _Notifier()
    first = daily_desk.on_scan(scan, notifier=notifier)
    second = daily_desk.on_scan(scan, notifier=notifier)
    settle = selection_scorecard.settle_from_store()
    cards = desk["top_five"]["cards"]
    checks = {
        "scan_completed": bool(scan.get("records") is not None and scan.get("coverage")),
        "funnel_reconciled": bool(funnel.get("reconciled")),
        "top_five_at_most_five": len(cards) <= 5,
        "every_card_has_a_known_state": all(c["decision_state"] in daily_desk.STATES for c in cards),
        "no_probability_or_expectancy_on_exploration": all(
            not c["probability"]["available"] and not c["expectancy"]["available"] for c in cards if c["lane"] == "EXPLORATION"),
        "risk_within_one_percent_and_ten_percent_name": all(
            (c["rupee_risk"] or 0) <= desk["capital"] * 0.01 + 1 and (c["capital"] or 0) <= desk["capital"] * 0.10 + 1 for c in cards),
        "every_rejection_has_a_reason": all(r.get("reason") for r in desk["top_five"]["rejected"]),
        "validated_lane_empty": desk["lanes"]["VALIDATED"]["strategies"] == [],
        "scorecard_frozen_once": bool(first.get("freeze", {}).get("frozen")) or first.get("freeze", {}).get("reason") == "ALREADY_FROZEN",
        "second_freeze_refused": second.get("freeze", {}).get("reason") == "ALREADY_FROZEN",
        "alert_sent_once": notifier.sent == 1,
        "settle_never_raises": "error" not in settle,
        "live_locked": desk["live_trading"] == "LOCKED",
    }
    out = {"evidence_class": "TEST_FIXTURE", "symbols": len(syms), "session": desk["session"], "scan_seconds": round(scan_s, 2),
           "desk_seconds": round(desk_s, 3), "funnel_state": funnel.get("state"), "statuses": funnel.get("statuses"),
           "day_state": desk["day_state"], "top_five": [(c["rank"], c["symbol"], c["lane"], c["decision_state"],
                                                         c["exploration_rank"]["score"] if c.get("exploration_rank") else None)
                                                        for c in cards],
           "rejected": len(desk["top_five"]["rejected"]), "settle": settle, "checks": checks,
           "passed": sum(checks.values()), "failed": [k for k, v in checks.items() if not v]}
    print(json.dumps(out, indent=1, default=str))
    return 0 if not out["failed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
