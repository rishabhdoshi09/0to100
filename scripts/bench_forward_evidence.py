"""Measure the forward evidence ledger's cost for one paper cycle (synthetic data, isolated temp directory).

    PYTHONPATH=<repo> python scripts/bench_forward_evidence.py [--rows 9000] [--cycle 90]

Builds a ledger shaped like production (default ~9,000 frozen rows, ~2 KB each, ~20 MB) and freezes one cycle of
rejections through ``freeze_cycle``, then settles a batch through ``attach_settlements``. Reports wall time, peak
Python memory (tracemalloc), ledger reads, bytes read and written on the ledger's directory, and block I/O. No
network, no runtime root: everything lives in a temporary directory that is removed afterwards.
"""
from __future__ import annotations

import argparse
import builtins
import io
import json
import os
import resource
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path


def _row(i: int, day: str) -> dict:
    return {"symbol": f"SYM{i:04d}", "decision": "WATCH", "reason_code": "LOW_QUALITY_SETUP", "detail": "tier=watch is not auto-enter",
            "tier": "watch", "entry_state": "watch", "setup_label": "Watch", "sector": "-", "primary_thesis": "Trend pullback",
            "selection_score": -19.68, "policy_effect": "BLOCK", "entry": 267.0, "stop": 247.3, "target": 306.3, "group": "REJECTED",
            "why": {"title": "WHY BOT DID NOT TAKE THIS", "plus": ["3 evidence families", "trend pass"],
                    "minus": ["tier watch is not auto-enter", "learned policy BLOCK", "missing sector", "missing due_diligence"],
                    "action": "Watch only - not an auto-enter tier"},
            "breakdown": {"parts": [{"key": f"k{j}", "points": j * 1.5, "source": "x" * 40} for j in range(8)]},
            "evidence_fingerprint": f"{i:064x}", "freeze_id": f"frz-{day}-{i}", "rules_hash": "9088d25b0ee90a5b"}


class Meter:
    """Counts whole-ledger reads, rewrites and appends through the interpreter's audit hook ("open" events cover
    builtins.open, Path.read_text, os.open and the atomic writer's temporary files), and the bytes they move: a full
    read moves the ledger's size at that moment, a rewrite its size after the write, an append the file growth."""

    def __init__(self, ledger: Path):
        self.ledger, self.dir = ledger, str(ledger.parent)
        self.full_reads = self.rewrites = self.appends = 0
        self.bytes_read = self.bytes_written = 0
        self._last = 0

    def _size(self) -> int:
        try:
            return self.ledger.stat().st_size
        except OSError:
            return 0

    def install(self):
        meter = self

        def hook(event, args):
            if event != "open" or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
                return
            name = os.fsdecode(args[0])
            if not name.startswith(meter.dir) or name.endswith(".lock"):
                return
            mode = args[1] if len(args) > 1 and isinstance(args[1], str) else ""
            flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
            writing = any(c in mode for c in "wax+") or bool(flags & (os.O_WRONLY | os.O_RDWR))
            if not writing and name == str(meter.ledger):
                meter.full_reads += 1
                meter.bytes_read += meter._size()
            elif writing and flags & os.O_APPEND and name == str(meter.ledger):
                meter.appends += 1
            elif writing and name != str(meter.ledger):
                meter.rewrites += 1                               # the atomic writer's temporary copy of the ledger
        sys.addaudithook(hook)
        self._last = self._size()
        return self

    def settle(self, rewrites_before: int, appends_before: int):
        """Attribute bytes written once an operation finished (sizes are only known afterwards)."""
        size = self._size()
        new_rewrites = self.rewrites - rewrites_before
        if new_rewrites:
            self.bytes_written += new_rewrites * size             # each rewrite wrote (about) the whole ledger
        elif self.appends > appends_before:
            self.bytes_written += size - self._last
        self._last = size


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=9000)
    ap.add_argument("--cycle", type=int, default=90)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "product"
        d.mkdir()
        ledger = d / "forward_evidence.jsonl"
        os.environ["QT_FORWARD_LEDGER"] = str(ledger)
        os.environ["QT_EVIDENCE_PROVENANCE"] = "TEST_FIXTURE"
        from product import forward_evidence as FE
        per_row = not hasattr(FE, "_append_rows")                 # the pre-22-Dec module rewrote the ledger per row
        rows = []
        for i in range(args.rows):
            r = _row(i, "2026-12-01")
            rows.append({"schema_version": 1, "decision_id": f"2026-12-01|SYM{i:04d}|REJECTED|LOW_QUALITY_SETUP|seed", "cycle_id": "seed",
                         "provenance": "TEST_FIXTURE", "symbol": r["symbol"], "decision_timestamp": "2026-12-01T04:00:00+00:00",
                         "market_timestamp": "2026-12-01", "why": r["why"], "reason_code": r["reason_code"], "group": "REJECTED",
                         "entry": r["entry"], "stop": r["stop"], "target": r["target"], "later_outcome": None,
                         "prediction": FE.prediction_snapshot(r, now="2026-12-01T04:00:00+00:00"), "pit_proof": {"as_of": "2026-12-01"},
                         "breakdown": r["breakdown"]})
        ledger.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
        size0 = ledger.stat().st_size
        cycle = {"as_of": "2026-12-21", "rules_hash": "9088d25b0ee90a5b", "cycle_id": "bench-cycle",
                 "rejections": [_row(i, "2026-12-21") for i in range(args.cycle)]}
        meter = Meter(ledger).install()
        calls = {"load_ledger": 0}
        real_load = FE.load_ledger

        def counted_load(*a, **k):
            calls["load_ledger"] += 1
            return real_load(*a, **k)
        FE.load_ledger = counted_load
        ru0 = resource.getrusage(resource.RUSAGE_SELF)
        tracemalloc.start()
        t0 = time.perf_counter()
        if per_row:                                               # the old code wrote once per row: attribute per call
            out = {"written": 0, "skipped_duplicates": 0}
            real_fo = FE.freeze_observation

            def fo(*a, **k):
                rb, ab = meter.rewrites, meter.appends
                res = real_fo(*a, **k)
                meter.settle(rb, ab)
                return res
            FE.freeze_observation = fo
            out = FE.freeze_cycle(cycle)
            FE.freeze_observation = real_fo
        else:
            rb, ab = meter.rewrites, meter.appends
            out = FE.freeze_cycle(cycle)
            meter.settle(rb, ab)
        t_freeze = time.perf_counter() - t0
        _, peak_freeze = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        r_freeze, w_freeze, lr_freeze = meter.bytes_read, meter.bytes_written, calls["load_ledger"]
        fr_freeze, rw_freeze, ap_freeze = meter.full_reads, meter.rewrites, meter.appends
        items = [{"decision_id": f"2026-12-01|SYM{i:04d}|REJECTED|LOW_QUALITY_SETUP|seed", "classification": "MISSED_WINNER",
                  "counterfactual_R": 0.5, "eval_spec": "sim:h10:be2:gap"} for i in range(args.cycle)]
        t1 = time.perf_counter()
        rb, ab = meter.rewrites, meter.appends
        found = FE.attach_settlements(items)
        meter.settle(rb, ab)
        t_settle = time.perf_counter() - t1
        _, peak_settle = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        ru1 = resource.getrusage(resource.RUSAGE_SELF)
        rows_after = len(real_load())
        report = {
            "module": FE.__file__, "ledger_rows_before": args.rows, "ledger_bytes_before": size0, "cycle_rows": args.cycle,
            "freeze_cycle": {"written": out["written"], "skipped": out["skipped_duplicates"], "seconds": round(t_freeze, 3),
                             "load_ledger_calls": lr_freeze, "full_ledger_reads": fr_freeze, "full_rewrites": rw_freeze,
                             "appends": ap_freeze, "bytes_read": r_freeze, "bytes_written": w_freeze,
                             "peak_python_mb": round(peak_freeze / 2**20, 1)},
            "attach_settlements": {"settled": len(found), "seconds": round(t_settle, 3),
                                   "full_ledger_reads": meter.full_reads - fr_freeze, "full_rewrites": meter.rewrites - rw_freeze,
                                   "bytes_read": meter.bytes_read - r_freeze, "bytes_written": meter.bytes_written - w_freeze,
                                   "peak_python_mb": round(peak_settle / 2**20, 1)},
            "block_io": {"in": ru1.ru_inblock - ru0.ru_inblock, "out": ru1.ru_oublock - ru0.ru_oublock},
            "ledger_rows_after": rows_after,
        }
        print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
