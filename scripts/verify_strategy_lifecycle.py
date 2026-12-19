#!/usr/bin/env python3
"""Verify that each strategy family runs end to end as software: predict, settle, learn, influence.

    python scripts/verify_strategy_lifecycle.py

Runs the repository's own lifecycle tests on synthetic FIXTURE data and writes
<runtime>/research/strategy_lifecycle_verification.json for the daily desk. A pass here means SOFTWARE FUNCTIONING.
It is never statistical proof: that comes only from each strategy's registered test on real outcomes.
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

STAGES = {
    "V4-R2c": ["tests/test_shadow_research_v4.py"],
    "V5-N1/N2/N4": ["tests/test_shadow_research_v5.py"],
    "V6": ["tests/test_shadow_research_v6.py"],
    "H-TOM-01": ["tests/test_tom_shadow.py", "tests/test_turn_of_month.py"],
    "SCANNER-SETUPS": ["tests/test_decision_funnel.py", "tests/test_forward_prediction.py", "tests/test_daily_desk.py"],
    "INDEX-FNO-DIRECTIONAL": ["tests/test_fno_full_lifecycle.py", "tests/test_fno_index_paper_policy.py"],
    "CHAMPION-CHALLENGER": ["tests/test_champion_challenger.py", "tests/test_challenger_learning.py",
                            "tests/test_evolution_shadow_batch.py"],
    "NATIVE-LEARNING-LOOP": ["tests/test_native_lifecycle_e2e.py", "tests/test_prospective_shadow_research.py"],
    "ALR-L1": ["tests/test_adaptive_service_and_desk.py", "tests/test_alpha_discovery_release.py"],
}


def main() -> int:
    from core.runtime_paths import runtime_root
    results: dict[str, str] = {}
    detail: dict[str, dict] = {}
    for sid, files in STAGES.items():
        present = [f for f in files if (ROOT / f).exists()]
        if not present:
            results[sid] = "NOT VERIFIED HERE"
            continue
        run = subprocess.run([sys.executable, "-m", "pytest", *present, "-q", "-p", "no:cacheprovider"],
                             cwd=ROOT, capture_output=True, text=True)
        tail = (run.stdout.strip().splitlines() or [""])[-1]
        results[sid] = "FUNCTIONING (fixture tests pass)" if run.returncode == 0 else "FAILING"
        detail[sid] = {"files": present, "exit": run.returncode, "summary": tail}
        print(f"{results[sid]:34s} {sid:24s} {tail}")
    passed = sum(1 for v in results.values() if v.startswith("FUNCTIONING"))
    failed = sum(1 for v in results.values() if v == "FAILING")
    out = {**results, "default": "NOT VERIFIED HERE", "run_at": datetime.now(timezone.utc).isoformat(),
           "passed": passed, "failed": failed, "source": "scripts/verify_strategy_lifecycle.py (synthetic fixtures)",
           "detail": detail}
    target = runtime_root() / "research" / "strategy_lifecycle_verification.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    from core.atomic_io import atomic_write_text
    atomic_write_text(target, json.dumps(out, indent=1))
    print(f"LIFECYCLE passed={passed} failed={failed} -> {target}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
