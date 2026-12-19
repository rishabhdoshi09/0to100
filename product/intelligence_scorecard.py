"""Intelligence scorecard: is the system getting better at deciding, measured over time.

Three sections that are never combined:
  FORWARD    real sessions: forward-shadow cohorts settled from official bars, and observed paper trades.
  REPLAY     the historical simulation recorded with this release (docs/research/alpha_release_2026-12).
  SYNTHETIC  the synthetic laboratory's measurements (engineering only, never market evidence).

Measures: prediction accuracy, calibration, top-five uplift, net expectancy, adaptation delay, false discoveries,
drawdown, learning contribution and data quality. ``record()`` appends one row a day to a history that survives
restarts; ``summary()`` is what the desk shows.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping

RELEASE = Path(__file__).resolve().parents[1] / "docs" / "research" / "alpha_release_2026-12"
RISK_BUDGET = 50_000.0
EMPTY = "not measurable yet"


def history_path() -> Path:
    from core.runtime_paths import logs_dir
    return logs_dir() / "adaptive" / "scorecard.jsonl"


def _read(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _history(path: Path | None = None) -> list[dict]:
    out = []
    try:
        for line in (path or history_path()).read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    except OSError:
        pass
    return out


def _drawdown(values: list[float]) -> float:
    peak = total = worst = 0.0
    for v in values:
        total += v
        peak = max(peak, total)
        worst = max(worst, peak - total)
    return worst


def forward(adaptive: Mapping[str, Any] | None) -> dict:
    """Forward measures from the adaptive service's settled cohorts. Empty until ten sessions after the first scan."""
    a = dict(adaptive or {})
    fwd = dict(a.get("forward") or {})
    n = int(fwd.get("sessions_settled") or 0)
    out: dict[str, Any] = {"evidence": "FORWARD SHADOW AND OBSERVED PAPER", "sessions_settled": n}
    if not n:
        out["text"] = "Nothing has settled forward yet. These measures fill in as real sessions complete their ten-session windows."
        for k in ("prediction_accuracy", "calibration", "top_five_uplift", "net_expectancy", "adaptation_delay", "false_discoveries",
                  "drawdown", "learning_contribution"):
            out[k] = {"value": None, "text": EMPTY}
    else:
        fp = fwd.get("fill_probability") or {}
        lane = (fwd.get("r_per_slot") or {}).get("lane") or {}
        up = fwd.get("lane_minus_equal_weight") or {}
        learn = fwd.get("adaptive_minus_benchmark") or {}
        last = [r["arms"].get("lane") or 0.0 for r in fwd.get("last") or []]
        out["prediction_accuracy"] = {"value": fp.get("skill"), "text": f"fill-probability Brier skill {fp['skill']:+.2f} over {fp['sessions']} sessions"
                                      if fp.get("skill") is not None else EMPTY}
        out["calibration"] = {"value": fp.get("brier"), "text": f"fill Brier {fp['brier']:.3f} against base rate {fp['brier_base_rate']:.3f}" if fp else EMPTY}
        out["top_five_uplift"] = {"value": up.get("mean"), "lower_95": up.get("lower"), "upper_95": up.get("upper"), "sessions": up.get("n"),
                                  "text": f"{up.get('mean', 0):+.3f}R a slot over the equal-weight cohort" if up.get("n") else EMPTY}
        out["net_expectancy"] = {"value": lane.get("mean"), "lower_95": lane.get("lower"), "upper_95": lane.get("upper"), "sessions": lane.get("n"),
                                 "text": f"{lane.get('mean', 0):+.3f}R a slot after costs (forward shadow)" if lane.get("n") else EMPTY}
        out["learning_contribution"] = {"value": learn.get("mean"), "lower_95": learn.get("lower"), "upper_95": learn.get("upper"), "sessions": learn.get("n"),
                                        "text": f"adaptive minus benchmark {learn.get('mean', 0):+.3f}R a slot" if learn.get("n") else EMPTY}
        out["drawdown"] = {"value": _drawdown(last) * 5 * RISK_BUDGET, "text": "from the last settled sessions only"}
        out["adaptation_delay"] = {"value": None, "text": "measured when a regime change is detected forward"}
        lead = a.get("lead") or {}
        out["false_discoveries"] = {"value": None, "text": f"lead {lead.get('id', '?')}: {lead.get('verdict', 'PENDING')}"}
    today = dict(a.get("today") or {})
    out["data_quality"] = {"candidates_ranked": today.get("candidates"), "learner_state": a.get("state"),
                           "text": f"{today.get('candidates')} candidates ranked in session {today.get('session')}" if today.get("available") else
                                   "no cohort frozen for the latest scan"}
    return out


def summary(adaptive: Mapping[str, Any] | None = None, *, path: Path | None = None) -> dict:
    hist = _history(path)
    return {"available": True, "rule": "Forward, replay and synthetic results are shown apart and never combined.",
            "forward": forward(adaptive),
            "replay": _read(RELEASE / "scorecard_replay.json", {"available": False, "text": "No replay record in this build."}),
            "synthetic": _read(RELEASE / "scorecard_synthetic.json", {"available": False, "text": "No synthetic record in this build."}),
            "history": hist[-90:], "history_days": len(hist)}


def record(day: str | None = None, *, adaptive: Mapping[str, Any] | None = None, path: Path | None = None) -> dict:
    """Append today's forward measures once. Never raises."""
    try:
        day = day or (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).date().isoformat()
        p = path or history_path()
        if any(r.get("day") == day for r in _history(p)):
            return {"recorded": False, "reason": "ALREADY_RECORDED", "day": day}
        if adaptive is None:
            from product.adaptive import service
            adaptive = service.desk_summary()
        f = forward(adaptive)
        row = {"day": day, "at": datetime.now(timezone.utc).isoformat(), "evidence": f["evidence"], "sessions_settled": f["sessions_settled"],
               **{k: f[k].get("value") for k in ("prediction_accuracy", "calibration", "top_five_uplift", "net_expectancy", "learning_contribution", "drawdown")},
               "learner_state": (adaptive or {}).get("state"), "influence": (adaptive or {}).get("influence"),
               "strategies_not_trusted": len((adaptive or {}).get("stopped_working") or [])}
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return {"recorded": True, "day": day}
    except Exception as exc:
        return {"recorded": False, "error": f"{type(exc).__name__}: {exc}"[:200]}
