"""Summary statistics of PR-2026-12-25-ADAPTIVE-VS-FROZEN (synthetic rows, no simulation)."""
from research.synth_lab.adaptive_vs_frozen import summarise


def _rows(delta):
    return [{"scenario": f"s{j}", "seed": s, "r_per_slot": {"adaptive": 0.1 + delta + 0.01 * ((s + j) % 3 - 1),
                                                            "benchmark": 0.1}} for s in range(10) for j in range(5)]


def test_verdicts():
    assert summarise(_rows(0.05))["verdict"] == "IMPROVES"
    assert summarise(_rows(-0.05))["verdict"] == "HARMS"
    assert summarise(_rows(0.0))["verdict"] == "NO_DETECTABLE_DIFFERENCE"


def test_insufficient():
    assert summarise(_rows(0.0)[:5])["status"] == "INSUFFICIENT"
