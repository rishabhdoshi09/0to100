"""research.synth_lab.sim_month: economic losses are never reported as engineering defects and vice versa."""
from research.synth_lab import sim_month as SM


def _run(**over):
    base = {"scenario": "x", "seed": 1, "faults_injected": False, "violations": [], "faults": [],
            "paper_pnl_pct": 0.0, "unrealized_pnl_pct": 0.0, "max_drawdown_pct": 0.0, "entries": 0,
            "final_state": "OBSERVING", "closed_r": []}
    base.update(over)
    return base


def test_violation_is_engineering_even_when_profitable():
    assert SM.classify(_run(violations=["open risk above 5%"], paper_pnl_pct=3.0)) == "ENGINEERING_DEFECT"


def test_unhandled_fault_is_engineering():
    assert SM.classify(_run(faults=[{"fault": "process_restart", "handled": False}])) == "ENGINEERING_DEFECT"


def test_clean_loss_is_economic_and_includes_open_positions():
    assert SM.classify(_run(paper_pnl_pct=0.02, unrealized_pnl_pct=-0.5)) == "ECONOMIC_LOSS"
    assert SM.classify(_run(paper_pnl_pct=0.5)) == "ECONOMIC_GAIN"
    assert SM.classify(_run(paper_pnl_pct=0.01)) == "FLAT"


def test_month_schedule_packs_every_pipeline_fault_inside_the_month():
    from research.synth_lab.pipeline import FAULTS
    assert sorted(SM.FAULTS_MONTH.values()) == sorted(FAULTS.values())
    assert max(SM.FAULTS_MONTH) < SM.MONTH_SESSIONS


def test_five_regimes_defined():
    names = {s.name for s in SM.month_scenarios()}
    assert names == {"month_profitable", "month_random", "month_adverse", "month_sideways", "month_regime_reversal"}


def test_summary_separates_defect_runs_from_trade_statistics():
    runs = [_run(scenario="a", violations=["bad"], closed_r=[5.0]), _run(scenario="a", closed_r=[-1.0], paper_pnl_pct=-0.2)]
    by = SM.summarize(runs)["a"]
    assert by["classes"] == {"ENGINEERING_DEFECT": 1, "ECONOMIC_LOSS": 1}
    assert by["closed_trades"] == 1 and by["mean_r"] == -1.0      # the defect run's trades are excluded
