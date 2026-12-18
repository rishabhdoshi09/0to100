"""The daily workflow is connected to the real scheduler and backend, not only unit-tested in isolation."""
from __future__ import annotations

import inspect
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _src(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


def test_the_host_supervisor_starts_the_scheduler_the_fno_loop_and_the_desk_api():
    import product.host_supervisor as HS
    specs = {s.name: " ".join(s.argv) for s in HS.child_specs()}
    assert "main.py autonomy" in specs["autonomy"]
    assert "operations.market_ops" in specs["market_ops"]
    assert "terminal_product_api_parallel:app" in specs["market_api"]
    import terminal_product_api_parallel as api
    assert "/api/daily-desk" in {getattr(r, "path", "") for r in api.app.routes}


def test_every_daily_job_has_a_handler_and_is_enqueued_by_the_scheduler():
    from research.autonomy import jobs
    from research.autonomy import schedules as SCH
    wanted = {SCH.AUTH_HEALTH: "run_auth_health", SCH.DATA_REFRESH: "run_data_refresh", SCH.MARKET_SCAN: "run_market_scan",
              SCH.PAPER_CYCLE: "run_paper_cycle", SCH.OUTCOME_RESOLUTION: "run_outcome_resolution",
              SCH.LEARNING_CYCLE: "run_learning_cycle", SCH.RESEARCH_CYCLE: "run_research_cycle",
              SCH.TOURNAMENT_CYCLE: "run_tournament_cycle", SCH.HISTORICAL_PAPER_CYCLE: "run_historical_paper_cycle"}
    supervisor = _src("research/autonomy/supervisor.py")
    for kind, handler in wanted.items():
        assert jobs.HANDLERS[kind].__name__ == handler
        name = next(k for k, v in vars(SCH).items() if v is kind and k.isupper())
        assert f"SCH.{name}" in supervisor, f"{name} is never enqueued"


def test_scan_freezes_the_scorecard_and_alerts_and_the_close_settles_it():
    from research.autonomy import jobs
    scan = inspect.getsource(jobs.Deps.notify_scan)
    assert "from product.daily_desk import on_scan" in scan and "on_scan(payload, notifier=self.telegram)" in scan
    assert "notify_scan" in inspect.getsource(jobs.run_market_scan)
    close = inspect.getsource(jobs.run_outcome_resolution)
    assert "from product.daily_desk import on_close" in close and "on_close(" in close


def test_the_paper_cycle_runs_exploration_entries_then_learning_and_alerts():
    from product import paper_autopilot
    from research.autonomy import jobs
    cycle = inspect.getsource(jobs.Deps.run_paper_cycle)
    assert "run_reco_paper_cycle" in cycle and "notify_paper_cycle" in cycle
    settle = inspect.getsource(jobs.Deps.resolve_outcomes)                     # settlement feeds learning
    assert "ingest_closed_book(brain.intel_book)" in settle and "notify_paper_cycle" in settle
    assert "resolve_outcomes" in inspect.getsource(jobs.run_outcome_resolution)
    auto = inspect.getsource(paper_autopilot)
    assert "exploration_max_per_day()" in auto and "_record_exploration(day, decision.symbol)" in auto


def test_the_fno_loop_runs_options_then_index_futures_under_the_same_gates():
    ops = _src("operations/market_ops.py")
    assert ops.index("run_fo_paper_cycle(") < ops.index("run_futures_cycle(")
    assert "allow_new_entries=allow_new_entries, capital=account_paper_capital()" in ops
    runtime = _src("product/fo_paper_runtime.py")
    assert "fno_paper_underlying_allowed(underlying)" in runtime and "_reserve_exploration_slot(" in runtime
    risk = _src("risk/portfolio_risk.py")
    assert "from product.fo_futures_paper import open_risk_rows" in risk          # futures count in the 5% ceiling


def test_overnight_research_and_prospective_lanes_are_run_by_the_research_supervisor():
    ops = _src("research/prospective/ops_supervisor.py")
    assert '"research.native_discovery.lifecycle", "step"' in ops and 'L.module, "run"' in ops
    plist = _src("deploy/launchd/com.quantterm.research.supervisor.plist")
    assert "research.prospective.ops_supervisor" in plist and "tick" in plist


def test_the_live_lock_is_untouched_by_the_release_modules():
    for rel in ("product/daily_desk.py", "product/selection_scorecard.py", "product/fo_futures_paper.py"):
        src = _src(rel)
        for forbidden in ("place_order", "modify_order", "place_gtt", "KiteConnect("):
            assert forbidden not in src, (rel, forbidden)
