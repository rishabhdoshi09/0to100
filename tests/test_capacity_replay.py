import pandas as pd
import pytest
from research.replay.capacity import replay

DAYS = pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07", "2025-01-08"])


def row(symbol, day, f, e, rank=1, net=1.):
    return dict(symbol=symbol, date=DAYS[day], bs_fill_off=f, bs_exit_off=e, admission_rank=rank,
                bs_y=net, bs_filled=int(f >= 0), bs_capital=500000.)


def test_delayed_entry_and_exit_session_stays_reserved():
    data = pd.DataFrame([row("A", 0, 2, 2), row("B", 1, 0, 1), row("C", 3, 0, 0), row("X", 0, -1, -1)])
    result, pnl = replay(data, DAYS, max_open=1)
    assert result["unfilled"] == 1
    assert result["rejected"]["book_full"]["count"] == 1
    assert pnl.tolist() == [0, 0, 0, 50000, 50000]


@pytest.mark.parametrize("sign", [1, -1])
def test_fill_collision_uses_frozen_rank_even_when_worse(sign):
    data = pd.DataFrame([row("A", 0, 1, 1, 2, -sign), row("B", 1, 0, 0, 1, sign)])
    base, _ = replay(data, DAYS, priority="source", per_day=1)
    new, _ = replay(data, DAYS, per_day=1)
    assert new["net_rupees"] == sign * 50000 == -base["net_rupees"]
    assert new["rejected"]["daily_limit"]["count"] == new["peak_daily"] == 1
    assert new["realized_drawdown_rupees"] == max(0, -sign * 50000)


def test_repeat_name():
    res, _ = replay(pd.DataFrame([row("A", 0, 0, 2), row("A", 1, 0, 0)]), DAYS)
    assert res["rejected"]["name_open"]["count"] == 1


@pytest.mark.parametrize("f,e,days", [(1, 0, DAYS), (0, 4, DAYS), (0, .5, DAYS),
                                     (0, 1, DAYS[1:]), (0, 1, DAYS.insert(5, pd.Timestamp("2025-11-01")))])
def test_unusable_offsets_or_dates(f, e, days):
    with pytest.raises(ValueError):
        replay(pd.DataFrame([row("A", 0, f, e)]), days)


def test_cached_comparison_keeps_baseline_and_reconciles_all_slots():
    from tests.test_alpha_discovery_release import _replay_frame
    from scripts.reconcile_cached_replay import compare
    frame = _replay_frame(days=40, n=10)
    frame["bs_fill"] = 100.
    frame["bs_exit"] = 100. * (1 + frame.bs_r / 16.)
    frame["mom_12_1"] = frame.desk_score
    scores = frame[["date", "symbol"]].assign(score_ridge=frame.desk_score)
    calendar = pd.bdate_range(frame.date.min(), periods=50)
    old = compare(frame, scores)
    new = compare(frame, scores, calendar)
    for name in ("production", "ridge", "momentum"):
        assert old[name]["portfolio"] == new[name]["portfolio"]
        result = new[name]["fill_session_comparison"]
        for key in ("rank_order", "source_order"):
            arm = result[key]
            assert arm["peak_open"] <= 10 and arm["peak_daily"] <= 5
            assert arm["admitted"]["count"] + arm["unfilled"] + sum(
                v["count"] for v in arm["rejected"].values()) == 200
        assert result["paired_daily_rupees_rank_minus_source"]["days"] == 50


def funded_row(name, d, end, price=100., exit_price=100., rank=1):
    from core.costs import round_trip_cost_pct
    rec = row(name, d, 0, end, rank)
    rec.update(bs_capital=1000000., bs_fill=price, stop=price * .96, bs_exit=exit_price,
               bs_y=20 * (exit_price / price - 1 - round_trip_cost_pct("CNC") / 100))
    return rec


def test_whole_shares_fees_and_cost_mismatch():
    trade = funded_row("A", 0, 1, 300., 330.)
    out, pnl = replay(pd.DataFrame([trade]), DAYS, funded=True)
    assert out["gross_rupees"] == pytest.approx(3333 * 30)
    assert pnl.iat[2] == pytest.approx(out["gross_rupees"] - out["cost_rupees"])
    assert out["two_way_turnover_rupees"] == pytest.approx(3333 * 630)
    trade["bs_y"] += .1
    with pytest.raises(ValueError, match="CNC costs"):
        replay(pd.DataFrame([trade]), DAYS, funded=True)


def test_losses_shrink_next_day_only():
    rows = [funded_row("A", 0, 1, exit_price=0.), funded_row("B", 1, 0), funded_row("C", 2, 0)]
    out, pnl = replay(pd.DataFrame(rows), DAYS, funded=True)
    assert out["downsized"] == 1
    assert out["admitted"] == 3
    assert pnl.iloc[1] == 0 and pnl.iloc[2] < -1000000
    assert out["ending_rupees"] == pytest.approx(1e7 + pnl.sum())
    assert out["realized_drawdown_rupees"] == pytest.approx(-pnl.sum())


def test_fees_reserved_and_no_reuse_before_exit():
    rows = [funded_row(str(i), i // 5, 2 - i // 5, rank=i % 5 + 1) for i in range(10)]
    out, _ = replay(pd.DataFrame(rows), DAYS, funded=True)
    assert out["peak_open"] == 10 and out["downsized"] == 1
    assert 0 <= out["min_free_cash_rupees"] < 101
    assert out["ending_rupees"] == pytest.approx(1e7 - out["cost_rupees"])


def test_exhaustion_blocks_borrowing_and_wrong_stop_rejected():
    rows = [funded_row(str(i), i // 5, 2 - i // 5, exit_price=0., rank=i % 5 + 1) for i in range(10)]
    rows.append(funded_row("Z", 3, 0))
    out, _ = replay(pd.DataFrame(rows), DAYS, funded=True)
    assert 0 <= out["ending_rupees"] < 101
    assert out["admitted"] == 10 and sum(out["rejected"].values()) == 1
    rows[0]["stop"] = 100.
    with pytest.raises(ValueError, match="stop"):
        replay(pd.DataFrame(rows), DAYS, funded=True)


def test_funded_three_way_comparison():
    from tests.test_alpha_discovery_release import _replay_frame
    from scripts.reconcile_cached_replay import compare
    from core.costs import round_trip_cost_pct
    frame = _replay_frame(days=40, n=10)
    frame["bs_fill"] = 100.
    frame["bs_exit"] = 100. * (1 + frame.bs_r / 16.)
    frame["bs_y"] = (frame.bs_r - 16 * round_trip_cost_pct("CNC") / 100).fillna(0.)
    frame["mom_12_1"] = frame.desk_score
    scores = frame[["date", "symbol"]].assign(score_ridge=frame.desk_score)
    report = compare(frame, scores, pd.bdate_range(frame.date.min(), periods=50), funded=True)
    for name in ("production", "ridge", "momentum"):
        for order in ("source_order", "rank_order"):
            book = report[name]["funded_comparison"][order]
            assert book["admitted"] + sum(book["rejected"].values()) + book["unfilled"] == 200
            assert book["min_free_cash_rupees"] >= 0
            assert book["net_rupees"] == pytest.approx(book["gross_rupees"] - book["cost_rupees"])
