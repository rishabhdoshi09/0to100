"""Owner P0 autopsy: the per-trade decomposition is an exact identity (synthetic data only)."""
import numpy as np

from research.trade_autopsy import decompose


def test_components_sum_to_net_r():
    highs = np.array([101.0, 106.0, 104.0])
    lows = np.array([99.0, 100.0, 98.0])
    closes = np.array([100.5, 105.0, 103.0])
    path = (np.array([100.0, 101.0, 104.0]), highs, lows, closes, 99.0)   # decision close 99
    row = {"entry_price": 100.0, "stop_price": 95.0, "gross_r": 0.4, "cost_r": 0.1, "net_r": 0.3,
           "bench_10": 0.01}
    c = decompose(row, path)
    assert abs(c["identity_error"]) < 1e-12
    assert abs(c["entry_timing"] - (99.0 - 100.0) / 5.0) < 1e-12      # buy-stop paid 1.0 over the close
    assert abs(c["market"] - 0.01 * 99.0 / 5.0) < 1e-12
    assert c["time_to_peak"] == 2 and c["gave_back"] is True or c["mfe_r"] >= 1.0


def test_no_risk_or_no_benchmark_is_not_decomposed():
    path = (np.ones(3), np.ones(3), np.ones(3), np.ones(3), 1.0)
    assert decompose({"entry_price": 1.0, "stop_price": 1.0, "gross_r": 0, "cost_r": 0, "net_r": 0, "bench_10": 0.0}, path) is None
    assert decompose({"entry_price": 2.0, "stop_price": 1.0, "gross_r": 0, "cost_r": 0, "net_r": 0, "bench_10": None}, path) is None
