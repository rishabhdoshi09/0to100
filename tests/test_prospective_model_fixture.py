import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from research.autonomy import prospective_model_fixture as fixture


@pytest.mark.parametrize("regime", fixture.REGIMES)
def test_chronological_frozen_and_adaptive_model_fixture(regime):
    with TemporaryDirectory(dir="/tmp") as tmp:
        result = fixture.run_model_fixture(Path(tmp), regime)
        assert not result["promotion_eligible"] and not result["affects_selection"]
        assert result["periods"] == 20
        assert result["adaptive"]["scored_forecasts"] == 60
        if regime in {"persistent", "reversing"}:
            assert result["changed_decisions"] > 0
            assert result["adaptive"]["net_return"] > result["frozen"]["net_return"]
            assert result["adaptive"]["brier"] < result["frozen"]["brier"]
        elif regime == "contradictory":
            assert result["changed_decisions"] == 0
        else:
            assert result["adaptive"]["net_return"] < result["cash_return"]
        freeze = Path(tmp) / f"model-{regime}-4-freeze.json"
        decision = json.loads(freeze.read_bytes())
        assert set(decision["ranks"]["adaptive"]) == set(fixture.UNIVERSE)
        model = decision["forecasts"]["adaptive"]["A"]
        assert model["positive_opportunity"] == pytest.approx(
            model["entry_probability"] * model["positive_given_entry"])


def test_resume_after_durable_freeze_and_refuse_tampered_receipt(monkeypatch):
    with TemporaryDirectory(dir="/tmp") as tmp, TemporaryDirectory(dir="/tmp") as clean:
        root = Path(tmp)
        original = fixture._outcomes

        def interrupt(regime, index, spec):
            if index == 5:
                assert (root / "model-persistent-5-freeze.json").exists()
                raise OSError("interrupted after freeze")
            return original(regime, index, spec)

        with monkeypatch.context() as patch:
            patch.setattr(fixture, "_outcomes", interrupt)
            with pytest.raises(OSError, match="after freeze"):
                fixture.run_model_fixture(root, "persistent")
        assert not (root / "model-persistent-5-settled.json").exists()
        expected = fixture.run_model_fixture(Path(clean), "persistent")
        assert fixture.run_model_fixture(root, "persistent") == expected
        assert fixture.run_model_fixture(root, "persistent") == expected
        (root / "model-persistent-5-settled.json").write_text("{}")
        with pytest.raises(ValueError, match="Immutable fixture differs"):
            fixture.run_model_fixture(root, "persistent")


def test_sparse_group_is_unscored_and_missing_basket_is_not_zero(monkeypatch):
    original = fixture._outcomes

    def sparse(regime, index, spec):
        rows = original(regime, index, spec)
        rows["SIMCCC"] = {"state": "MISSING", "gross": None, "cost": None}
        return rows

    monkeypatch.setattr(fixture, "_outcomes", sparse)
    with TemporaryDirectory(dir="/tmp") as tmp:
        result = fixture.run_model_fixture(Path(tmp), "persistent")
    assert result["adaptive"]["scored_forecasts"] == 40
    assert result["adaptive"]["eligible_forecasts"] == 60
    assert result["equal_weight_return"] is None
