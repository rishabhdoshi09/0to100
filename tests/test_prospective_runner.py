from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from research.autonomy import prospective_runner as runner


def test_isolated_runner_freezes_captures_matures_and_resumes():
    with TemporaryDirectory(dir="/tmp") as tmp:
        root = Path(tmp)
        assert runner._report(root)["status"] == "EMPTY"
        result = runner.run(root)
        assert result["status"] == "COMPLETE"
        assert not result["promotion_eligible"] and not result["affects_selection"]
        assert set(result["opening_states"].values()) == {"OBSERVED", "QUOTE_MISSING"}
        assert set(result["matured"]) == {"1", "5", "10", "20", "60"}
        for receipt in result["matured"].values():
            assert receipt["resolved"] == 3
            assert {x["decision"] for x in receipt["learning_inputs"]} == {"SELECTED","REJECTED","UNMEASURED"}
        inputs = [row for receipt in result["matured"].values() for row in receipt["learning_inputs"]]
        assert len({row["observation_id"] for row in inputs}) == 15
        assert all(row["authority"] == "FIXTURE_DIAGNOSTICS_ONLY" and row["observed_entry"] == "UNMEASURED"
                   and row["model_version"] and row["matured_session"] > result["session"] for row in inputs)
        assert result["learning_assessment"]["candidate_model"] is None
        assert runner.run(root) == result
        outcome = root / f"outcomes-{runner.SESSION}-1.json"
        outcome.write_bytes(outcome.read_bytes() + b" ")
        with pytest.raises(ValueError, match="acknowledged job"):
            runner._report(root)


def test_runner_recovers_after_receipt_written_before_acknowledgement(monkeypatch):
    from research.autonomy import job_store

    with TemporaryDirectory(dir="/tmp") as tmp:
        root = Path(tmp)
        clock = [10.]
        store_class = job_store.JobStore
        monkeypatch.setattr(job_store, "JobStore", lambda path: store_class(path, clock=lambda: clock[0]))
        with monkeypatch.context() as patch:
            def interrupt(*args, **kwargs):
                raise OSError("lost acknowledgement")
            patch.setattr(store_class, "complete", interrupt)
            with pytest.raises(OSError, match="lost acknowledgement"):
                runner.run(root)
        persisted = list(root.glob("outcomes-*.json"))
        assert len(persisted) == 1
        before = persisted[0].read_bytes()
        assert runner.run(root)["status"] == "PENDING"
        clock[0] += 301.
        assert runner.run(root)["status"] == "COMPLETE"
        assert persisted[0].read_bytes() == before
        persisted[0].unlink()
        with pytest.raises(ValueError, match="receipt is missing"):
            runner._report(root)
