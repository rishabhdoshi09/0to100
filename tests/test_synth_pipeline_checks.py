"""The synthetic pipeline's exactly-once check (research/synth_lab/pipeline.taught_once).

24 Dec 2026: the old check `after == before + settled` flagged an inadmissible session (settled, nothing
learned) as "a cohort taught the learners twice". The check must pass that case and still catch real
double teaching."""
from research.synth_lab.pipeline import taught_once


def test_inadmissible_session_is_not_double_teaching():
    # one session settled, it had 2 candidates (< 5 known) so no cohort was taught; second delivery a no-op
    assert taught_once(2146, {"settled": 1}, 2146, {"settled": 0, "recovered": []}, 2146)


def test_normal_single_teaching_passes():
    assert taught_once(10, {"settled": 1}, 11, {"settled": 0}, 11)


def test_second_delivery_teaching_again_fails():
    assert not taught_once(10, {"settled": 1}, 11, {"settled": 0}, 12)       # learners moved on the replay
    assert not taught_once(10, {"settled": 1}, 11, {"settled": 1}, 12)       # session settled twice
    assert not taught_once(10, {"settled": 1}, 11, {"settled": 0, "recovered": ["2032-03-03"]}, 11)


def test_first_delivery_cannot_teach_more_than_it_settled():
    assert not taught_once(10, {"settled": 1}, 12, {"settled": 0}, 12)
    assert not taught_once(10, {"settled": 0}, 9, {"settled": 0}, 9)
