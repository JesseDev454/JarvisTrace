import pytest

from src.phase3_tracking import take_sample


@pytest.mark.parametrize('rate,step', [(5, 6), (10, 3)])
def test_sampling_uses_source_frame_positions(rate, step):
    assert [i for i in range(60) if take_sample(i, 30, rate)] == list(range(0, 60, step))


def test_rate_above_source_does_not_duplicate_frames():
    assert all(take_sample(i, 7, 10) for i in range(14))
