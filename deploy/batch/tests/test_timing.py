from unittest.mock import Mock

import pytest

from deploy.batch import timing


@pytest.mark.parametrize("swimming,reserve", [(True, 8), (False, 4)])
def test_late_slowdown_and_stage_reset(monkeypatch, swimming, reserve):
    timer = Mock(return_value=0)
    monkeypatch.setattr(timing, "time", Mock(monotonic=timer))
    monkeypatch.setattr(timing, "START", 0)
    monkeypatch.setenv("MESO_TIMEOUT_HOURS", "48")
    clock = timing.Clock(42, swimming)

    def at(hour, step):
        timer.return_value = hour * 3600
        return clock.sample("hold", dict(state="training", steps=step, target=2_000_000), saved=True)

    assert "remaining_hours" not in at(0, 500000)
    assert at(1, 1_000_000)["remaining_hours"] == 2 + reserve
    for i in range(1, 6):
        result = at(1 + i * 3, 1_000_000 + 50_000 * i)
    assert result["at_risk"] and result["remaining_hours"] == 45 + reserve
    assert "remaining_hours" not in clock.sample("hold", dict(state="screening", steps=2_000_000, target=2_000_000))
    assert "remaining_hours" not in clock.sample("recover", dict(state="training", steps=0, target=1000))


@pytest.mark.parametrize("value", ["-3600s", "0s", "100s", "3600", None])
def test_invalid_prior_limits_fail_closed(value):
    with pytest.raises(ValueError):
        timing.inherited_hours(value)
