"""The optional torso push comparison uses matched seeds, including failures."""

import sys
from types import SimpleNamespace

import pytest

from environments.shared.reporting import location_report


def _probe():
    episodes = []
    events = []
    for place, offset, yaw, outcomes, order in (
        ("center", 0, [1, 2, 30], "SMS", [0, 1, 2]),
        ("forward_torso", 0.2, [10, 3, 22], "FSS", [2, 0, 1]),
        ("rear_torso", -0.2, [3, 6, 32], "FFF", [1, 2, 0]),
    ):
        for i in order:
            identity = {"location": place, "panel_seed": str(3042 + i)}
            episodes.append(
                {
                    **identity,
                    "full_horizon": str(outcomes[i] != "F"),
                    "success": str(outcomes[i] == "S"),
                    "body_name": "trunk",
                    "offset_x_m": str(offset),
                    "offset_y_m": "0",
                    "offset_z_m": "0",
                    "peak_torque_nm": str(abs(offset) * (i + 1)),
                    "peak_abs_yaw_deg": str(yaw[i]),
                    "peak_abs_roll_deg": str(i + offset + 1),
                    "peak_abs_pitch_deg": str(2 - offset),
                }
            )
            if outcomes[i] != "F":
                events.append({**identity, "scored": "True", "recovered": str(outcomes[i] == "S")})
            events.append({**identity, "scored": "False", "recovered": ""})
    return episodes, events


def _stub(monkeypatch, panel):
    module = SimpleNamespace(load_probe=lambda stage: panel)
    monkeypatch.setitem(sys.modules, "environments.shared.recovery_location_probe", module)


def test_counts_and_rotation_changes_pair_by_seed(tmp_path, monkeypatch):
    _stub(monkeypatch, _probe())
    monkeypatch.setitem(sys.modules, "matplotlib.figure", None)
    text = "\n".join(location_report.summary_lines(tmp_path))
    assert "3 matched seeds · diagnostic only" in text
    assert "Center · success 2/3 · survived 3/3 · recovered 2/3 scored pushes" in text
    assert "Forward torso · success 2/3 · survived 2/3 · recovered 2/2 scored pushes" in text
    assert "Rear torso · success 0/3 · survived 0/3 · no scored pushes" in text
    assert "gained 1 · lost 1" in text and "gained 0 · lost 2" in text
    assert "trunk · local offset (x, y, z) (0.2, 0, 0) m · peak sampled torque 0.6 N·m" in text
    # Median of per-seed yaw differences [9, 1, -8] is 1. Difference of medians would give 8.
    assert "yaw +1.00° · roll +0.20° · pitch -0.20°" in text


def test_missing_probe_omits_both_outputs(tmp_path, monkeypatch):
    _stub(monkeypatch, None)
    monkeypatch.setitem(sys.modules, "matplotlib.figure", None)
    assert not location_report.summary_lines(tmp_path)
    destination = tmp_path / location_report.FIGURE
    location_report.plot_panel(tmp_path, destination)
    assert not destination.exists()


def test_unpaired_comparison_never_prints_a_partial_result(tmp_path, monkeypatch):
    episodes, events = _probe()
    episodes[-1]["panel_seed"] = "9999"
    _stub(monkeypatch, (episodes, events))
    assert not location_report.summary_lines(tmp_path)


def test_figure_aligns_outcomes_and_yaw_by_seed(tmp_path, monkeypatch):
    figure = pytest.importorskip("matplotlib.figure")
    _stub(monkeypatch, _probe())
    save = figure.Figure.savefig

    def inspect(fig, *args, **kwargs):
        outcomes, angles = fig.axes
        assert [tick.get_text() for tick in outcomes.get_yticklabels()] == [
            "Center   2/3",
            "Forward torso   2/3",
            "Rear torso   0/3",
        ]
        assert [tick.get_text() for tick in angles.get_xticklabels()] == ["3042", "3043", "3044"]
        points = {artist.get_label(): artist for artist in angles.collections}
        assert list(points["Forward torso"].get_offsets()[:, 1]) == [9, 1, -8]
        assert list(points["Rear torso"].get_offsets()[:, 1]) == [2, 4, 2]
        return save(fig, *args, **kwargs)

    monkeypatch.setattr(figure.Figure, "savefig", inspect)
    destination = tmp_path / location_report.FIGURE
    location_report.plot_panel(tmp_path, destination, title="Example")
    assert destination.read_bytes().startswith(b"\x89PNG")
