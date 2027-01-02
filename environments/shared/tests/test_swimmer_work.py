"""The optional training price covers the fin Hold and the shared swim environment."""

import io
import json
import zipfile

import numpy as np
import pytest

from environments.shared import swimmer_config
from environments.shared.motion.marine_plant import current_plant
from environments.shared.motion.train_marine import DECISION_S, FIN, Task, check_checkpoint

JET = "keuppia_levante"


@pytest.mark.parametrize("task", [Task(FIN), Task(FIN, "locomote"), Task(JET), Task(JET, "recover")])
def test_swimmer_price_matches_substeps_without_changing_physics_or_screen(task, monkeypatch):
    with task.factory() as screen, task.factory(mechanical_work_weight=1.0) as env:
        for instance in (env, screen):
            instance.reset(seed=9001)
        advance = env.solver.step
        powers = []

        def capture(data):
            advance(data)
            powers.append(data.actuator_force * data.actuator_velocity)

        monkeypatch.setattr(env.solver, "step", capture)
        reference = sum(env.model.body_mass) * abs(env.model.opt.gravity[2]) * env.bounds.depth
        for action in (np.array([0.35, 0.1, 0.2, 0.4]), np.zeros(4)):
            powers.clear()
            obs, reward, done, truncated, info = env.step(action)
            original_obs, original_reward, original_done, original_truncated, original = screen.step(action)
            np.testing.assert_array_equal(obs, original_obs)
            assert (done, truncated) == (original_done, original_truncated)
            assert "mechanical_work_j" not in original and "mechanical_work" not in original["reward_terms"]
            assert len(powers) == env.substeps
            work = np.abs(powers).sum() * env.model.opt.timestep
            assert info["mechanical_work_j"] == pytest.approx(work)
            assert info["reward_terms"]["mechanical_work"] == pytest.approx(-work / reference)
            assert reward == pytest.approx(original_reward - work / reference)

        # An interrupted decision only pays the existing fault cost.
        env.data.warning.number[0] = 1
        _, reward, done, _, info = env.step(action)
        assert done and info["physics_failure"] and reward == -10
        assert info["mechanical_work_j"] == info["reward_terms"]["mechanical_work"] == 0


def test_swimmer_work_price_is_scoped_to_training_and_same_behavior_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(swimmer_config, "_CONFIGS", tmp_path)
    path = swimmer_config._config_path(FIN)
    path.parent.mkdir(parents=True)
    jet = swimmer_config._config_path(JET)
    jet.parent.mkdir(parents=True)
    jet.write_text("")
    path.write_text("[hold]\nmechanical_work_weight = 1e6\n")
    assert swimmer_config.mechanical_work_weight(JET, "hold") == 0
    assert swimmer_config.mechanical_work_weight(FIN, "recover") == 0
    weight = swimmer_config.mechanical_work_weight(FIN, "hold")
    assert weight == 1e6
    with Task(FIN).factory(mechanical_work_weight=weight) as env:
        env.reset(seed=9001)
        info = env.step(np.ones(4))[-1]
        assert info["reward_terms"]["mechanical_work"] == -0.12 * (10 * DECISION_S)

    def check(*, training=True, behavior="hold", **extras):
        data = dict(
            marine_species=FIN, marine_behavior="hold", marine_decision_s=DECISION_S, marine_plant=current_plant(FIN)
        )
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as z:
            z.writestr("data", json.dumps({**data, **extras}))
        return check_checkpoint(stream.getvalue(), Task(FIN, behavior), training=training, allow_plant_change=False)

    assert check(training=False) == Task(FIN)
    assert check(marine_mechanical_work_weight=weight) == Task(FIN)
    assert check(behavior="recover", marine_mechanical_work_weight=weight) == Task(FIN)
    with pytest.raises(ValueError, match="mechanical_work_weight"):
        check()
    path.write_text("")
    assert check() == Task(FIN)
    with pytest.raises(ValueError, match="mechanical_work_weight"):
        check(marine_mechanical_work_weight=weight)
    path.write_text("[hold]\nmechanical_work_weight = true\n")
    with pytest.raises(ValueError, match="mechanical_work_weight"):
        swimmer_config.mechanical_work_weight(FIN, "hold")
