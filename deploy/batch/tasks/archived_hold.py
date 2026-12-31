"""Load archived anatomical Hold policies and prove that this image still reproduces them."""

import json
import math

import torch

from environments.shared.config import load_stage_config
from environments.shared.curriculum.gate_schema import gate_config_sha256, gate_config_view
from environments.shared.curriculum.stance_gate_v2 import StanceV2Thresholds, classify_stance_episode
from environments.shared.curriculum.stance_heading_gate import (
    HEADING_GRID_DEG,
    HEADING_PROTOCOL,
    STANCE_HEADING_GATE_KIND,
    HeadingEpisode,
)
from environments.shared.file_io import sha256_hex
from environments.shared.gait.constants import measurement_sha256
from environments.shared.model_id import ModelId
from environments.shared.plant_contract import current_plant_identity
from environments.shared.reporting.stance_report import (
    SpawnYaw,
    _load_policy,
    heading_protocol_refusals,
    model_env_class,
    run_panel,
)
from environments.shared.task_fingerprint import stage_task_fingerprint

HOLD = "stages/01_hold"
CONTROLS = (0.0, 45.0)
CHECKPOINTS = ("best_model.zip", "robust_best_model.zip", "stage1_final.zip")


def require(condition, message):
    if not condition:
        raise ValueError(message)


class HoldProtocol:
    """The current six-heading Hold judge for one species."""

    def __init__(self, species):
        self.model = ModelId(species, "anatomical")
        self.plant = current_plant_identity(self.model)
        stage = load_stage_config(self.model, "hold")
        self.env = stage["env_kwargs"]
        curriculum = stage["curriculum_kwargs"]
        self.view = gate_config_view(curriculum)
        self.gate = StanceV2Thresholds.from_curriculum(curriculum)
        require(self.view["gate_kind"] == STANCE_HEADING_GATE_KIND, f"{species} has no six-heading Hold judge")
        require(not self.gate.declares_statue_criteria(), "Statue-relative gates need a separate reference")
        self.panel = self.gate.min_eval_episodes
        self.horizon = self.env.get("max_episode_steps", 1000)
        self.dt = self.env.get("timestep", 0.002) * self.env.get("frame_skip", 5)
        self.gate.validate_settle_window(self.dt)
        with self.make_env() as env:
            require(not heading_protocol_refusals(self.env, env.unwrapped.model), "Unsupported heading protocol")
        self.task = stage_task_fingerprint(self.model, 1, env_kwargs=self.env, plant_identity=self.plant)

    def make_env(self):
        return model_env_class(self.model)(**self.env)

    def load(self, run):
        """Return the judged policy and its report. Refuse a different body, task or gate."""
        report = json.loads((run / HOLD / "evaluation/hold_heading_report.json").read_bytes())
        handoff = report["handoff"]
        require(handoff["checkpoint"] in CHECKPOINTS, "Unexpected handoff")
        checkpoint = run / HOLD / "checkpoints" / handoff["checkpoint"]
        stats = checkpoint.with_name(checkpoint.stem + "_vecnorm.pkl")
        for path, key in ((checkpoint, "checkpoint_sha256"), (stats, "normalization_sha256")):
            require(handoff[key].removeprefix("sha256:") == sha256_hex(path), f"{path.name} differs from its verdict")
        expected = {
            "plant_identity": self.plant.to_dict(),
            "checkpoint_plant_validated": True,
            "task_sha256": self.task["task_sha256"],
            "gate_sha256": gate_config_sha256(self.view),
            "thresholds": self.view["thresholds"],
            "policy_deterministic": True,
            "protocol": HEADING_PROTOCOL,
            "heading_grid_deg": list(HEADING_GRID_DEG),
            "control_dt": self.dt,
            "horizon": self.horizon,
            "settle_steps": self.gate.settle_steps,
        }
        for key, value in expected.items():
            require(report[key] == value, f"Archived {key} differs from this image. Use a matching revision.")
        predict, _ = _load_policy(str(checkpoint), str(stats), self.make_env, plant_identity=self.plant)
        require(predict.normalization == report["normalization"], "Normalization mismatch")
        return predict, report

    @torch.inference_mode()
    def replay(self, policy, yaw, start, count, scale):
        """Replay consecutive resets at one heading. SB3 clips the action before the scale applies."""
        predict, report = policy
        panel = run_panel(
            self.model,
            predict=lambda obs: scale * predict(obs),
            episodes=count,
            seed=start,
            settle_steps=self.gate.settle_steps,
            horizon=self.horizon,
            env_kwargs=self.env,
            plant_identity=self.plant,
            control_dt=self.dt,
            floor_truth=True,
            spawn_yaw=SpawnYaw(yaw, whole_scene=True),
        )
        require(measurement_sha256(panel["measurement"]) == report["measurement_sha256"], "Measurement changed")
        rows = panel["stance_metrics"]
        require(len(rows) == count, "Incomplete panel")
        return [HeadingEpisode(start + i, yaw, metric) for i, metric in enumerate(rows)]

    def verify_controls(self, policy):
        """Two unscaled episodes must repeat the archived measurements before anything new is trusted."""
        _, report = policy
        for heading in report["headings"]:
            if heading["yaw_deg"] not in CONTROLS:
                continue
            original = heading["episode_evidence"][0]
            (cell,) = self.replay(policy, heading["yaw_deg"], original["seed"], 1, 1.0)
            reasons = classify_stance_episode(cell.metrics, self.gate, horizon=self.horizon)
            require(
                original["clean"] == (not reasons) and original["length"] == cell.metrics.length,
                "Control outcome changed",
            )
            for key in ("window_displacement_m", "min_foot_load_share", "min_support_geom_coverage"):
                require(math.isclose(original[key], getattr(cell.metrics, key), abs_tol=1e-5), f"Control {key} changed")


def number(value, low, high, name):
    require(type(value) in (int, float) and low < value <= high, f"{name} must be above {low} and at most {high}")
    return float(value)


def reset_seed(value):
    require(type(value) is int and 0 <= value < 2**32 - 1000, "reset_start must be a nonnegative reset seed")
    return value
