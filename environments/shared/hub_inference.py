"""Inference for an already verified, trusted Hub release."""

from pathlib import Path
from typing import Any

from .config import build_env
from .model_id import ModelId
from .plant_contract import current_plant_identity
from .policy_loading import PolicyLoadError, load_sb3_checkpoint
from .result_bundle import load_provenance


def load_policy(run_dir: Path, stage_id: str, policy_path: Path, vecnorm_path: Path) -> tuple[Any, Any]:
    """Open the certified pair on the stage whose task fingerprint matched the release.

    Only call this after validating the release and trusting its author.
    SB3 and VecNormalize deserialize pickles. The caller owns the returned
    frozen VecNormalize environment and must close it after the rollout.
    """
    from stable_baselines3 import PPO, SAC

    provenance = load_provenance(run_dir)
    model_id = ModelId.from_record(provenance)
    expected_algorithm = {"PPO": PPO, "SAC": SAC}[provenance["algorithm"]]
    model, env, _ = load_sb3_checkpoint(
        str(policy_path),
        str(vecnorm_path),
        lambda: build_env(model_id, stage_id),
        plant_identity=current_plant_identity(model_id),
        guess_sidecar=False,
    )
    # The loader infers PPO or SAC from the ZIP, independently of provenance.
    if not isinstance(model, expected_algorithm):
        env.close()
        raise PolicyLoadError(f"Checkpoint algorithm disagrees with {run_dir / 'provenance.json'}")
    return model, env
