"""
curriculum_executor.py — Generic curriculum trainer for CARLoS.

Replaces all per-experiment training scripts (train_expg_revised.py,
train_exph_continuation.py, etc.). Takes a CurriculumConfig JSON and
a checkpoint path, runs the full training loop, saves results.

Supports resumption: skips completed stages by checking for existing
stage checkpoint files in the output directory.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback

from pipeline.schema import CurriculumConfig
from pipeline.env_wrappers import CurriculumEnv

CHECKPOINT_FREQ = 50_000


def _stage_final_path(output_dir: str, stage_name: str) -> str:
    return os.path.join(output_dir, f"ppo_{stage_name}.zip")


def run_curriculum(
    config: CurriculumConfig,
    checkpoint_path: str,
    output_dir: str,
    tb_dir: Optional[str] = None,
    run_prefix: str = "pipeline",
    frame_stack: bool = False,
) -> str:
    """
    Train through all stages in the curriculum config.

    Parameters
    ----------
    config : CurriculumConfig
        Validated curriculum configuration.
    checkpoint_path : str
        Path to the starting PPO checkpoint (.zip).
    output_dir : str
        Directory to save stage checkpoints and the final model.
    tb_dir : str, optional
        TensorBoard log directory. Defaults to output_dir/tensorboard.
    run_prefix : str
        Prefix for checkpoint filenames.
    frame_stack : bool
        If True, wrap env with 4-frame stacking (52D obs for ExpK-style models).

    Returns
    -------
    str
        Path to the final model checkpoint.
    """
    os.makedirs(output_dir, exist_ok=True)
    if tb_dir is None:
        tb_dir = os.path.join(output_dir, "tensorboard")
    os.makedirs(tb_dir, exist_ok=True)

    total_steps = sum(s.steps for s in config.stages)
    print("=" * 70)
    print(f"Curriculum Executor | {len(config.stages)} stages | "
          f"{total_steps:,} total steps")
    print(f"  Checkpoint    : {checkpoint_path}")
    print(f"  Output dir    : {output_dir}")
    print(f"  Speed reward  : {config.speed_reward_coeff}")
    print(f"  Max ep steps  : {config.max_episode_steps}")
    for s in config.stages:
        print(f"  {s.name}: {s.steps:>7,} steps  "
              f"lanes={s.lanes}  obs={s.obstacles}  "
              f"speed={s.speed_range}  "
              f"lr={s.lr}  ent={s.ent_coef}")
    print("=" * 70)

    model = None
    latest_checkpoint = checkpoint_path

    for stage_idx, stage in enumerate(config.stages):
        stage_final = _stage_final_path(output_dir, stage.name)

        # Resumption: skip if this stage's final checkpoint already exists
        if os.path.exists(stage_final):
            print(f"\n  [SKIP] {stage.name} — checkpoint exists: {stage_final}")
            latest_checkpoint = stage_final
            continue

        print(f"\n{'=' * 50}")
        print(f"  {stage.name} ({stage.steps:,} steps)")
        print(f"  Speed: {stage.speed_range}  "
              f"oversample {stage.oversample_frac * 100:.0f}%"
              f" {stage.oversample_range}")
        print(f"  Rehearsal: {stage.rehearsal_frac * 100:.0f}%  "
              f"Progressive: {stage.progressive}")
        print(f"  LR: {stage.lr}  ent_coef: {stage.ent_coef}")
        print(f"{'=' * 50}")

        env = CurriculumEnv(
            lanes=stage.lanes,
            obstacles=stage.obstacles,
            speed_range=stage.speed_range,
            oversample_frac=stage.oversample_frac,
            oversample_range=stage.oversample_range,
            max_episode_steps=config.max_episode_steps,
            speed_reward_coeff=config.speed_reward_coeff,
            frame_stack=frame_stack,
            rehearsal_frac=stage.rehearsal_frac,
            progressive=stage.progressive,
            total_stage_steps=stage.steps,
        )

        if model is None:
            # Load from checkpoint
            model = PPO.load(latest_checkpoint, env=env)
            print(f"  Loaded checkpoint: {latest_checkpoint}")
        else:
            model.set_env(env)

        # Update per-stage hyperparameters
        model.learning_rate = stage.lr
        model.ent_coef = stage.ent_coef

        cb = CheckpointCallback(
            save_freq=CHECKPOINT_FREQ,
            save_path=output_dir,
            name_prefix=f"{run_prefix}_s{stage_idx}",
            verbose=1,
        )

        model.learn(
            total_timesteps=stage.steps,
            callback=cb,
            reset_num_timesteps=(stage_idx == 0),
            tb_log_name=f"{run_prefix}_{stage.name}",
        )

        model.save(stage_final)
        latest_checkpoint = stage_final
        print(f"  Saved: {stage_final}")

    # Save final model
    final_path = os.path.join(output_dir, "model_final.zip")
    if model is not None:
        model.save(final_path)
    else:
        # All stages were skipped — copy the last stage checkpoint
        import shutil
        shutil.copy2(latest_checkpoint, final_path)

    print(f"\nTraining complete. Final model: {final_path}")
    return final_path
