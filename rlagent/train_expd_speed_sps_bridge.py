"""
train_expd_speed_sps_bridge.py — Speed Obs (13D) + SPS, warm-started from Stage3.

WHY THIS IS THE KEY EXPERIMENT
-------------------------------
Every prior null result shared one property: the policy's observation was
speed-blind.  With only 12 distance sensors, the policy sees an identical
input at 15 mph and 40 mph (same obstacle geometry, same sensor readings at
the moment of the reset).  No curriculum, reward shaping, or action wrapper
can resolve this — the policy can never learn speed-conditional behaviour
from a speed-blind observation.

The SAC experiment added speed to the observation but started from scratch
(no Stage3 knowledge) and had no SPS.  SPS-PPO had SPS but no speed obs.
This experiment combines both — and warm-starts from Stage3 to avoid the
sample efficiency problem of learning from scratch.

HOW THE WEIGHT BRIDGE WORKS
----------------------------
Stage3 has a 12D observation.  This experiment uses a 13D observation
(12 sensors + normalized speed).  SB3 cannot load a 12D checkpoint into a
13D environment directly.

The bridge copies all weights from Stage3 into a new 13D policy.  The
only tensors that differ in shape are the first linear-layer weight matrices
in mlp_extractor.policy_net and mlp_extractor.value_net (shape [64, 12]
becomes [64, 13]).  We copy the first 12 columns verbatim and initialise the
new 13th column (the speed input) with near-zero random values so the policy
starts by ignoring speed — exactly Stage3's current behaviour — and learns
to use it gradually as the curriculum pushes it into high-speed episodes.

All other tensors (hidden layers, action head, value head, log_std) are
identical in shape and copied directly.

CURRICULUM
----------
70% of episodes start in [20, 55] mph — wider than Stage4's [18, 30] —
to force the policy into the speed regime where it currently fails.
30% from the full [10, 75] mph range to preserve generalisation.

Run
---
export SDL_VIDEODRIVER=dummy
export PYTHONPATH=/mnt/c/Users/lucca/Documents/CARLoS-Agents
source ~/rl_venv313/bin/activate
python rlagent/train_expd_speed_sps_bridge.py 2>&1 | tee /tmp/expd_training.log

SEMBAS scan (after training):
python SEMBAS-RL/src/carlos_sembas_client.py \\
    --checkpoint CARLoS-Agents/models/ppo_carlos_expd_final.zip \\
    --algo ppo \\
    --sps \\
    --speed-aware
"""

import os
import random

import numpy as np
import torch
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback

from rlagent.carlos_gym_env import CarlosGymEnv
from rlagent.speed_proportional_steering import SpeedProportionalSteeringEnv

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# =============================================================================
# CONFIG
# =============================================================================

STAGE3_CHECKPOINT = os.path.join(
    ROOT_DIR, "checkpoints", "ppo_Stage3_Hard_282272_steps.zip"
)

LANE_POOL    = [14, 12, 11, 10]
OBS_POOL     = [4, 6, 8, 10]
REWARD_POOL  = [
    {'in_lane': 1.0, 'in_motion': 0.5,  'collision': -10.0, 'out_lane':  -5.0},
    {'in_lane': 1.0, 'in_motion': 1.0,  'collision':  -5.0, 'out_lane':  -2.0},
    {'in_lane': 2.0, 'in_motion': 0.3,  'collision': -50.0, 'out_lane': -20.0},
]

SPEED_OVERSAMPLE_FRAC  = 0.70
SPEED_OVERSAMPLE_RANGE = (20.0, 55.0)
FULL_SPEED_RANGE       = (10.0, 75.0)
SPS_REFERENCE_SPEED    = 15.0      # mph
MAX_SPEED_MPH          = 75.0      # for obs normalisation

TOTAL_TIMESTEPS     = 500_000
CHECKPOINT_SAVE_FREQ = 50_000
MODEL_SAVE_NAME     = "ppo_carlos_expd"


# =============================================================================
# 13-D OBSERVATION WRAPPER  (12 sensors + normalised speed)
# =============================================================================

class SpeedAwareEnv(gym.ObservationWrapper):
    """Extends 12D sensor obs with normalised vehicle speed → 13D."""

    def __init__(self, env):
        super().__init__(env)
        orig = env.observation_space
        low  = np.append(orig.low,  0.0).astype(np.float32)
        high = np.append(orig.high, 1.0).astype(np.float32)
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)

    def observation(self, obs):
        speed_norm = float(np.clip(
            self.env.unwrapped.vehicle.speed_mph / MAX_SPEED_MPH, 0.0, 1.0
        ))
        return np.append(obs, speed_norm).astype(np.float32)


# =============================================================================
# COMBINED ENV: SpeedAware + SPS + biased curriculum reset
# =============================================================================

class ExpDEnv(gym.Wrapper):
    """
    Stacking order (inner → outer):
      CarlosGymEnv → SpeedAwareEnv (13D obs) → SpeedProportionalSteeringEnv (SPS)
      → ExpDEnv (biased curriculum reset)

    Observation: 13D (12 sensors in ft + normalised speed)
    Action:      2D steering after SPS scaling, unchanged acceleration
    """

    def __init__(self):
        base = CarlosGymEnv(
            lane_width_ft=random.choice(LANE_POOL),
            num_obstacles=random.choice(OBS_POOL),
            reward_weights=random.choice(REWARD_POOL),
        )
        speed_aware = SpeedAwareEnv(base)
        sps_env     = SpeedProportionalSteeringEnv(speed_aware, reference_speed_mph=SPS_REFERENCE_SPEED)
        super().__init__(sps_env)

    # ── helpers ─────────────────────────────────────────────────────────────

    def _sample_speed_mph(self):
        if random.random() < SPEED_OVERSAMPLE_FRAC:
            lo, hi = SPEED_OVERSAMPLE_RANGE
        else:
            lo, hi = FULL_SPEED_RANGE
        return random.uniform(lo, hi)

    def reset(self, seed=None, options=None):
        lw  = random.choice(LANE_POOL)
        n_o = random.choice(OBS_POOL)
        rw  = random.choice(REWARD_POOL)

        # Re-initialise the base env in-place (matches SPSBiasedEnv pattern)
        CarlosGymEnv.__init__(self.env.env.env, lane_width_ft=lw,
                               num_obstacles=n_o, reward_weights=rw)

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        self.env.env.env.current_step = 0
        spd = self._sample_speed_mph()
        self.env.env.env.sim.sim_random_reset(speed_range=[spd, spd + 0.01])

        obs = self.env.env.env._get_observation()
        # Wrap through SpeedAwareEnv.observation manually since base reset bypassed
        speed_norm = float(np.clip(
            self.env.env.env.vehicle.speed_mph / MAX_SPEED_MPH, 0.0, 1.0
        ))
        obs_13d = np.append(obs, speed_norm).astype(np.float32)
        return obs_13d, {}


# =============================================================================
# WEIGHT BRIDGE: Stage3 (12D) → ExpD (13D)
# =============================================================================

def bridge_weights(model_12d: PPO, model_13d: PPO) -> PPO:
    """
    Copy Stage3 weights into the 13D policy.

    For every tensor in the 13D state dict:
      - Same shape as 12D: copy directly (all hidden layers, heads, log_std).
      - Different shape: must be a first-layer weight matrix [out, obs_dim].
        Copy the first 12 columns from Stage3; init the 13th (speed) near-zero.

    Biases are always the same shape and copied directly.
    """
    sd_old = model_12d.policy.state_dict()
    sd_new = model_13d.policy.state_dict()

    bridged_keys = []
    for key, tensor_new in sd_new.items():
        if key not in sd_old:
            print(f"  [SKIP — not in Stage3] {key}")
            continue

        tensor_old = sd_old[key]

        if tensor_old.shape == tensor_new.shape:
            sd_new[key] = tensor_old.clone()
        elif (tensor_old.dim() == 2
              and tensor_new.dim() == 2
              and tensor_old.shape[0] == tensor_new.shape[0]
              and tensor_new.shape[1] == tensor_old.shape[1] + 1):
            # First linear layer: [out, 12] → [out, 13]
            w = torch.zeros_like(tensor_new)
            w[:, :12] = tensor_old
            w[:, 12]  = 0.01 * torch.randn(tensor_new.shape[0])
            sd_new[key] = w
            bridged_keys.append(key)
            print(f"  [BRIDGED] {key}  {tuple(tensor_old.shape)} → {tuple(tensor_new.shape)}")
        else:
            print(f"  [WARNING] Unexpected shape mismatch for {key}: "
                  f"{tuple(tensor_old.shape)} vs {tuple(tensor_new.shape)}")

    model_13d.policy.load_state_dict(sd_new)
    print(f"\nBridge complete. Adapted layers: {bridged_keys}")
    return model_13d


# =============================================================================
# TRAINING
# =============================================================================

def main():
    print("=== ExpD: Speed Obs (13D) + SPS + Stage3 Bridge ===")
    print(f"  Stage3 checkpoint : {STAGE3_CHECKPOINT}")
    print(f"  New obs           : 13D (12 sensors + normalised speed)")
    print(f"  Action wrapper    : SPS (ref={SPS_REFERENCE_SPEED} mph)")
    print(f"  Speed curriculum  : {SPEED_OVERSAMPLE_FRAC*100:.0f}% in "
          f"{SPEED_OVERSAMPLE_RANGE} mph, "
          f"{(1-SPEED_OVERSAMPLE_FRAC)*100:.0f}% in {FULL_SPEED_RANGE} mph")
    print(f"  Total timesteps   : {TOTAL_TIMESTEPS:,}")
    print("=" * 60)

    env = ExpDEnv()
    print(f"Env obs shape : {env.observation_space.shape}")
    print(f"Env act shape : {env.action_space.shape}")

    # ── Load Stage3 into a temporary dummy env to extract its weights ────────
    print(f"\nLoading Stage3 weights from: {STAGE3_CHECKPOINT}")
    dummy_12d_env = CarlosGymEnv()
    model_12d = PPO.load(STAGE3_CHECKPOINT, env=dummy_12d_env)
    model_12d.tensorboard_log = None
    print(f"Stage3 loaded. Obs dim: {model_12d.observation_space.shape}")

    # ── Create fresh 13D PPO (same architecture as Stage3) ──────────────────
    print("\nCreating fresh 13D PPO policy...")
    model_13d = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        tensorboard_log=None,
        # Match Stage3's hyperparameters for fine-tuning stability
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        policy_kwargs=dict(net_arch=[64, 64]),
    )
    print(f"New policy obs dim: {model_13d.observation_space.shape}")

    # ── Bridge weights from Stage3 into 13D model ───────────────────────────
    print("\nBridging weights...")
    model_13d = bridge_weights(model_12d, model_13d)

    # ── Verify: run one episode and check obs shape ──────────────────────────
    print("\nVerifying bridge with one episode...")
    obs, _ = env.reset()
    assert obs.shape == (13,), f"Expected (13,), got {obs.shape}"
    action, _ = model_13d.predict(obs, deterministic=True)
    assert action.shape == (2,), f"Expected (2,), got {action.shape}"
    obs2, _, _, _, _ = env.step(action)
    assert obs2.shape == (13,), f"Post-step obs shape wrong: {obs2.shape}"
    print(f"  obs={obs.round(3)}  action={action.round(3)}  obs2_shape={obs2.shape}  OK")

    # ── Train ────────────────────────────────────────────────────────────────
    models_dir = os.path.join(ROOT_DIR, "models")
    os.makedirs(models_dir, exist_ok=True)

    checkpoint_cb = CheckpointCallback(
        save_freq=CHECKPOINT_SAVE_FREQ,
        save_path=models_dir,
        name_prefix=MODEL_SAVE_NAME,
        verbose=1,
    )

    print(f"\nStarting training for {TOTAL_TIMESTEPS:,} steps...")
    model_13d.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=checkpoint_cb,
        reset_num_timesteps=True,   # fresh step count for ExpD
    )

    final_path = os.path.join(models_dir, f"{MODEL_SAVE_NAME}_final.zip")
    model_13d.save(final_path)
    print(f"\nTraining complete. Final model: {final_path}")

    print("\nNext: SEMBAS scan with --sps --speed-aware flags:")
    print(f"  python SEMBAS-RL/src/carlos_sembas_client.py \\")
    print(f"    --checkpoint {final_path} \\")
    print(f"    --algo ppo --sps --speed-aware")


if __name__ == "__main__":
    main()
