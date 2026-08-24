"""
train_exp_c_reward_shaping.py — Experiment C: reward shaping.

Stage3_Hard plateaus around a ~20 mph speed ceiling (see train_stage4.py).
Stage4 addressed this by oversampling episodes in the failure zone, but the
reward signal itself gives no extra credit for going fast — surviving at
5 mph and surviving at 40 mph earn the same 'in_motion' bonus per step.

Experiment C isolates the effect of reward shaping alone: keep the Stage4
biased curriculum (60% of episodes drawn from [18, 30] mph) and the Stage3
geometry pool unchanged, but add a flat +0.5 per-step bonus whenever the
vehicle's speed is above 20 mph, so the policy has an explicit incentive to
seek and hold high speed rather than just tolerate it.
"""

import os

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env

from rlagent.train_stage4 import BASE_CHECKPOINT, Stage4SpeedExtEnv

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TOTAL_TIMESTEPS = 100_000
CHECKPOINT_SAVE_FREQ = 10_000


class SpeedBonusWrapper(gym.Wrapper):
    """
    Adds a flat reward bonus on steps where the vehicle is travelling above
    SPEED_THRESHOLD_MPH.

    CarlosGymEnv doesn't put speed in `info` or the observation vector (obs
    is just the 12 raw sensor distances, see CarlosGymEnv._get_observation) —
    the only place speed lives is Vehicle.speed_mph on the wrapped env's
    `vehicle` attribute, updated in-place by sim_step_rl() during step().
    We read it from there after each step. If that attribute is ever
    missing or unreadable (e.g. wrapping a different env), the bonus is
    silently skipped rather than raising, so this wrapper can never crash
    training.
    """

    SPEED_THRESHOLD_MPH = 20.0
    SPEED_BONUS = 0.5

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        speed_mph = self._get_speed_mph(info)
        if speed_mph is not None and speed_mph > self.SPEED_THRESHOLD_MPH:
            reward += self.SPEED_BONUS
        return obs, reward, terminated, truncated, info

    def _get_speed_mph(self, info):
        try:
            vehicle = getattr(self.env.unwrapped, 'vehicle', None)
            if vehicle is not None:
                return float(vehicle.speed_mph)
        except Exception:
            pass
        # Fallback in case a future env exposes speed via info instead.
        for key in ('speed_mph', 'speed', 'speed_norm'):
            value = info.get(key)
            if value is not None:
                try:
                    return float(value)
                except (TypeError, ValueError):
                    pass
        return None


def make_env():
    return SpeedBonusWrapper(Stage4SpeedExtEnv())


def main():
    print("=== Experiment C: Reward Shaping (+0.5/step above 20mph) ===")
    print("=" * 68)
    print(f"  Base checkpoint  : {BASE_CHECKPOINT}.zip")
    print(f"  Timesteps        : {TOTAL_TIMESTEPS:,}")
    print(f"  Speed bonus      : +{SpeedBonusWrapper.SPEED_BONUS} per step "
          f"above {SpeedBonusWrapper.SPEED_THRESHOLD_MPH} mph")
    print("  Speed mix        : 60% in [18, 30] mph, 40% uniform in "
          "[10, 75] mph (unchanged from Stage4)")
    print("=" * 68)

    vec_env = make_vec_env(make_env, n_envs=1)

    model = PPO.load(BASE_CHECKPOINT, env=vec_env)
    # Stage3/Stage4 were trained with tensorboard_log set; tensorboard isn't
    # installed in this venv, so disable logging rather than pull in a new
    # dependency. lr and ent_coef are left at the loaded checkpoint's
    # defaults (~5e-5, unchanged) so this run isolates the reward-shaping
    # effect only.
    model.tensorboard_log = None

    checkpoint_dir = os.path.join(ROOT_DIR, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_cb = CheckpointCallback(
        save_freq=CHECKPOINT_SAVE_FREQ,
        save_path=checkpoint_dir,
        name_prefix="ppo_ExpC_RewardShaping_100k",
    )

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=checkpoint_cb,
        reset_num_timesteps=False,
    )

    models_dir = os.path.join(ROOT_DIR, "models")
    os.makedirs(models_dir, exist_ok=True)
    out_path = os.path.join(models_dir, "ppo_carlos_exp_c_reward_shaping_100k")
    model.save(out_path)

    vec_env.close()

    print("=" * 68)
    print("  Training complete.")
    print(f"  Saved: {out_path}.zip")
    print("=" * 68)


if __name__ == "__main__":
    main()

# Run: export SDL_VIDEODRIVER=dummy PYTHONPATH=/mnt/c/Users/lucca/Documents/CARLoS-Agents && source ~/rl_venv313/bin/activate && python rlagent/train_exp_c_reward_shaping.py 2>&1 | tee /tmp/exp_c_training.log
