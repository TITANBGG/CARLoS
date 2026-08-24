"""Test multiple seeds to see if ANY scenario produces a PASS."""
import sys, os
sys.path.insert(0, '.')
import numpy as np
from stable_baselines3 import PPO
from rlagent.carlos_gym_env import CarlosGymEnv

ROOT = os.path.dirname(os.path.abspath(__file__))
model = PPO.load(os.path.join(ROOT, "checkpoints", "ppo_Stage3_Hard_282272_steps"), device="cpu")

# Easiest params: 14 ft wide, 4 obstacles, slow speed
for seed in [0, 1, 2, 7, 13, 99, 123, 42]:
    env = CarlosGymEnv(seed=seed, lane_width_ft=14, num_obstacles=4)
    obs, _ = env.reset(seed=seed)
    env.vehicle.speed_fps = env.vehicle.mph_to_fps(10.0)

    terminated = truncated = False
    step = 0
    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, rew, terminated, truncated, info = env.step(action)
        step += 1

    result = "PASS" if truncated else f"FAIL/{info['terminal_event']}@step{step}"
    print(f"seed={seed:4d}  lane=14ft  obs=4  speed=10mph  → {result}")
    env.close()

# Also try wider range of speeds with best seed
print()
for speed in [5, 10, 20, 30]:
    env = CarlosGymEnv(seed=0, lane_width_ft=14, num_obstacles=4)
    obs, _ = env.reset(seed=0)
    env.vehicle.speed_fps = env.vehicle.mph_to_fps(float(speed))

    terminated = truncated = False
    step = 0
    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, rew, terminated, truncated, info = env.step(action)
        step += 1

    result = "PASS" if truncated else f"FAIL/{info['terminal_event']}@step{step}"
    print(f"seed=0   lane=14ft  obs=4  speed={speed:3d}mph  → {result}")
    env.close()
