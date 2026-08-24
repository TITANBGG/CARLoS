"""Run a full episode and report the terminal event and step."""
import sys, os
sys.path.insert(0, '.')
import numpy as np
from stable_baselines3 import PPO
from rlagent.carlos_gym_env import CarlosGymEnv

ROOT = os.path.dirname(os.path.abspath(__file__))
model = PPO.load(os.path.join(ROOT, "checkpoints", "ppo_Stage3_Hard_282272_steps"), device="cpu")

# Test the "easiest" scenario: 14 ft wide, 4 obstacles, 10 mph
env = CarlosGymEnv(seed=42, lane_width_ft=14, num_obstacles=4)
obs, _ = env.reset(seed=42)
env.vehicle.speed_fps = env.vehicle.mph_to_fps(10.0)

terminated = truncated = False
step = 0
while not (terminated or truncated):
    action, _ = model.predict(obs, deterministic=True)
    obs, rew, terminated, truncated, info = env.step(action)
    step += 1

print(f"Episode ended at step {step} / 200")
print(f"Result: {'PASS' if truncated else 'FAIL'}")
print(f"Terminal event: {info['terminal_event']}")
print(f"Final state: in_lane={info['in_lane']}  in_motion={info['in_motion']}  collision={info['collision']}")
print(f"Final position: {info['position']}")
print(f"Final speed: {env.vehicle.speed_mph:.2f} mph")

env.close()
