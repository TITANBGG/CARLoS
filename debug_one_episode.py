"""Debug one episode to see why every scenario FAILs."""
import sys, os
sys.path.insert(0, '.')
import numpy as np
from stable_baselines3 import PPO
from rlagent.carlos_gym_env import CarlosGymEnv

ROOT = os.path.dirname(os.path.abspath(__file__))
model = PPO.load(os.path.join(ROOT, "checkpoints", "ppo_Stage3_Hard_282272_steps"), device="cpu")

env = CarlosGymEnv(seed=42, lane_width_ft=14, num_obstacles=4)
obs, _ = env.reset(seed=42)
env.vehicle.speed_fps = env.vehicle.mph_to_fps(10.0)

print(f"After reset:")
print(f"  speed_mph   = {env.vehicle.speed_mph:.2f}")
print(f"  speed_fps   = {env.vehicle.speed_fps:.2f}")
print(f"  vehicle pos = ({env.vehicle.center_point.x:.2f}, {env.vehicle.center_point.y:.2f})")
_, in_lane, in_motion = env.sim.get_sim_status()
coll = getattr(env.sim, '_collision', False)
print(f"  in_lane={in_lane}  in_motion={in_motion}  collision={coll}")

for step in range(10):
    action, _ = model.predict(obs, deterministic=True)
    obs, rew, term, trunc, info = env.step(action)
    print(f"Step {step+1}: action={action}  rew={rew:.3f}  "
          f"term={term}  trunc={trunc}  "
          f"speed={env.vehicle.speed_mph:.2f}mph  "
          f"in_lane={info['in_lane']}  in_motion={info['in_motion']}  "
          f"collision={info['collision']}  event={info['terminal_event']}")
    if term or trunc:
        print(f"Episode ended at step {step+1}: {'PASS' if trunc else 'FAIL'} — {info['terminal_event']}")
        break

env.close()
