"""Step-by-step evaluator test."""
import sys, os
sys.path.insert(0, '.')

print("Step 1: import SB3 PPO")
from stable_baselines3 import PPO
print("   OK")

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(ROOT, "checkpoints", "ppo_Stage3_Hard_282272_steps")
print(f"Step 2: load model from {MODEL_PATH}")
model = PPO.load(MODEL_PATH)
print("   OK")

print("Step 3: create env")
from rlagent.carlos_gym_env import CarlosGymEnv
env = CarlosGymEnv(seed=42, lane_width_ft=12, num_obstacles=6)
print("   OK")

print("Step 4: reset env")
obs, _ = env.reset(seed=42)
print(f"   OK, obs shape: {obs.shape}")

print("Step 5: run one episode step")
action, _ = model.predict(obs, deterministic=True)
obs, rew, term, trunc, info = env.step(action)
print(f"   OK, reward={rew:.3f}, term={term}, trunc={trunc}")

env.close()
print("\nAll steps succeeded.")
