"""Narrow down segfault."""
import sys, os
sys.path.insert(0, '.')

print("Step 1: import SB3 PPO")
from stable_baselines3 import PPO
print("   OK")

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(ROOT, "checkpoints", "ppo_Stage3_Hard_282272_steps")
print(f"Step 2: load model from {MODEL_PATH}")
sys.stdout.flush()
model = PPO.load(MODEL_PATH)
print("   Model loaded OK")
sys.stdout.flush()
