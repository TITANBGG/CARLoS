"""Debug PPO.load segfault with faulthandler."""
import sys, os, faulthandler
faulthandler.enable()

sys.path.insert(0, '.')

print("import PPO ...")
sys.stdout.flush()
from stable_baselines3 import PPO
print("PPO imported OK")
sys.stdout.flush()

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(ROOT, "checkpoints", "ppo_Stage3_Hard_282272_steps")
print(f"PPO.load({MODEL_PATH}) ...")
sys.stdout.flush()

model = PPO.load(MODEL_PATH, device="cpu")
print("PPO.load OK")
sys.stdout.flush()
