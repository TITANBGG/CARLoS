"""Test PPO.load with custom_objects to bypass cloudpickle segfault on Python 3.14."""
import sys, os, faulthandler
faulthandler.enable()
sys.path.insert(0, '.')

from stable_baselines3 import PPO

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(ROOT, "checkpoints", "ppo_Stage3_Hard_282272_steps")
print(f"Loading {MODEL_PATH} with custom_objects ...")
sys.stdout.flush()

# Override the pickled schedule lambdas that crash on Python 3.14
model = PPO.load(
    MODEL_PATH,
    device="cpu",
    custom_objects={
        "lr_schedule": lambda _: 3e-4,
        "clip_range": lambda _: 0.2,
        "clip_range_vf": None,
    },
)
print("PPO.load OK")
print(f"  policy: {type(model.policy).__name__}")
print(f"  n_steps: {model.n_steps}")
