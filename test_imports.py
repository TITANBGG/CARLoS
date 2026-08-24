"""Quick import trace to find where segfault/error occurs."""
import sys
sys.path.insert(0, '.')

print("Testing imports step by step...")

print("1. scipy")
from scipy.interpolate import CubicSpline
print("   OK")

print("2. src.lane")
from src.lane import Lane
print("   OK")

print("3. src.layout_utils")
from src.layout_utils import load_lane_from_file
print("   OK")

print("4. rlagent.simulationrl")
from rlagent.simulationrl import SimulationRL
print("   OK")

print("5. src.graphics")
from src.graphics import render_simulation
print("   OK")

print("6. carlos_gym_env")
from rlagent.carlos_gym_env import CarlosGymEnv
print("   OK")

print("7. stable_baselines3.PPO")
from stable_baselines3 import PPO
print("   OK")

print("\nAll imports succeeded.")
