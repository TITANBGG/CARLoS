"""Minimal torch load test."""
import sys
import zipfile
import os

print("Step 1: import torch")
import torch
print(f"   torch {torch.__version__} OK")

ROOT = os.path.dirname(os.path.abspath(__file__))
ZIP = os.path.join(ROOT, "checkpoints", "ppo_Stage3_Hard_282272_steps.zip")
print(f"Step 2: inspect zip {ZIP}")
with zipfile.ZipFile(ZIP) as zf:
    names = zf.namelist()
    print("   Contents:", names[:10])

print("Step 3: torch.load with weights_only=False")
sys.stdout.flush()
# SB3 stores model in 'policy.pth' inside the zip; load the zip directly
data = torch.load(ZIP, map_location="cpu", weights_only=False)
print("   Load OK, type:", type(data))
