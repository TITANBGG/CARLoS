"""Load policy.pth from SB3 zip."""
import sys, io, os, zipfile
import torch

print("torch", torch.__version__)

ROOT = os.path.dirname(os.path.abspath(__file__))
ZIP = os.path.join(ROOT, "checkpoints", "ppo_Stage3_Hard_282272_steps.zip")

with zipfile.ZipFile(ZIP) as zf:
    # Read system_info to check which SB3 version saved it
    try:
        info = zf.read("system_info.txt").decode()
        print("system_info:\n", info[:500])
    except Exception as e:
        print("no system_info:", e)

    try:
        ver = zf.read("_stable_baselines3_version").decode()
        print("SB3 version used to save:", ver)
    except Exception as e:
        print("no version:", e)

    print("Loading policy.pth ...")
    sys.stdout.flush()
    buf = io.BytesIO(zf.read("policy.pth"))
    data = torch.load(buf, map_location="cpu", weights_only=False)
    print("policy.pth keys:", list(data.keys())[:5] if isinstance(data, dict) else type(data))
