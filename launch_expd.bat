@echo off
echo Starting ExpD training in WSL background...
wsl bash -c "export SDL_VIDEODRIVER=dummy && export PYTHONPATH=/mnt/c/Users/lucca/Documents/CARLoS-Agents && source ~/rl_venv313/bin/activate && nohup python /mnt/c/Users/lucca/Documents/CARLoS-Agents/rlagent/train_expd_speed_sps_bridge.py > /tmp/expd_training.log 2>&1 & echo Training started, PID $! && disown"
echo.
echo ExpD launched. To monitor: wsl tail -f /tmp/expd_training.log
pause
