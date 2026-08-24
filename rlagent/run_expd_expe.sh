#!/usr/bin/env bash
# run_expd_expe.sh — Run ExpD and/or ExpE from WSL.
#
# ExpD: Speed obs (13D) + SPS + Stage3 weight bridge.
#       ~500k steps, continues from Stage3. Run first — fastest to get results.
#
# ExpE: Extended sensors (300ft) + normalised obs (13D) + SPS.
#       ~500k steps, trains from scratch with full staged curriculum.
#       More thorough architectural fix; takes longer.
#
# Usage:
#   bash run_expd_expe.sh expd       # run ExpD only
#   bash run_expd_expe.sh expe       # run ExpE only
#   bash run_expd_expe.sh both       # run ExpD first, then ExpE

set -e

CARLOS_DIR="/mnt/c/Users/lucca/Documents/CARLoS-Agents"
SEMBAS_DIR="/mnt/c/Users/lucca/Documents/SEMBAS-RL"

export SDL_VIDEODRIVER=dummy
export PYTHONPATH="$CARLOS_DIR:$PYTHONPATH"
source ~/rl_venv313/bin/activate

EXPERIMENT="${1:-expd}"

run_expd() {
    echo "=== Running ExpD: Speed Obs + SPS + Weight Bridge ==="
    python "$CARLOS_DIR/rlagent/train_expd_speed_sps_bridge.py" \
        2>&1 | tee /tmp/expd_training.log
    echo ""
    echo "=== ExpD training done. Running SEMBAS scan... ==="
    EXPD_CKPT="$CARLOS_DIR/models/ppo_carlos_expd_final.zip"
    python "$SEMBAS_DIR/src/carlos_sembas_client.py" \
        --checkpoint "$EXPD_CKPT" \
        --algo ppo \
        --sps \
        --speed-aware \
        2>&1 | tee /tmp/expd_sembas.log
    echo "Scan output written to: $SEMBAS_DIR/src/boundary_expd_500k.json"
}

run_expe() {
    echo "=== Running ExpE: Extended Sensors (300ft) + Speed Obs + SPS ==="
    python "$CARLOS_DIR/rlagent/train_expe_extended_sensors.py" \
        2>&1 | tee /tmp/expe_training.log
    echo ""
    echo "=== ExpE training done. Running SEMBAS scan... ==="
    EXPE_CKPT="$CARLOS_DIR/models/ppo_carlos_expe_final.zip"
    python "$SEMBAS_DIR/src/carlos_sembas_client.py" \
        --checkpoint "$EXPE_CKPT" \
        --algo ppo \
        --sps \
        --sensor-length 300 \
        2>&1 | tee /tmp/expe_sembas.log
    echo "Scan output written to: $SEMBAS_DIR/src/boundary_expe_final.json"
}

case "$EXPERIMENT" in
    expd) run_expd ;;
    expe) run_expe ;;
    both) run_expd; run_expe ;;
    *) echo "Usage: bash run_expd_expe.sh [expd|expe|both]"; exit 1 ;;
esac

echo ""
echo "All done. Compare results:"
echo "  python $SEMBAS_DIR/src/analyze_results.py"
