#!/usr/bin/env bash
# Pre-registered experiments (2026-11-29):
#
# 1. T-11 (Better part-finding): Phase-2 steering with --partfinder target-cmi on held-out irregular (world-seed 1)
#    and large 25-square worlds (8 seeds each).
#    Pass criterion (from PLAN.md): discovered-part best search within 10 points of true parts (validity: true >= 80%).
#
# 2. T-16 (8-option cliff diagnostic): 9 square tissues, 8 options, true parts only, 4 seeds each.
#    - opt8_oracle: bypass encoder with ground-truth one-hot option IDs (tests whether NCA itself handles 8 options).
#    - opt8_gumbel: learned encoder with --encode-noise (tests whether noise=False codebook collapse caused the cliff).
#    Pass criterion: best search >= 80% on opt8_gumbel (or opt8_oracle >= 80% confirms encoder collapse as root cause).

set -e
mkdir -p logs

case "${1:-all}" in
  cmi)
    python levin_scale.py --skip-grid --partfinder target-cmi --irregular --world-seed 1 --out cmi_irreg1 > logs/cmi_irreg1.log 2>&1 &
    python levin_scale.py --skip-grid --partfinder target-cmi --side 25 --tissues 25 --out cmi_big25 > logs/cmi_big25.log 2>&1 &
    wait
    ;;
  opt8)
    python levin_scale.py --true-only --options 8 --codes 8 --seeds 4 --oracle-codes --out opt8_oracle > logs/opt8_oracle.log 2>&1 &
    python levin_scale.py --true-only --options 8 --codes 8 --seeds 4 --encode-noise --out opt8_gumbel > logs/opt8_gumbel.log 2>&1 &
    wait
    ;;
  all)
    bash "$0" cmi
    bash "$0" opt8
    ;;
esac
echo "Done. Check */summary.md and logs/*.log"
