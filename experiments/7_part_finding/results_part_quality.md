# T-2: Label-free part-quality check and self-repair (2026-11-30) — PASS

Script: `experiments/7_part_finding/part_quality_check.py` (CPU, 1.7s, zero true tissue labels).

## Method
Given any candidate partition and 512 unlabeled training targets:
1. Fit `<= V` discrete codes to each part's cell patterns and measure its reconstruction MSE.
2. If any part exceeds `tol = 0.005`, first reassign any high-error boundary cell to an adjacent part whose discrete codes reduce its error by >= 4×; if a part still exceeds `tol`, split it via local CMI restricted to that part and keep the split if it halves MSE.

## Results (4 worlds)

| World | Condition | Before ARI (K) | After ARI (K) | Splits / Moves | Final MSE |
|---|---|---:|---:|---:|---:|
| square 3×3 (9 parts) | merged (-2) | 0.785 (K=7) | **1.000 (K=9)** | 2 / 0 | 0.00000 |
| square 3×3 (9 parts) | shifted (+1 col) | 0.627 (K=9) | 0.627 (K=9) | 0 / 0 | 0.00000 |
| square 3×3 (9 parts) | target-cmi raw | 1.000 (K=9) | 1.000 (K=9) | 0 / 0 | 0.00000 |
| square 5×5 (25 parts) | merged (-2) | 0.920 (K=23) | **1.000 (K=25)** | 2 / 0 | 0.00000 |
| square 5×5 (25 parts) | shifted (+1 col) | 0.653 (K=25) | 0.653 (K=25) | 0 / 0 | 0.00000 |
| square 5×5 (25 parts) | target-cmi raw | 1.000 (K=25) | 1.000 (K=25) | 0 / 0 | 0.00000 |
| irregular seed 0 | merged (-2) | 0.775 (K=7) | **0.968 (K=9)** | 2 / 0 | 0.00000 |
| irregular seed 0 | shifted (+1 col) | 0.538 (K=9) | **0.563 (K=9)** | 0 / 6 | 0.00000 |
| irregular seed 0 | target-cmi raw | 0.811 (K=9) | 0.811 (K=9) | 0 / 0 | 0.00000 |
| irregular seed 1 | merged (-2) | 0.729 (K=7) | **0.991 (K=9)** | 2 / 0 | 0.00000 |
| irregular seed 1 | shifted (+1 col) | 0.539 (K=9) | **0.593 (K=9)** | 0 / 11 | 0.00000 |
| irregular seed 1 | target-cmi raw | 0.816 (K=9) | 0.816 (K=9) | 0 / 0 | 0.00000 |

## Honest limitation
On silent background cells (variance = 0 across all targets), a label-free reconstruction check cannot detect boundary shifts because silent cells have 0 error under any part assignment (seen in the square +1 col rows, where a 1-cell shift stays inside the silent border). It catches and repairs every merged part and every misplaced active cell cleanly with zero false splits on already-valid `target-cmi` partitions.
