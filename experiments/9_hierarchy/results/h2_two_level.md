# H-2 (T-21): True 2-level hierarchy — 4 organs × 4 tissues (2026-11-30, T4, 4 seeds, 308s)

World: 20×20 grid, 16 tissues of 5×5 cells grouped into 4 organs of 2×2 tissues (10×10 cells). Each organ has 4 cyclic macro-patterns over 4 interior motifs; each cell receives a 4-way coarse organ code and a 5-way fine tissue override code (`0` = follow organ, `1..4` = override to motif `0..3`), trained with `--leak-cost 2.0` (alternating organ/tissue perturbations), grouped 1×1 `conv2d`, CUDA FP16 AMP, and early stopping (`--stop-err 0.001`).

## Result: **PASS on both H2-P1 and H2-P2 (5 minutes total on T4)**

- Held-out error per seed: `[0.0006, 0.0007, 0.0010, 0.0008]` (early-stopped at step 500)
- **Organ-level retargeting (coarse-then-fine):** **100.0%** `[100, 100, 100, 100]` in **16 trial runs**
- **Organ-level retargeting (flat 16-tissue baseline):** 99.2% `[100, 100, 97, 100]` in **64 trial runs**
- **Single-tissue surgical override:** **100.0%** target accuracy, **0.00%** sibling-tissue error rate

### Verdict against pre-registered criteria (`PLAN.md`, `T-21`)
- **H2-P1 (>= 90% in <= 1/3 flat trials): PASS** (`100.0%` in `16` vs `64` trials = `1/4` the trial budget).
- **H2-P2 (>= 90% override, <= 1% sibling error): PASS** (`100.0%` target accuracy, `0.00%` sibling error).
- Unblocks **H-3 (`T-22`, Discovered 2-level hierarchy)**: discover both tissue and organ boundaries automatically from unlabeled targets (e.g., hierarchical CMI: high intra-tissue CMI defines tissues, cross-tissue CMI across organ macro-patterns defines organs) and verify steering stays within 10 points of H-2.
