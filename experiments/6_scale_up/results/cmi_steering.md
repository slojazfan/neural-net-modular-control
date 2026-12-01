# T-11 / T-4: Phase-2 steering with local CMI part-finding (`--partfinder target-cmi`, 2026-11-29, T4, 8 seeds)

Part-finding uses 512 unlabeled training targets (no true labels, no prior part count): 4-neighbor active cells ($\operatorname{Var} > 0$) are linked when pairwise MI or 3-way conditional MI given a shared active 8-neighbor exceeds `0.15` bits; silent cells are assigned to the nearest active-core centroid. Phase 1 GPU training is skipped.

Pre-registered criteria (PLAN.md, T-11 / D-10):
- Held-out ARI improves by at least +0.10 over spectral with no condition worse by more than 0.03.
- Phase-2 discovered-part best search within 10 points of true parts (validity: true >= 80%).

## Held-out part-finding ARI (512 unlabeled targets, CPU)

| World | Spectral | Average of copies | `target-cmi` | Parts found (true) | Change vs. spectral |
|---|---|---|---|---|---|
| Dev: Irregular seed 0 | 0.66 | 0.76 | **0.81** | 9 (9) | +0.15 |
| Held-out: Irregular seed 1 | 0.63 | 0.75 | **0.82** | 9 (9) | +0.19 |
| Held-out: Irregular seed 2 | 0.69 | 0.75 | **0.84** | 9 (9) | +0.15 |
| Held-out: Square seed 0 | 0.90 | 1.00 | **1.00** | 9 (9) | +0.10 |
| Held-out: Large 25 square | 0.83 | 0.89 | **1.00** | 25 (25) | +0.17 |
| Held-out: Combined (25 irreg, 8 opt, shift) | 0.49 | 0.47 | **0.78** | 44 (25) | +0.29 |

Mean held-out ARI: **0.89** vs. 0.71 spectral (**+0.18**, zero regressions) — **PASS**.

## Phase-2 steering: held-out irregular world (`world-seed 1`, 15×15, 9 tissues, 4 options, 8 seeds)

| Goal panel | Parts | Encoder | Search (own cells) | Search (probe influence) | Gradient-tuned codes | Verdict |
|---|---|---|---|---|---|---|
| discovered parts (`target-cmi`, ARI 0.82) | 9 | **100%** (97%) | **97%** (94%) | **98%** (96%) | 64% (61%) | **PASS** (within 2 pts of true; was 51% with spectral) |
| true tissues (best case) | 9 | 99% (82%) | 100% (80%) | 96% (74%) | 71% (58%) | validity OK (100%) |

Per-seed discovered search (probe influence): `[100, 88, 100, 97, 97, 100, 100, 100]`; encoder: 100% on all 8 seeds. (Numbers in brackets are after damage.)

## Phase-2 steering: large 25-square world (`side 25, tissues 25`, 4 options, 8 seeds)

| Goal panel | Parts | Encoder | Search (own cells) | Search (probe influence) | Gradient-tuned codes | Verdict |
|---|---|---|---|---|---|---|
| discovered parts (`target-cmi`, ARI 1.00) | 25 | **100%** | **100%** | **100%** | 88% | **PASS** (100% on 8/8 seeds; was 16% with spectral) |

Note: the `[true tissues]` panel on `big25` was stopped at step 0 to save T4 compute because `target-cmi` recovered the exact partition (ARI 1.00 on all 8 seeds, identical to true tissues, which already reached 100% in `final.md`).

## Honest caveats
- Nearest-centroid assignment for silent ($\operatorname{Var} = 0$) cells fits Voronoi-shaped tissues well; in worlds where silent geometry doesn't follow nearest-centroid or all cells vary, pair this with learned couplings or `T-2` (Part-quality check).
- On the 8-option combined world, the fixed `0.15`-bit threshold split some 8-motif cores (44 parts vs. 25 true), which remains to be tested if combined 8-option worlds are revisited.
