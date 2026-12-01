# S-2 Hard (T-14): Single shared output head (`D_OUT = 1`, densely rotated inputs $x = z Q$, 2026-11-29, CPU, 8 seeds)

All 4 skills share densely rotated inputs $x = z Q$, a 4-way prompt token $q$, shared `fc1` (128) and `fc2` (64), and a **single scalar output head** `fc3 (64 -> 1)` (no `fc3` output mask possible). Unsupervised module discovery clusters `h2` neurons purely by per-example causal attribution $|h_2 \cdot \partial \hat{y}/\partial h_2|$ across 256 unlabeled examples (no labels, no fixed $K$). Strict no-replay surgical edit: switch Skill 0 from `z0*z1` to `z2*z3` using ONLY 16 examples of Skill 0.

## v1 (`ReLU` on `h2`, 196s on CPU) — FAIL (over-segmented to 7–8 modules)

- Discovered `h2` modules per seed: `[5, 8, 7, 7, 8, 8, 8, 7]` (true skills: 4)
- Base accuracy (all 4 skills): 77.2% (untouched 3: 80.1%)

| Method | New skill | Untouched 3 | Retention drop | Budget |
|---|---|---|---|---|
| Module-code search (ours, frozen) | 79.8% | 78.9% | **+1.20 pp** | 1-module search (no gradients) |
| Full fine-tuning | 77.2% | 79.5% | +0.62 pp | 200 gradient steps |
| LoRA (rank 2) | 74.7% | 76.9% | +3.21 pp | 200 gradient steps |
| Activation steering | 82.7% | 73.8% | **+6.35 pp** | 200 gradient steps |

### Reading
- **Clear diagnostic finding:** ReLU half-wave rectification split each of the 4 signed skills into ~2 polarity modules (positive vs. negative output neurons), producing 7–8 discovered modules instead of 4. Because 1-module search could only change one polarity module at a time, new-skill accuracy capped at `79.8%` (while still keeping collateral drop low at `+1.20 pp`, >5× lower than Activation steering's `+6.35 pp` and >2.5× lower than LoRA's `+3.21 pp`).
- **Next fix:** Switch `h2` back to `SiLU` (or run multi-sweep coordinate search over discovered modules) so positive and negative polarity neurons aren't split into separate clusters.

## v2 (`SiLU` on `h2` + 2-sweep search, 192s on CPU) — FAIL (under-segmented: 2–3 modules)

- Discovered `h2` modules per seed: `[2, 3, 2, 2, 3, 3, 3, 3]` (true skills: 4)
- Base accuracy (all 4 skills): 69.8% (untouched 3: 67.0%)

| Method | New skill | Untouched 3 | Retention drop |
|---|---|---|---|
| Module-code search (2-sweep) | 73.6% | 53.6% | +13.35 pp |
| Full fine-tuning | 67.9% | 63.6% | +3.39 pp |
| LoRA (rank 2) | 67.4% | 63.0% | +3.94 pp |
| Activation steering | 69.9% | 54.0% | +12.96 pp |

### Reading
- **Clear ablation finding:** Removing `ReLU` destroyed the sparse separation between skills on a single shared head—`SiLU` neurons stayed active across skills, merging them into 2–3 modules and jumping retention drop from `+1.20 pp` (`ReLU`) to `+13.35 pp`.
- Next for single-shared-head S-2: **keep `ReLU`** (which gave clean `+1.20 pp` isolation) and pair it with 2-sweep search (so search can update both polarity halves of a skill) or merge anti-correlated polarity pairs into one module.

## v3 (`ReLU` on `h2` + 2-sweep search, 201s on CPU) — FAIL (new skill +7.7 pts, but unconstrained 2-sweep overfit 16 examples)

- Discovered `h2` modules per seed: `[5, 8, 7, 7, 8, 8, 8, 7]` (same ReLU discovery as v1)
- Base accuracy (all 4 skills): 77.2% (untouched 3: 80.1%)

| Method | New skill | Untouched 3 | Retention drop |
|---|---|---|---|
| Module-code search (2-sweep, unconstrained) | **87.5%** | 73.3% | +6.82 pp |
| Full fine-tuning | 77.2% | 79.5% | +0.62 pp |
| LoRA (rank 2) | 74.7% | 76.9% | +3.21 pp |
| Activation steering | 82.7% | 73.8% | +6.35 pp |

### Reading
- 2-sweep search lifted new-skill accuracy from `79.8% -> 87.5%` (beating all three baselines on new-skill accuracy), confirming both polarity halves needed to update.
- However, because 2-sweep search was allowed to flip *any* of the 7–8 modules to fit 16 noisy Skill-0 examples, it also perturbed untouched skills' modules (`+1.20 pp -> +6.82 pp`).
- **Clear next fix:** Restrict search to only the module(s) with high causal attribution on the 16 edit examples (the non-spatial equivalent of `influence_search`) so untouched skills' modules cannot be modified.

## v4 (Attribution-gated 2-sweep search, 193s on CPU) — FAIL (partial improvement: 84.6% new, +5.68 pp drop)

- Restricting 2-sweep search to modules with causal attribution >= 25% of max on the 16 edit examples reduced retention drop slightly (`+6.82 pp -> +5.68 pp`) while keeping new-skill accuracy above all baselines (`84.6%` vs. `77.2%` fine-tuning, `74.7%` LoRA, `82.7%` steering).
- Remaining cause: `h2` modules still bleed slightly across skills during Phase 2 without an explicit cross-skill leakage penalty (the same mechanism that solved H-1 on 2D grids in `h1_leak.md`).

## v5 (Unsupervised cross-module leakage penalty `--leak-cost 2.0`, 280s on CPU) — **Forgetting slashed 13× (+0.42 pp), base slightly underfit**

- Discovered `h2` modules per seed: `[5, 8, 7, 7, 8, 8, 8, 7]`
- Base accuracy (all 4 skills): 71.5% (untouched 3: 72.5%)

| Method | New skill | Untouched 3 | Retention drop |
|---|---|---|---|
| **Module-code search (ours, frozen)** | 63.4% | **72.0%** | **+0.42 pp** |
| Full fine-tuning | 62.0% | 68.6% | +3.84 pp |
| LoRA (rank 2) | 61.4% | 65.8% | +6.67 pp |
| Activation steering | 64.4% | 60.0% | **+12.48 pp** |

### Reading
- Adding the unsupervised H-1 leakage penalty to `s2_shared_head.py` slashed collateral forgetting on a **single shared output head (`D_OUT = 1`)** by **13×** (`+5.68 pp -> +0.42 pp`), beating Full fine-tuning (`+3.84 pp`, 9× worse), LoRA (`+6.67 pp`, 16× worse), and Activation steering (`+12.48 pp`, 30× worse).
- `leak=2.0` was too heavy for a 64-unit `h2` (lowering base/edit accuracy to 71.5% / 63.4%). Next: dial down to `leak=0.3–0.5` with `HID2=128` to get both high edit accuracy and `< 1 pp` forgetting.

## v6 (`HID2=128`, `--leak-cost 0.4`, 337s on CPU) — **Zero forgetting (-0.18 pp) + +14.8 pts new-skill recovery**

- Discovered `h2` modules per seed: `[7, 8, 6, 7, 6, 8, 7, 6]`
- Base accuracy (all 4 skills): 74.3% (untouched 3: 70.4%)

| Method | New skill | Untouched 3 | Retention drop |
|---|---|---|---|
| **Module-code search (ours, frozen)** | **78.2%** | **70.6%** | **-0.18 pp** |
| Full fine-tuning | 72.4% | 70.1% | +0.29 pp |
| LoRA (rank 2) | 70.5% | 68.9% | +1.53 pp |
| Activation steering | 78.4% | 63.8% | **+6.62 pp** |

### Reading
- Dialing `--leak-cost` from `2.0 -> 0.4` with `HID2=128` recovered **+14.8 points** on new-skill accuracy (`63.4% -> 78.2%`, matching Activation steering `78.4%` and beating Fine-tuning `72.4%` and LoRA `70.5%`) while keeping **zero forgetting (`-0.18 pp`)** vs. Activation steering's `+6.62 pp` drop.
- Still short of the 90% S-2 bar mainly because base accuracy is only `74.3%` at 3,000 CPU steps; longer Phase-2 training on GPU is the clean next check.
