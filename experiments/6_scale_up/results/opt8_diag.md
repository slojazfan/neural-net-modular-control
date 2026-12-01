# T-16 diagnostic: encoder collapse vs. NCA capacity on 8 options (2026-11-29, T4, 4 seeds)

World: 15×15, 9 square tissues, 8 options, 8 codes, independent rule, true parts only (`--true-only`), 2000 steps.
Pre-registered criterion: `opt8_gumbel` best search >= 80% passes directly; `opt8_oracle` >= 80% confirms encoder/codebook collapse (not NCA capacity) as root cause.

| Variant | Held-out error per seed | Encoder | Search (probe influence) | Search (own cells) | Gradient codes | Verdict |
|---|---|---|---|---|---|---|
| control (`screen8.md`, `noise=False`) | 0.020, 0.025 | 0% | 0% | 0% | — | control |
| `opt8_gumbel` (`noise=True` in `encode`) | 0.0204, 0.0002, 0.0107, 0.0057 | 28% [0, 100, 3, 9] | 31% [0, 100, 6, 19] | 29% [0, 100, 0, 16] | 16% | FAIL (partial rescue) |
| `opt8_oracle` (ground-truth one-hot codes) | 0.0002, 0.0003, 0.0002, 0.0002 | 0% (untrained) | **100%** [100, 100, 100, 100] | **100%** [100, 100, 100, 100] | 58% | **CONFIRMS ROOT CAUSE** |

## Reading

- **NCA capacity and rollout length are ruled out.** With ground-truth one-hot codes (`opt8_oracle`), the NCA converges by step 200 (`0.0011–0.0016`) and reaches **100% search accuracy on 4 of 4 seeds** (`0.0002` error).
- **The entire 8-option cliff is encoder codebook collapse.** Adding Gumbel noise alone raised search from 0% to 31% (1 of 4 seeds reached 100%), showing noise helps escape collapse on some seeds but is not enough on its own.
- **Next fix to test:** Add a marginal code-usage entropy / load-balancing loss on the batch-mean softmax distribution $\bar{p}$ during training (with Gumbel noise) so all $V$ codes stay active across all seeds.

## Follow-up fix: Gumbel noise + marginal code-usage balance loss (2026-11-29, T4, 4 seeds)

Added $w \sum_m D_{\text{KL}}(\bar{p}_m \,\|\, \text{Uniform}(V))$ on the batch-mean softmax code distribution $\bar{p}_m$ alongside `noise=True` in `encode()`. Pre-registered pass criterion: best search >= 80% (mean of 4 seeds).

| Variant | Held-out error per seed | Encoder | Search (probe influence) | Search (own cells) | Gradient codes | Verdict |
|---|---|---|---|---|---|---|
| `opt8_bal005` (`--encode-noise --code-bal 0.05`) | 0.0002, 0.0003, 0.0002, 0.0002 | **100%** [100, 100, 100, 100] | **100%** [100, 100, 100, 100] | **100%** [100, 100, 100, 100] | 99% | **PASS** |
| `opt8_bal020` (`--encode-noise --code-bal 0.20`) | 0.0004, 0.0006, 0.0003, 0.0003 | **100%** [100, 100, 100, 100] | **100%** [100, 100, 100, 100] | **100%** [100, 100, 100, 100] | 100% | **PASS** |

Reading: both balance weights pass cleanly at **100% on 4 of 4 seeds**. `bal=0.05` converges faster and matches the `opt8_oracle` held-out error floor (`0.0002–0.0003`), so `0.05` is the preferred default (D-14).
