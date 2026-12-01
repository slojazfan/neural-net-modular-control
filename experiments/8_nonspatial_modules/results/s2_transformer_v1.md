# S-2 TinyTransformer v1 (T-14): First run (8 seeds, cuda, 983.7s) — FAIL (invalid base)

Run on Colab T4 (`levin_s2_transformer.ipynb`), 2026-11-30.

## Results
- Discovered FFN modules per seed: `[4, 8, 7, 8, 8, 8, 7, 8]` (true tasks: 4)
- Base accuracy (all 4 tasks): **51.7%** (untouched 3: **53.2%**) — **INVALID / UNDER-TRAINED** (chance = 12.5%, need >= 90% base before edit comparison is meaningful)

| Method | New task | Untouched 3 | Retention drop |
|---|---:|---:|---:|
| Module-code search | 32.6% | 53.2% | **+0.00 pp** |
| Full fine-tuning | 34.7% | 34.3% | +18.88 pp |
| LoRA (rank 2) | 27.4% | 31.2% | +21.94 pp |
| Activation steering | 35.4% | 45.5% | +7.68 pp |

## Diagnosis (two root causes)
1. **Discovery found the 8 output digits instead of the 4 tasks (`[4, 8, 7, 8, 8, 8, 7, 8]`):**
   In `discover_ffn_modules`, attribution was computed per example against `logits.max(dim=-1).values` across an 8-class shared vocabulary (`VOCAB_VAL = 8`). Neurons that fire for a specific output digit (0..7) share similar per-example attribution profiles, causing spectral clustering to split into ~8 output-class clusters instead of 4 task/skill modules.
2. **Base model severely under-trained in Phase 2 (51.7% accuracy):**
   With `D_FF = 128`, `steps2 = 1500`, and additive code modulation competing with 16 modular-arithmetic functions (`4 tasks x 4 rules mod 8`) plus `leak_cost = 0.4`, the network never reached high base accuracy before the edit test.

## Positive signal
Even under severe under-training and over-split modules, module-code search still maintained **+0.00 pp** retention drop on the 3 untouched tasks, whereas fine-tuning (`+18.88 pp`), LoRA (`+21.94 pp`), and activation steering (`+7.68 pp`) all caused large collateral drops.

## Next fix (v2)
- Check Phase-1 vs Phase-2 accuracy separately so we verify the base transformer reaches >= 95% before testing editing.
- Fix module discovery so it clusters by **input/routing co-activation** (or class-marginalized attribution across output logits, e.g., `L2` norm of the full logit Jacobian) rather than single top-logit class identity, and test on CPU `--quick` first before any GPU run.
