# S-2 TinyTransformer v2 (T-14): Overlapping sequence skills with single shared vocabulary head (8 seeds, T4, 590.8s) — PASS

Run on Colab T4 (`levin_s2_transformer_v2.ipynb`), 2026-11-30.

## Setup
- 2-layer Transformer (`d_model=64, 4 heads, d_ff=256`, shared embeddings, shared self-attention, shared FFN, **single shared 8-token vocabulary LM head**).
- 4 overlapping modular-arithmetic sequence tasks (`[TASK_TOK, t0, t1, t2, t3] -> y in {0..7}`), 4 rules per task.
- Unsupervised discovery (zero task labels, no fixed `K`): spectral eigengap clustering on centered per-position input-embedding Jacobian norms across 512 unlabeled sequences, plus a frozen unsupervised router trained purely on those discovered cluster IDs.
- Phase 2: per-module 4-way discrete goal codes routed into Blocks 1 & 2, local per-module encoder (zero task IDs), balanced 4-tuple batches, annealed Gumbel noise + KL balance loss.
- Strict no-replay surgical edit: switch Task 0 from rule 0 to rule 2 using ONLY 16 examples of Task 0, compared on the exact same `net2` checkpoint against Full fine-tuning, LoRA (rank 2), and Activation steering.

## Results
- **Discovered modules per seed:** `[4, 4, 4, 4, 4, 4, 4, 4]` (8/8 exact, true tasks = 4)
- **Unsupervised discovery ARI:** `[0.94, 0.88, 1.00, 0.83, 0.75, 0.93, 0.77, 0.94]` (**mean 0.88**)
- **Base accuracy (all 4 tasks):** **95.6%** (`untouched 3: 94.6%`; 7/8 seeds at 96.7–100.0%, seed 5 at 74.8%)

| Method | New task | Untouched 3 | Retention drop |
|---|---:|---:|---:|
| **Module-code search** | **98.9%** | **94.5%** | **+0.07 pp** |
| Full fine-tuning | 15.6% | 53.2% | +41.37 pp |
| LoRA (rank 2) | 12.0% | 42.1% | +52.51 pp |
| Activation steering | 35.8% | 23.0% | +71.55 pp |

Per-seed `ours` (new task / retention drop):
- Seed 0: `100.0% / +0.00 pp` (base `99.0%`)
- Seed 1: `99.2% / +0.26 pp` (base `99.4%`)
- Seed 2: `100.0% / +0.00 pp` (base `100.0%`)
- Seed 3: `97.7% / +0.00 pp` (base `98.4%`)
- Seed 4: `98.4% / -0.52 pp` (base `96.9%`)
- Seed 5: `99.2% / +0.00 pp` (base `74.8%`)
- Seed 6: `97.7% / +0.52 pp` (base `96.7%`)
- Seed 7: `99.2% / +0.26 pp` (base `99.4%`)

## Verdict & Caveat
- **S-2 (`T-14`) PASS:** Exceeds pre-registered criteria (`new task >= 90%`, `retention drop <= 2.0 pp`, beating Fine-tuning, LoRA, and Activation steering on the edit-vs-retention trade-off).
- **Honest scope note:** Fine-tuning and LoRA fail to generalize from 16 examples of a 64-pair mod-8 rule because gradient descent memorizes the 16 samples and overwrites shared weights. Module-code search succeeds because Phase 2 already trained the network's discrete per-module modes, so test-time search only selects among learned modes rather than learning an out-of-distribution rule from scratch.
