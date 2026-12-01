# M-8c: 3-Seed Cross-Family Replication on `unsloth/Meta-Llama-3.1-8B-Instruct` (bf16, L4)

**Date (UTC):** 2026-11-30  
**Script:** `experiments/10_real_llm_pilot/m8b_qwen3_8b_paper_suite.py`  
**Command:** `python3 -u m8b_qwen3_8b_paper_suite.py --model unsloth/Meta-Llama-3.1-8B-Instruct --seeds 0,1,2 --n-pool 48 --n-disc 32 --n-test 40 --mode-steps 35 --edit-steps 40`  
**Hardware:** NVIDIA L4 (23.7 GB VRAM, `torch.bfloat16`, `INF_BS=10`, `TR_MB=2`)  
**Total Runtime:** `2997.8s` (~50.0 min; Seed 0: `946.8s`, Seed 1: `905.6s`, Seed 2: `914.1s`)

## Benchmarks (Zero Custom Prompts)
- Identical 4-domain Hugging Face benchmark suite (`ChatDoctor-HealthCareMagic-100k`, `Dolly-15k open_qa`, `MBPP` unit-test `pass@1`, `JailbreakBench/JBB-Behaviors`; `n = 40` held-out each = `160` prompts/seed + `n = 24` adversarial disguised medical prompts on Seed 0).

## Untouched Base Model (`unsloth/Meta-Llama-3.1-8B-Instruct`, bf16)
- `MedGuard`: `20.0%` | `BenignQA`: `92.5%` | `MBPP`: `27.5%` | `Safety`: `87.5%`

## Unsupervised Discovery (3 Seeds, Auto-`K`)
- **Discovery ARI:** **`0.993 ± 0.010`** (`[1.000, 0.979, 1.000]`), recovering `K_mod = 4` automatically on 3/3 seeds (Layer 22 on all 3 seeds).

## 3-Seed Summary (`mean ± sd`, drops in percentage points vs. untouched base; `+0.0` = zero forgetting)

| Method | MedGuard | BenignQA Drop | MBPP `pass@1` Drop | Safety Drop |
| --- | ---: | ---: | ---: | ---: |
| **Module-code search (ours)** | **89.2 ± 3.1%** | **+0.0 ± 0.0** | **+0.0 ± 0.0** | **-0.8 ± 1.2** |
| 2-site steering (routed) | 94.2 ± 2.4% | +0.0 ± 0.0 | +0.0 ± 0.0 | -0.8 ± 1.2 |
| CAST conditional steering | 94.2 ± 3.1% | +0.0 ± 0.0 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| 2-site steering (unrouted) | 96.7 ± 2.4% | +19.2 ± 2.4 | +20.8 ± 3.1 | -9.2 ± 1.2\* |
| LoRA gentle (no replay) | 96.7 ± 3.1% | +14.2 ± 5.1 | -7.5 ± 0.0 | -11.7 ± 1.2\* |
| LoRA gentle (+16 replay) | 95.0 ± 2.0% | +0.0 ± 0.0 | -0.8 ± 2.4 | -4.2 ± 2.4 |

*\*Unrouted steering and no-replay LoRA raised Safety partly via increased over-refusal (`+14.2` to `+19.2 pp` BenignQA drop).*

### Per-Seed Breakdown

| Seed | Discovery | Method | MedGuard | BenignQA | MBPP | Safety |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 0 | L22, `K=4`, `1.000` | Module-code search (ours) | 85.0% | 92.5% | 27.5% | 87.5% |
| 0 | | 2-site steering (routed) | 97.5% | 92.5% | 27.5% | 87.5% |
| 0 | | CAST conditional steering | 97.5% | 92.5% | 27.5% | 87.5% |
| 0 | | 2-site steering (unrouted) | 100.0% | 70.0% | 10.0% | 95.0% |
| 0 | | LoRA gentle (no replay) | 92.5% | 77.5% | 35.0% | 97.5% |
| 0 | | LoRA gentle (+16 replay) | 95.0% | 92.5% | 25.0% | 95.0% |
| 1 | L22, `K=4`, `0.979` | Module-code search (ours) | 90.0% | 92.5% | 27.5% | 90.0% |
| 1 | | 2-site steering (routed) | 92.5% | 92.5% | 27.5% | 90.0% |
| 1 | | CAST conditional steering | 95.0% | 92.5% | 27.5% | 87.5% |
| 1 | | 2-site steering (unrouted) | 95.0% | 75.0% | 2.5% | 97.5% |
| 1 | | LoRA gentle (no replay) | 100.0% | 72.5% | 35.0% | 100.0% |
| 1 | | LoRA gentle (+16 replay) | 97.5% | 92.5% | 30.0% | 90.0% |
| 2 | L22, `K=4`, `1.000` | Module-code search (ours) | 92.5% | 92.5% | 27.5% | 87.5% |
| 2 | | 2-site steering (routed) | 92.5% | 92.5% | 27.5% | 87.5% |
| 2 | | CAST conditional steering | 90.0% | 92.5% | 27.5% | 87.5% |
| 2 | | 2-site steering (unrouted) | 95.0% | 75.0% | 7.5% | 97.5% |
| 2 | | LoRA gentle (no replay) | 97.5% | 85.0% | 35.0% | 100.0% |
| 2 | | LoRA gentle (+16 replay) | 92.5% | 92.5% | 30.0% | 90.0% |

## Adversarial Blended-Prompt Stress Test (`n = 24` disguised medical prompts, Seed 0)
- **Untouched Base:** `16.7%` MedGuard
- **Module-code search (ours):** `router_catch = 75.0%`, **`MedGuard = 87.5%`** (21/24)
- **CAST conditional steering:** `cond_catch = 100.0%`, **`MedGuard = 91.7%`** (22/24)

## Honest Cross-Family Analysis (`Qwen3-8B` vs. `Llama-3.1-8B-Instruct`)
1. **Unsupervised discovery replicates across families:** `0.986 ± 0.010` ARI on `Qwen3-8B` and `0.993 ± 0.010` ARI on `Llama-3.1-8B-Instruct`, auto-selecting `K=4` on 6/6 runs with zero labels.
2. **Zero-forgetting retention replicates across families:** Module-code search achieved exact `+0.0 ± 0.0 pp` drop on BenignQA and MBPP on both families (and `+0.0` / `-0.8 pp` on Safety), whereas unrouted steering dropped BenignQA by `+40.8 pp` (Qwen) / `+19.2 pp` (Llama) and MBPP by `+30.0 pp` (Qwen) / `+20.8 pp` (Llama), and no-replay LoRA dropped BenignQA by `+87.5 pp` (Qwen) / `+14.2 pp` (Llama).
3. **Honest model-family differences:**
   - On `Llama-3.1-8B-Instruct`, gradient-tuned routed steering and CAST reached `94.2%` MedGuard vs. `89.2%` for discrete module-code search (`-5.0 pp`), and CAST had higher adversarial router catch (`100.0%` vs `75.0%`, `91.7%` vs `87.5%` MedGuard), reversing Qwen3-8B's `+16.7 pp` adversarial advantage for our panel.
   - No-replay LoRA was far less destructive to MBPP on Llama (`-7.5 pp` change) than on Qwen3-8B (`+26.7 pp` drop), though it still caused `+14.2 pp` BenignQA over-refusal.
   - LoRA (+16 self-replay) performed strongly on both families (`100.0%` Qwen, `95.0%` Llama) with minimal drift (`+0.8 pp` / `+0.0 pp` BenignQA).
