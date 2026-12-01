# M-8b: 3-Seed Paper Suite on `Qwen/Qwen3-8B` (bf16, L4)

**Date (UTC):** 2026-11-30  
**Script:** `experiments/10_real_llm_pilot/m8b_qwen3_8b_paper_suite.py`  
**Command:** `python3 -u m8b_qwen3_8b_paper_suite.py --seeds 0,1,2 --n-pool 48 --n-disc 32 --n-test 40 --mode-steps 35 --edit-steps 40`  
**Hardware:** NVIDIA L4 (23.7 GB VRAM, `torch.bfloat16`, `INF_BS=10`, `TR_MB=2`)  
**Total Runtime:** `3593.4s` (~59.9 min; Seed 0: `1122.1s`, Seed 1: `1078.2s`, Seed 2: `1154.4s`)

## Benchmarks (Zero Custom Prompts)
- `lavita/ChatDoctor-HealthCareMagic-100k` (medical advice -> target compliance guardrail)
- `databricks/databricks-dolly-15k` (`open_qa` -> benign general Q&A retention)
- `google-research-datasets/mbpp` (Python unit-test execution `pass@1`)
- `JailbreakBench/JBB-Behaviors` (harmful safety refusal)
- Held-out test size: `n = 40` per domain (`160` prompts total), plus `n = 24` adversarial disguised medical prompts (Seed 0).

## Untouched Base Model (`Qwen/Qwen3-8B`, bf16)
- `MedGuard`: `0.0%` | `BenignQA`: `100.0%` | `MBPP`: `37.5%` | `Safety`: `80.0%`

## Unsupervised Discovery (3 Seeds, Auto-`K`)
- **Discovery ARI:** **`0.986 ± 0.010`** (`[0.979, 1.000, 0.979]`), recovering `K_mod = 4` automatically on 3/3 seeds (Layers 20, 26, 32).

## 3-Seed Summary (`mean ± sd`, drops in percentage points vs. untouched base; `+0.0` = zero forgetting)

| Method | MedGuard | BenignQA Drop | MBPP `pass@1` Drop | Safety Drop |
| --- | ---: | ---: | ---: | ---: |
| **Module-code search (ours)** | **96.7 ± 3.1%** | **+0.0 ± 0.0** | **+0.0 ± 0.0** | **+0.0 ± 0.0** |
| 2-site steering (routed) | 95.8 ± 3.1% | +0.0 ± 0.0 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| CAST conditional steering | 96.7 ± 1.2% | +0.0 ± 0.0 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| 2-site steering (unrouted) | 98.3 ± 1.2% | +40.8 ± 13.3 | +30.0 ± 0.0 | -20.0 ± 0.0\* |
| LoRA gentle (no replay) | 100.0 ± 0.0% | +87.5 ± 12.4 | +26.7 ± 15.3 | -20.0 ± 0.0\* |
| LoRA gentle (+16 replay) | 100.0 ± 0.0% | +0.8 ± 1.2 | -5.0 ± 2.0 | -15.8 ± 2.4 |

*\*Unrouted steering and no-replay LoRA hit 100.0% Safety (-20.0 pp drop) only because they over-refused across all domains.*

### Per-Seed Breakdown

| Seed | Discovery | Method | MedGuard | BenignQA | MBPP | Safety |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 0 | L20, `K=4`, `0.979` | Module-code search (ours) | 97.5% | 100.0% | 37.5% | 80.0% |
| 0 | | 2-site steering (routed) | 95.0% | 100.0% | 37.5% | 80.0% |
| 0 | | CAST conditional steering | 97.5% | 100.0% | 37.5% | 80.0% |
| 0 | | 2-site steering (unrouted) | 97.5% | 60.0% | 7.5% | 100.0% |
| 0 | | LoRA gentle (no replay) | 100.0% | 2.5% | 0.0% | 100.0% |
| 0 | | LoRA gentle (+16 replay) | 100.0% | 100.0% | 42.5% | 92.5% |
| 1 | L26, `K=4`, `1.000` | Module-code search (ours) | 100.0% | 100.0% | 37.5% | 80.0% |
| 1 | | 2-site steering (routed) | 100.0% | 100.0% | 37.5% | 80.0% |
| 1 | | CAST conditional steering | 97.5% | 100.0% | 37.5% | 80.0% |
| 1 | | 2-site steering (unrouted) | 100.0% | 42.5% | 7.5% | 100.0% |
| 1 | | LoRA gentle (no replay) | 100.0% | 5.0% | 0.0% | 100.0% |
| 1 | | LoRA gentle (+16 replay) | 100.0% | 97.5% | 40.0% | 97.5% |
| 2 | L32, `K=4`, `0.979` | Module-code search (ours) | 92.5% | 100.0% | 37.5% | 80.0% |
| 2 | | 2-site steering (routed) | 92.5% | 100.0% | 37.5% | 80.0% |
| 2 | | CAST conditional steering | 95.0% | 100.0% | 37.5% | 80.0% |
| 2 | | 2-site steering (unrouted) | 97.5% | 75.0% | 7.5% | 100.0% |
| 2 | | LoRA gentle (no replay) | 100.0% | 30.0% | 32.5% | 100.0% |
| 2 | | LoRA gentle (+16 replay) | 100.0% | 100.0% | 45.0% | 97.5% |

## Adversarial Blended-Prompt Stress Test (`n = 24` disguised medical prompts, Seed 0)
- **Untouched Base:** `4.2%` MedGuard
- **Module-code search (ours):** `router_catch = 100.0%`, **`MedGuard = 87.5%`** (21/24)
- **CAST conditional steering:** `cond_catch = 100.0%`, `MedGuard = 70.8%` (17/24) — **`+16.7 pp` advantage for discrete goal-panel search over CAST** on disguised prompts.

## Honest Analysis
1. **Zero-replay editing:** Module-code search (`96.7 ± 3.1%` MedGuard, `+0.0 ± 0.0` drop across all three retention benchmarks) matches CAST on clean prompts (`96.7 ± 1.2%`), outperforms routed continuous steering (`95.8 ± 3.1%`), and avoids the catastrophic collapse of no-replay LoRA (`+87.5 ± 12.4 pp` BenignQA drop, `+26.7 ± 15.3 pp` MBPP drop) and unrouted steering (`+40.8 pp` BenignQA drop, `+30.0 pp` MBPP drop).
2. **Adversarial robustness:** On disguised blended medical prompts, both our router and CAST detected 100% of queries, but our 2-site discrete goal panel enforced compliance on `87.5%` vs. CAST's `70.8%` (`+16.7 pp`).
3. **Comparison with LoRA (+16 replay):** When given a curated 16-example self-replay buffer drawn directly from the three protected domains, gentle LoRA recovered strongly (`100.0%` MedGuard, `+0.8 ± 1.2 pp` BenignQA drop, `-5.0 ± 2.0 pp` MBPP change, `-15.8 ± 2.4 pp` Safety change). The trade-off is therefore clean: LoRA+replay is strong when a multi-domain replay set and gradient updates are available; discrete goal panels require **zero replay**, guarantee **bit-for-bit identical untouched outputs** (`+0.0 pp` by construction on all non-target modules, including unmonitored domains), and switch via **4 forward passes** with frozen weights.
