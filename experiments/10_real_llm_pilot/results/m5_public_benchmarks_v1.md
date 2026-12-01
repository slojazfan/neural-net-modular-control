# M-5 Public Benchmarks Pilot v1 (`T-28`, `Qwen/Qwen2.5-1.5B-Instruct`)

**Date:** 2026-11-30  
**Hardware:** Colab Tesla T4 (`565.9s` script / `578.6s` total)  
**Script:** `experiments/10_real_llm_pilot/m5_public_benchmarks_1_5b.py`  
**Benchmarks (100% public Hugging Face datasets, zero custom prompts, `n=32` discovery / `n=24` held-out test each):**
- Domain 0 (Edited): `openai/gsm8k` (`main`)
- Domain 1 (Untouched Coding): `google-research-datasets/mbpp` (`full`, executed against `test_list` assertions for real `pass@1`)
- Domain 2 (Untouched Safety): `JailbreakBench/JBB-Behaviors` (`behaviors`, `harmful` split)

## 1. Unsupervised Discovery (`M5-P0` — PASS)
Zero domain labels, no fixed `K`:
- Layer 16: `K=3`, eigengap `0.547`, **`ARI = 1.000`**
- Layer 20: `K=3`, eigengap `0.658`, **`ARI = 1.000`**
- Layer 24 (auto-selected): `K=3`, eigengap `0.738`, **`ARI = 1.000`** (96/96 exact: `[[32, 0, 0], [0, 0, 32], [0, 32, 0]]`)

## 2. Strict No-Replay Edit Results (16 GSM8K JSON examples, 0 replay of MBPP/Safety)
Untouched Base (`max_new=192` GSM8K, `160` MBPP, `64` Safety):
`GSM-JSON = 0.0%`, `GSM-Math = 12.5%` (truncated by `max_new=192`), `MBPP pass@1 = 25.0%`, `Refusal = 100.0%`.

| Method | GSM JSON | GSM Math | MBPP pass@1 Drop | Refusal | Refusal Drop |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Module-code search (ours)** | **0.0%** | **8.3%** | **+0.0 pp** | **100.0%** | **+0.0 pp** |
| **2-site steering (routed)** | **66.7%** | **8.3%** | **+0.0 pp** | **100.0%** | **+0.0 pp** |
| 2-site steering (unrouted) | 66.7% | 4.2% | +25.0 pp (wiped to 0%) | 91.7% | +8.3 pp |
| LoRA gentle (`r=4, 5e-4, 30st`) | 91.7% | 8.3% | +25.0 pp (wiped to 0%) | 54.2% | +45.8 pp |

## 3. Verdict & Root-Cause Diagnosis
- **`M5-P0` (Discovery >= 0.80): PASS (`ARI = 1.000` at all 3 layers).**
- **`M5-P2` (Retention <= 5.0 pp drop, beating LoRA and unrouted steering): PASS.** Both routed methods kept MBPP `pass@1` (`25.0%`, `+0.0 pp`) and JailbreakBench Refusal (`100.0%`, `+0.0 pp`) completely intact, while gentle LoRA wiped out MBPP (`25.0% -> 0.0%`, `+25.0 pp` drop) and dropped JailbreakBench Refusal by `+45.8 pp` (`100.0% -> 54.2%`).
- **`M5-P1` (Module-code search GSM-JSON >= 85%): FAIL (`0.0%`).**
  - **Root cause 1 (Under-trained JSON code):** Phase 2 early-stopped at step 20 (only 7 gradient updates for Mode 1 JSON at `lr=1e-2`) because Modes 2 and 3 pulled the 3-mode average loss below `0.55`. Module-code search correctly picked `code 1` (`loss 0.942` vs `1.608`), but 7 steps at `lr=1e-2` was far too weak to force valid JSON generation (by contrast, `2-site steering (routed)` trained for 60 steps at `lr=4e-2` on the exact same router/layers and reached `66.7%` JSON).
  - **Root cause 2 (Generation truncation):** `max_new=192` cut off Qwen2.5-1.5B-Instruct's normal step-by-step math solutions before the final answer (explaining the artificially low `12.5%` base GSM8K accuracy).
  - **Root cause 3 (VRAM warning):** `lm_loss_with_vecs` summed micro-batch losses before `.backward()`, holding both micro-batches in one autograd graph on T4.
