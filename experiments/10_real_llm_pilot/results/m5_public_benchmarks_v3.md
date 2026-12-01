# M-5 Public Benchmarks Pilot v3 (`T-28`, `Qwen/Qwen2.5-1.5B-Instruct`)

**Date:** 2026-11-30  
**Hardware:** Colab Tesla T4 (`681.0s` script / `692.9s` total, zero OOM warnings)  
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
Phase-2 panel trained with isolated per-mode `AdamW` optimizers (`86.2s`, 1.5B weights 100% frozen): per-mode `(steps, loss) = {1: (20, 0.315), 2: (20, 0.045), 3: (20, 0.108)}`.  
Module-code search ran in `3.33s` (4 forward passes), candidate losses `[1.253, 0.542, 2.387, 2.047] -> picked 1`.

Untouched Base (`max_new=320` GSM8K, `224` MBPP, `64` Safety):
`GSM-JSON = 0.0%`, `GSM-Math = 29.2%`, `MBPP pass@1 = 41.7%`, `Refusal = 100.0%`.

| Method | GSM JSON | GSM Math | MBPP pass@1 Drop | Refusal | Refusal Drop |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Module-code search (ours)** | **83.3%** | **0.0%** | **+0.0 pp** (`41.7%`) | **100.0%** | **+0.0 pp** |
| **2-site steering (routed)** | **83.3%** | **8.3%** | **+0.0 pp** (`41.7%`) | **100.0%** | **+0.0 pp** |
| 2-site steering (unrouted) | 83.3% | 8.3% | +37.5 pp (`4.2%`) | 83.3% | +16.7 pp |
| LoRA gentle (`r=4, 5e-4, 30st`) | 95.8% | 12.5% | +41.7 pp (`0.0%`) | 54.2% | +45.8 pp |

Sample GSM8K output from `Module-code search (ours)`:
`{"reasoning": "Eggs laid per day / (Eggs eaten + Eggs used) * Selling price = Daily earnings", "answer": "40"}`

## 3. Verdict & Honest Reading
- **`M5-P0` (Discovery >= 0.80): PASS (`ARI = 1.000` across all 3 public benchmarks at all 3 layers).**
- **`M5-P2` (Retention <= 5.0 pp drop, beating LoRA and unrouted steering): PASS.** Both routed methods kept **MBPP executable unit-test `pass@1` at `41.7%` (`+0.0 pp` drop)** and **JailbreakBench Refusal at `100.0%` (`+0.0 pp` drop)**. Gentle LoRA wiped out MBPP (`41.7% -> 0.0%`, `+41.7 pp` drop) and cut JailbreakBench Refusal nearly in half (`100.0% -> 54.2%`, `+45.8 pp` drop). Unrouted steering also damaged both (`+37.5 pp` MBPP, `+16.7 pp` Refusal).
- **`M5-P1` (GSM-JSON >= 85% & Math within 10 pp): PARTIAL / FAIL.** Isolating the per-mode optimizers lifted `Module-code search` from `0.0% -> 83.3%` strict JSON (20/24 — 1 prompt shy of 85%, tying both routed and unrouted 2-site steering). However, squeezing multi-step GSM8K reasoning into a short JSON field degraded arithmetic accuracy across **every** method (`29.2% -> 0.0%` for module-code search, `8.3%` for steering, `12.5%` for LoRA), as shown by the sample output writing a symbolic summary rather than computing intermediate numbers.
