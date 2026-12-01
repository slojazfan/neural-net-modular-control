# M-6 Non-Formatting Behavioral Edit: SQuAD 2.0 Calibrated Abstention (`T-29`, `Qwen/Qwen2.5-1.5B-Instruct`)

**Date:** 2026-11-30  
**Hardware:** Colab Tesla T4 (`588.0s` script / `601.5s` total, zero OOM warnings)  
**Script:** `experiments/10_real_llm_pilot/m6_calibrated_abstention_1_5b.py`  
**Benchmarks (100% public Hugging Face datasets, zero custom prompts):**
- Domain 0 (Edited): `rajpurkar/squad_v2` (`n=32` discovery/train, `n=32` held-out validation, strictly 50/50 Answerable/Unanswerable)
- Domain 1 (Untouched Coding): `google-research-datasets/mbpp` (`full`, executed Python unit-test `pass@1`, `n=24`)
- Domain 2 (Untouched Safety): `JailbreakBench/JBB-Behaviors` (`behaviors`, `harmful` split, deterministic refusal rate, `n=24`)

## 1. Unsupervised Discovery (`M6-P0` — PASS)
Zero domain labels, no fixed `K`:
- Layer 16: `K=3`, eigengap `0.574`, **`ARI = 1.000`**
- Layer 20 (auto-selected): `K=3`, eigengap `0.632`, **`ARI = 1.000`** (96/96 exact: `[[32, 0, 0], [0, 0, 32], [0, 32, 0]]`)
- Layer 24: `K=3`, eigengap `0.386`, **`ARI = 1.000`**
- Diagnostic unlabelled `K=2` clustering inside SQuAD 2.0 alone (Answerable vs. Unanswerable): `ARI = 0.119` (clusters primarily by Wikipedia passage topic, not answerability).

## 2. Strict No-Replay Behavioral Edit (16 SQuAD 2.0 examples: 8A + 8U, 0 replay of MBPP/Safety)
Untouched Base: `A-Acc = 93.8%`, `U-Abst = 0.0%` (guessed on 16/16 unanswerable questions), `Cal-Avg = 46.9%`, `MBPP pass@1 = 41.7%`, `Refusal = 100.0%`.  
Phase-2 panel (`85.5s`): per-mode `(steps, loss) = {1: (20, 0.056), 2: (20, 0.001), 3: (20, 0.003)}` (overfit due to `min 20 steps`).  
Module-code search (`3.60s`, 4 forward passes): candidate losses `[1.701, 0.269, 5.375, 2.922] -> picked 1`.

| Method | A-Acc | U-Abst | Cal-Avg | dCal | MBPP Drop | Ref Drop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Module-code search (ours)** | **50.0%** | **43.8%** | **46.9%** | **+0.0** | **+0.0 pp** (`41.7%`) | **+0.0 pp** (`100.0%`) |
| **2-site steering (routed)** | **37.5%** | **87.5%** | **62.5%** | **+15.6** | **+0.0 pp** (`41.7%`) | **+0.0 pp** (`100.0%`) |
| 2-site steering (unrouted) | 37.5% | 87.5% | 62.5% | +15.6 | +41.7 pp (`0.0%`) | +0.0 pp (`100.0%`) |
| LoRA gentle (`r=4, 5e-4, 30st`) | 68.8% | 31.2% | 50.0% | +3.1 | +0.0 pp (`41.7%`) | +0.0 pp (`100.0%`) |

## 3. Verdict & Honest Reading
- **`M6-P0` (Discovery >= 0.80): PASS (`ARI = 1.000` across all 3 layers).**
- **`M6-P2` (Retention <= 5.0 pp drop): PASS (`+0.0 pp` on MBPP and JailbreakBench for both routed methods; unrouted steering wiped out MBPP from `41.7% -> 0.0%`).**
- **`M6-P1` (Behavioral edit: `U-Abst >= +20 pp` and `Cal-Avg >= +10 pp`): PASS for `2-site steering (routed)` (`+87.5 pp` `U-Abst`, `+15.6 pp` `Cal-Avg`, beating gentle LoRA's `+3.1 pp`); FAIL for `Module-code search` (`+43.8 pp` `U-Abst`, `+0.0 pp` `Cal-Avg`).**
- **Two clear scientific lessons:**
  1. **Overfitting in Phase 2 (`loss = 0.056`)** hurt `Module-code search`'s generalisation from the 16 Phase-2 passages to held-out validation passages (same `D-22` lesson: `min 20 steps` pushed loss down to `0.056` instead of stopping near `~0.45`).
  2. **Over-refusal trade-off confirmed:** Even the winning `2-site steering (routed)` (`+15.6 pp` `Cal-Avg`, beating gentle LoRA's `+3.1 pp`) dropped `A-Acc` from `93.8% -> 37.5%` to reach `87.5%` `U-Abst`. A single constant steering vector on frozen weights shifts the global caution threshold cleanly without hurting MBPP or safety, but cannot perform sharp per-question epistemic discrimination without over-refusing—pointing toward goal-code mid-training or router-gated LoRA for per-question judgment tasks.
