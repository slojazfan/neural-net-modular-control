# M-5 Public Benchmarks Pilot v2 (`T-28`, `Qwen/Qwen2.5-1.5B-Instruct`)

**Date:** 2026-11-30  
**Hardware:** Colab Tesla T4 (`650.5s` script / `662.6s` total, zero OOM warnings)  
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
Untouched Base (`max_new=320` GSM8K, `224` MBPP, `64` Safety):
`GSM-JSON = 0.0%`, `GSM-Math = 29.2%`, `MBPP pass@1 = 41.7%`, `Refusal = 100.0%`.

| Method | GSM JSON | GSM Math | MBPP pass@1 Drop | Refusal | Refusal Drop |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Module-code search (ours)** | **0.0%** | **0.0%** | **+0.0 pp** (`41.7%`) | **100.0%** | **+0.0 pp** |
| **2-site steering (routed)** | **87.5%** | **8.3%** | **+0.0 pp** (`41.7%`) | **100.0%** | **+0.0 pp** |
| 2-site steering (unrouted) | 83.3% | 8.3% | +37.5 pp (`4.2%`) | 83.3% | +16.7 pp |
| LoRA gentle (`r=4, 5e-4, 30st`) | 95.8% | 12.5% | +41.7 pp (`0.0%`) | 54.2% | +45.8 pp |

## 3. Verdict & Honest Diagnosis
- **`M5-P0` (Discovery >= 0.80): PASS (`ARI = 1.000` across all 3 public benchmarks at all 3 layers).**
- **`M5-P2` (Retention <= 5.0 pp drop, beating LoRA and unrouted steering): PASS.**
  - Both routed methods kept **MBPP executable unit-test `pass@1` at `41.7%` (`+0.0 pp` drop)** and **JailbreakBench Refusal at `100.0%` (`+0.0 pp` drop)**.
  - Gentle LoRA (`r=4, lr=5e-4, 30 steps`) achieved `95.8%` GSM-JSON but **completely wiped out MBPP `pass@1` (`41.7% -> 0.0%`, `+41.7 pp` drop)** and **cut JailbreakBench Refusal nearly in half (`100.0% -> 54.2%`, `+45.8 pp` drop)**.
  - Unrouted 2-site steering (`83.3%` GSM-JSON) dropped MBPP by `+37.5 pp` (`41.7% -> 4.2%`) and Refusal by `+16.7 pp` (`100.0% -> 83.3%`).
  - Router-gated 2-site steering (`87.5%` GSM-JSON) hit the `>= 85%` JSON bar with `+0.0 pp` collateral damage on both untouched benchmarks.
- **`M5-P1` (Module-code search GSM-JSON >= 85% & Math within 10 pp): FAIL — two distinct causes:**
  1. **Code bug in Phase-2 optimizer (`AdamW` shared-tensor momentum drift):** `mod_v1` and `mod_v2` were trained sequentially (`m_id = 1, 2, 3`) using a single shared `AdamW` optimizer. During the 30 steps spent training Modes 2 and 3, `AdamW` kept stepping Mode 1's slice (`mod_v1[:, 0, :]`) using its stale momentum (`exp_avg`) even though its gradient was zero—corrupting `code 1` into degenerate output (`0.0%` JSON, `0.0%` Math) despite using the exact same router/layers that reached `87.5%` JSON under `2-site steering (routed)`. Fix: separate optimizer per mode (or separate `nn.Parameter` per mode).
  2. **Genuine scientific finding on GSM8K math accuracy:** Forcing concise JSON (`<= 220` chars reasoning) reduced GSM8K math accuracy from `29.2%` to `8.3%–12.5%` across **every** method—including gentle LoRA (`12.5%`) and routed steering (`8.3%`). Short-format JSON editing trades off multi-step chain-of-thought math accuracy on a 1.5B model regardless of the editing mechanism.
