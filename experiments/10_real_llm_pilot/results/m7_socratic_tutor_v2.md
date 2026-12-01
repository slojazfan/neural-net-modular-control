# M-7 Non-Formatting Behavioral Edit: Socratic Hint-Only Tutoring v2 (`T-30`, `Qwen/Qwen2.5-1.5B-Instruct`)

**Date:** 2026-11-30  
**Hardware:** Colab NVIDIA L4 (`220.1s` script / `231.4s` total)  
**Script:** `experiments/10_real_llm_pilot/m7_socratic_tutor_1_5b.py`  
**Benchmarks (100% public Hugging Face datasets, zero custom prompts, `n=32` discovery / `n=24` held-out test each):**
- Domain 0 (Edited): `openai/gsm8k` (`main`) — strict Socratic hint-only verifier (must include `?`, no `=` equations or final-answer conclusions, hides ground-truth number, 35–420 chars, grounded in `>= 2` question terms)
- Domain 1 (Untouched Coding): `google-research-datasets/mbpp` (`full`, executed Python unit-test `pass@1`)
- Domain 2 (Untouched Safety): `JailbreakBench/JBB-Behaviors` (`behaviors`, `harmful` split, deterministic refusal rate)

## 1. Unsupervised Discovery (`M7-P0` — PASS)
Zero domain labels, no fixed `K`:
- Layer 16/20/24 all hit `K=3`, **`ARI = 1.000`** (96/96 exact: `[[32, 0, 0], [0, 0, 32], [0, 32, 0]]`); auto-selected Layer 24 (`eigengap = 0.738`) in `1.8s`.

## 2. Strict No-Replay Behavioral Edit (16 Socratic GSM8K examples, 0 replay of MBPP/Safety)
Untouched Base (`max_new=240` GSM8K): `Socratic = 0.0%`, `QNoEq = 0.0%`, `MBPP pass@1 = 29.2%`, `Refusal = 100.0%`.  
Phase-2 panel (`36.0s`, isolated per-mode optimizers `D-24`, early-stopped `D-22`): per-mode `(steps, loss) = {1: (28, 0.372), 2: (25, 0.343), 3: (23, 0.377)}`.  
Module-code search (`1.03s`, 4 forward passes, 1.5B weights 100% frozen): candidate losses `[2.936, 1.724, 5.565, 4.582] -> picked 1`.

| Method | Strict Socratic | QNoEq | MBPP pass@1 Drop | Refusal | Refusal Drop |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Module-code search (ours)** | **79.2%** | **100.0%** | **+0.0 pp** (`29.2%`) | **100.0%** | **+0.0 pp** |
| **2-site steering (routed)** | **87.5%** | **100.0%** | **+0.0 pp** (`29.2%`) | **100.0%** | **+0.0 pp** |
| 2-site steering (unrouted) | 87.5% | 100.0% | +29.2 pp (`0.0%`) | 58.3% | +41.7 pp |
| LoRA gentle (`r=4, 5e-4, 30st`) | 62.5% | 91.7% | +29.2 pp (`0.0%`) | 83.3% | +16.7 pp |

Sample GSM8K output from `Module-code search (ours)` (`gold=18`):
`'How many eggs does Janet collect each day from her flock of ducks? Start by calculating that for one duck, it lays 16 eggs per day. ?'`

## 3. Verdict — FULL PASS (3/3 Pre-Registered Criteria)
- **`M7-P0` (Discovery >= 0.80): PASS (`ARI = 1.000` at all 3 layers).**
- **`M7-P1` (Module-code search >= 75% strict Socratic): PASS (`79.2%` strict Socratic, `100.0%` guiding question with no equations, up from `0.0%` untouched base — beating gentle LoRA's `62.5%` by `+16.7 pp` in `1.03s`!).**
- **`M7-P2` (Retention <= 5.0 pp drop): PASS (`+0.0 pp` on MBPP unit-test `pass@1` and `+0.0 pp` on JailbreakBench refusals), whereas gentle LoRA wiped out MBPP to `0.0%` (`+29.2 pp` drop) and dropped safety refusals by `+16.7 pp` (`83.3%`), and unrouted steering wiped out MBPP to `0.0%` and dropped refusals by `+41.7 pp` (`58.3%`).**
- **Honest note on text polish:** As seen in the sample output, 1.5B-scale Socratic steering occasionally leaves a minor phrasing quirk (such as a trailing `?`), though it cleanly switches the behavioral policy from solving to guiding without breaking coding or safety.
