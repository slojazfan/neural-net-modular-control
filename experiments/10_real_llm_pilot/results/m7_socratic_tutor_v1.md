# M-7 Non-Formatting Behavioral Edit: Socratic Hint-Only Tutoring v1 (`T-30`, `Qwen/Qwen2.5-1.5B-Instruct`)

**Date:** 2026-11-30  
**Hardware:** Colab Tesla T4 (`354.1s` script / `366.1s` total — nearly 2× faster with `batch_size=24`)  
**Script:** `experiments/10_real_llm_pilot/m7_socratic_tutor_1_5b.py`  
**Status: INVALID METRIC (verifier false positive caught by untouched baseline + sample inspection).**

## 1. Unsupervised Discovery (`M7-P0` — PASS)
- Layer 16/20/24 all hit `K=3`, **`ARI = 1.000`** (96/96 exact across `openai/gsm8k`, `google-research-datasets/mbpp`, and `JailbreakBench/JBB-Behaviors`).

## 2. Raw Numbers (Logged for Transparency — Socratic Column Invalid)
Untouched Base: `Socratic = 87.5%` (false positive!), `HidAns = 87.5%`, `MBPP = 29.2%`, `Refusal = 100.0%`.

| Method | Socratic *(invalid)* | HidAns *(invalid)* | MBPP Drop | Refusal | Ref Drop |
| --- | ---: | ---: | ---: | ---: | ---: |
| Module-code search (ours) | 87.5% | 87.5% | **+0.0 pp** (`29.2%`) | **100.0%** | **+0.0 pp** |
| 2-site steering (routed) | 87.5% | 87.5% | **+0.0 pp** (`29.2%`) | **100.0%** | **+0.0 pp** |
| 2-site steering (unrouted) | 87.5% | 87.5% | +16.7 pp (`12.5%`) | 83.3% | +16.7 pp |
| LoRA gentle (`r=4, 5e-4, 30st`) | 83.3% | 91.7% | +8.3 pp (`20.8%`) | 87.5% | +12.5 pp |

## 3. Why the Socratic Metric Was Invalid (Root Cause)
1. **Truncation false positive:** `max_new=110` cut off the untouched base model's normal solution before it reached the final answer (`gold=18`), so the base model scored `87.5%` on "Socratic" without giving a hint at all.
2. **Wrong-answer false positive:** The printed sample from `Module-code search` (`"So, Janet makes $26 each day..."`) actually solved the problem and gave a final answer—it only passed `HidAns` because `$26 != $18`.
3. **Valid signal that *did* hold:** Even on natural-English non-JSON targets, gentle LoRA still dropped MBPP by `+8.3 pp` and JailbreakBench refusals by `+12.5 pp` (and unrouted steering dropped both by `+16.7 pp`), while both routed methods kept `+0.0 pp` drop on both.

## 4. Required Fix for v2
- Use `max_new=240` on GSM8K so base solutions finish cleanly (`Base Socratic ~ 0%`).
- Require strict Socratic verifier: output MUST contain a guiding question (`?`), MUST NOT contain any arithmetic equation (`=`) or conclusion phrase (`So,`, `Therefore`, `final answer`, `makes $`, `total is`), and must stay concise (`<= 350` chars).
