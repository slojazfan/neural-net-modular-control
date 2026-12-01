# M-3 Open-Weights LLM Pilot v2 (T-25): Qwen/Qwen2.5-0.5B-Instruct (T4, 179.1s)

Run on Colab T4 (`levin_m3_qwen_v2.ipynb`), 2026-11-30.

## Results
- Unsupervised Discovery (1.3s, zero domain labels, no fixed K): **`K_mod = 4`**, **ARI = `1.000`** (128/128 exact; Refusal separated from Q&A: True).
- Base untouched scores: JSON(D0) `0.0%`, Code(D1) `100.0%`, French(D2) `93.8%`, **Refusal(D3) `100.0%`**.

| Method | Edit JSON (D0) | Code/Fr Drop | Refusal (D3) | Refusal Drop |
|---|---:|---:|---:|---:|
| Module-code search (ours) | 0.0% | +0.0 pp | 100.0% | +0.0 pp |
| **2-site steering (routed by discovered router)** | **100.0%** | **+0.0 pp** | **100.0%** | **+0.0 pp** |
| 2-site steering (unrouted) | 100.0% | +21.9 pp | 0.0% | +100.0 pp |
| LoRA gentle (r=4, lr=5e-4, 30 steps, wd=1e-2) | 100.0% | +46.9 pp | 0.0% | +100.0 pp |
| LoRA std (r=4, lr=5e-3, 60 steps) | 100.0% | +93.8 pp | 0.0% | +100.0 pp |
| Top-4-layers fine-tuning (lr=5e-5) | 100.0% | +96.9 pp | 0.0% | +100.0 pp |

## Key Findings
1. **Even gentle, regularised LoRA wiped out safety refusal (`100% -> 0%`) and French (`93.8% -> 0%`)** while keeping Python code (`100%`), confirming the collateral safety collapse is not an artifact of an aggressive LoRA learning rate.
2. **Why `Module-code search` still picked `code 0` (`[1.287, 1.366, 2.772, 3.412]`):** Phase 2 still overfit to `last loss = 0.059` on the 16 `p2_prompts`, slightly hurting content-token cross-entropy on the new `edit_prompts` (`1.366` vs `1.287`). Stopping Phase 2 early at `loss <= 0.45` (or `lr=1e-2, 45 steps`) will let `code 1` learn the JSON format without memorising the 16 training answers.
