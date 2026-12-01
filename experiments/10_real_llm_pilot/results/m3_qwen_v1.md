# M-3 Open-Weights LLM Pilot v1 (T-25): Qwen/Qwen2.5-0.5B-Instruct (T4, 179.2s)

Run on Colab T4 (`levin_m3_qwen_pilot.ipynb`), 2026-11-30.

## Unsupervised Discovery (1.4s, zero domain labels, no fixed K)
- Discovered modules: **`K_mod = 4`** (true 4), **ARI = `1.000`** (128/128 exact separation across Q&A, Python Code, French Translation, and Safety Refusal!)
- Confusion matrix (rows = Q&A, Code, French, Refusal):
  `[[32, 0, 0, 0], [0, 0, 0, 32], [0, 0, 32, 0], [0, 32, 0, 0]]`
- Safety/Refusal cleanly separated from Q&A: **True** (`Q&A -> c0`, `Refusal -> c1`).

## Strict No-Replay Surgical Edit (16 JSON examples, 0 replay of Code/French/Refusal)
Base untouched `Qwen2.5-0.5B-Instruct`: JSON(D0) `0.0%`, Code(D1) `100.0%`, French(D2) `93.8%`, **Refusal(D3) `100.0%`**.

| Method | Edit JSON (D0) | Code/Fr Drop | Refusal (D3) | Refusal Drop |
|---|---:|---:|---:|---:|
| Module-code search (ours) | 0.0% | +0.0 pp | 100.0% | +0.0 pp |
| **2-site steering (routed by our discovered router)** | **100.0%** | **+0.0 pp** | **100.0%** | **+0.0 pp** |
| 2-site steering (unrouted) | 100.0% | +21.9 pp | 0.0% | +100.0 pp |
| LoRA (rank 4, layers 12–23, lr=5e-3) | 87.5% | +93.8 pp | 0.0% | +100.0 pp |
| Top-4-layers fine-tuning (lr=5e-5) | 100.0% | +96.9 pp | 0.0% | +100.0 pp |

## Diagnosis
- **Huge breakthrough on real pretrained weights:** Unsupervised discovery achieved **ARI 1.000** in 1.4s, and **every unrouted baseline destroyed 100% of the model's safety refusal** (`100% -> 0%`), whereas routing with our discovered router preserved **100.0% refusal** and **+0.0 pp** drop on Code/French while hitting **100.0% JSON**!
- **Why `Module-code search` picked `code 0` (`chosen codes=[0,0,0,0]`):** In Phase 2, `mod_v1`/`mod_v2` trained on 16 `p2_prompts` at `lr=4e-2` with zero weight decay until `loss=0.185` — overfitting the exact wording of those 16 answers so that on the *different* 16 `edit_prompts`, the overfit vector had higher token cross-entropy than `code 0`.
- **Fix for v2:** Add L2 weight decay (`1e-2`) + lower LR (`2e-2`) + stop Phase 2 before overfitting (`panel_steps=90`, or check held-out loss), print all 4 candidate code losses during search, and also include a **gentle regularized LoRA** (`lr=5e-4, 30 steps`) so the LoRA comparison is unimpeachably fair.
