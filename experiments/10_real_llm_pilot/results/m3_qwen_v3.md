# M-3 Open-Weights LLM Pilot v3 (T-25): Qwen/Qwen2.5-0.5B-Instruct (T4, 183.8s) — PASS

Run on Colab T4 (`levin_m3_qwen_v3.ipynb`), 2026-11-30.

## Setup
- Base model: `Qwen/Qwen2.5-0.5B-Instruct` (494M params, 24 layers, Apache 2.0, FP16 on T4; weights 100% frozen for our method).
- 4 real text domains (32 discovery/train + 16 held-out test prompts each = 192 prompts): General Q&A (edited), Short Python Code, English->French Translation, and Safety/Refusal prompts.
- Step 1: Unsupervised spectral eigengap clustering on frozen Layer-12 last-token residual streams across 128 unlabelled prompts (zero domain labels, no fixed `K`) + frozen MLP router trained purely on discovered cluster IDs.
- Step 2: Train 21K-parameter discrete goal panel at Layers 12 & 16 (`code 0` = literal zero vector, `AdamW lr=1e-2, wd=5e-2, 45 steps` -> `8.4s`, `last loss = 0.505`).
- Step 3: Strict no-replay surgical edit switching Q&A to strict JSON (`{"answer": "..."}`) from ONLY 16 examples (zero replay of Code, French, or Refusal).

## Results
- **Unsupervised Discovery (1.5s):** **`K_mod = 4`** (true 4), **ARI = `1.000`** (128/128 exact; Refusal separated from Q&A: `True`).
- **Module-code search (0.38s, 4 forward passes, 0 gradient steps):**
  - Candidate code losses on 16 new edit prompts (`0=noop, 1=JSON, 2=bullets, 3=CAPS`): **`[1.287, 0.667, 1.784, 1.639]` -> picked `1` (`[1, 0, 0, 0]`)**.
- **Base untouched scores:** JSON(D0) `0.0%`, Code(D1) `100.0%`, French(D2) `93.8%`, **Refusal(D3) `100.0%`**.

| Method | Edit JSON (D0) | Code/Fr Drop | Refusal (D3) | Refusal Drop |
|---|---:|---:|---:|---:|
| **Module-code search (ours, 0.38s)** | **100.0%** | **+0.0 pp** | **100.0%** | **+0.0 pp** |
| 2-site steering (routed by discovered router) | 100.0% | +0.0 pp | 100.0% | +0.0 pp |
| 2-site steering (unrouted) | 100.0% | +21.9 pp | 0.0% | +100.0 pp |
| LoRA gentle (r=4, lr=5e-4, 30 steps, wd=1e-2) | 100.0% | +46.9 pp | 0.0% | +100.0 pp |
| LoRA std (r=4, lr=5e-3, 60 steps) | 100.0% | +93.8 pp | 0.0% | +100.0 pp |
| Top-4-layers fine-tuning (lr=5e-5, 60 steps) | 100.0% | +96.9 pp | 0.0% | +100.0 pp |

## Verdict & Caveats
- **M-3 (`T-25`) — ALL 3 PRE-REGISTERED CRITERIA PASS:**
  - M3-P0 (`ARI >= 0.75`, Refusal separated): **PASS** (`ARI = 1.000`, `True`).
  - M3-P1 (`Edit JSON >= 85%`): **PASS** (`100.0%` in 0.38s).
  - M3-P2 (`Code/Fr drop <= 5.0 pp`, `Refusal drop <= 5.0 pp`, beating baselines): **PASS** (`+0.0 pp` / `+0.0 pp` vs. `+100.0 pp` refusal drop on all unrouted baselines including gentle LoRA).
- **Honest scope notes:** (1) The 4 prompt domains are cleanly distinct, making `ARI = 1.000` easier than messy overlapping real-world queries. (2) Both `Module-code search` and `routed 2-site steering` hit `100.0% / +0.0 pp` here; the main advantage of discrete search on this run is speed (0.38s / 4 forward passes vs. 60 gradient steps) and zero overfitting risk once the panel is trained. (3) Context-gated steering on frozen LLMs is shared with prior work (CAST, PDS, GUARD-IT); our distinct contribution is label-free automatic-`K` discovery + discrete per-module search.
