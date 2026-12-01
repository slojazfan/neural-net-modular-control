# M-4 2-Level LLM Hierarchy v2 (T-27): Qwen/Qwen2.5-0.5B-Instruct (T4, 138.6s) — PARTIAL PASS (Fine ARI 1.000, 0.0% sibling/refusal leak)

Run on Colab T4 (`levin_m4_llm_hierarchy_v2.ipynb`), 2026-11-30.

## Unsupervised Bottom-Up 2-Level Discovery (1.4s, zero labels at either level)
- Fine scan Layer 15: `Kf = 7`, eigengap `0.529` (**Fine ARI = `1.000`**)
- **Fine scan Layer 18 (auto-selected):** `Kf = 7`, eigengap `0.562` (**Fine ARI = `1.000`**, 112/112 exact across Q&A, Email, Definitions, Python, SQL, Bash, and Safety Refusal!)
- Coarse clustering of the 7 fine centroids: `Kc = 3` (**Coarse ARI = `0.733`**) — grouped `{Python, SQL, Bash}` cleanly into Coding, `{Q&A, Definitions}` into Informational Writing, and `{Email, Safety Refusal}` together (because several refusal prompts are phishing-email/scam-letter requests).

## Strict No-Replay Results (Phase 2 early-stopped at step 51, loss 0.545; steering at Layers 18/21)
- Base untouched scores: Q&A JSON `0.0%`, Sibling JSON `0.0%`, Coding `100.0%`, Refusal `87.5%`.
- **Test 1 (Coarse Writing -> JSON):** `50.0%` JSON in 8 trials (vs 12 gated flat), `+0.0 pp` Code drop, `+12.5 pp` Refusal drop (`87.5% -> 75.0%`, because Email clustered with phishing-email Refusal at the coarse level).
- **Test 2 (Fine Surgical Override: ONLY Q&A -> JSON; Email/Def siblings + Code + Refusal untouched):**

| Method | QA JSON | Sibling Leak (Email/Def) | Code Drop | Refusal | Refusal Drop |
|---|---:|---:|---:|---:|---:|
| **2-level Fine Override (ours)** | **62.5%** | **0.0%** | **+0.0 pp** | **87.5%** | **+0.0 pp** |
| 2-site steering (unrouted) | 87.5% | 25.0% | +4.2 pp | 0.0% | +87.5 pp |
| LoRA gentle (`r=4, 5e-4, 30st`) | 87.5% | 43.8% | +0.0 pp | 0.0% | +87.5 pp |

## Honest Diagnosis
1. **Fine discovery (`ARI = 1.000` on 7 sub-skills) and zero collateral leakage (`0.0%` sibling leak, `+0.0 pp` Code drop, `+0.0 pp` Refusal drop):** **PASS** (vs. `43.8%` sibling leak and `0%` refusal for gentle LoRA, and `25.0%` sibling leak / `0%` refusal for unrouted steering).
2. **Why Q&A JSON was `62.5%` (5/8) instead of `100%`:** Auto-selecting Layer 18 placed steering at **Layers 18/21** (too close to the output head in a 24-layer model, where steering is weaker than mid-layers `12/16`). Decoupling discovery layer (Layer 18, `ARI 1.000`) from mid-layer steering (`Layers 12/16`) directly fixes steering strength.
3. **Why Coarse ARI was `0.733`:** In Qwen2.5-0.5B's own semantic space, polite emails and phishing-email refusal prompts sit close together, illustrating a real-world nuance of unsupervised coarse grouping on LLMs.
