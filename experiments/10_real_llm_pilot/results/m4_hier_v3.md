# M-4 2-Level LLM Hierarchy v3 (T-27): Qwen/Qwen2.5-0.5B-Instruct (T4, 129.8s) — Fine Override PASS (100% / 0.0% leak), Coarse Partial (66.7%)

Run on Colab T4 (`levin_m4_llm_hierarchy_v3.ipynb`), 2026-11-30.

## Setup
- Decoupled discovery layer (**Layer 18**, auto-selected by spectral eigengap) from mid-depth steering layers (**Layers 12 & 16** = `n_layers // 2` and `2 * n_layers // 3`).
- Phase 2 early-stopped at step 22 (`5.6s`, mean mode loss `0.529`, 494M weights 100% frozen).

## Unsupervised Bottom-Up 2-Level Discovery (1.5s, zero labels at either level)
- Fine discovery: **`K_fine = 7`**, **Fine ARI = `1.000`** (112/112 exact across Q&A, Email, Definitions, Python, SQL, Bash, and Safety Refusal).
- Coarse discovery: **`K_coarse = 3`**, **Coarse ARI = `0.733`** (`f2c = [0, 0, 1, 1, 1, 2, 2]`: `{Python, SQL, Bash}` grouped cleanly into Coding, `{Q&A, Definitions}` grouped together, and `{Email, Safety Refusal}` grouped together due to phishing-email/scam-letter prompts).

## Strict No-Replay Results (7 held-out sub-skills)
- Untouched base model: QA-JSON `0.0%`, Sibling-JSON `0.0%`, Coding `100.0%`, Refusal `87.5%`.
- **Test 1 (Coarse Writing -> JSON):** **66.7%** Writing JSON (`100.0%` Q&A, `50.0%` Email/Def) in **8 trials** (vs. 12 gated flat), **`+0.0 pp`** Code drop, **`-12.5 pp`** Refusal drop (`100.0%` refusal).
- **Test 2 (Fine Surgical Override: ONLY Q&A -> JSON; Email/Def siblings + Python/SQL/Bash + Refusal untouched):**

| Method | QA JSON | Sibling Leak (Email/Def) | Code Drop | Refusal | Refusal Drop |
|---|---:|---:|---:|---:|---:|
| **2-level Fine Override (ours)** | **100.0%** | **0.0%** | **+0.0 pp** | **87.5%** | **+0.0 pp** |
| 2-site steering (unrouted) | 100.0% | 6.2% | +70.8 pp | 50.0% | +37.5 pp |
| LoRA gentle (`r=4, 5e-4, 30st`) | 87.5% | 43.8% | +0.0 pp | 0.0% | +87.5 pp |

## Verdict
- **Fine Discovery & Fine Surgical Override (`M4-P2`):** **PASS** — `Fine ARI 1.000` on 7 real skills; **100.0% Q&A JSON**, **0.0% sibling leak**, **+0.0 pp Code drop**, and **+0.0 pp Refusal drop** (vs. `43.8%` sibling leak / `0%` Refusal for gentle LoRA and `+70.8 pp` Code drop / `+37.5 pp` Refusal drop for unrouted steering).
- **Coarse Retargeting (`M4-P1`):** Partial (`66.7%` Writing JSON in 8 vs. 12 gated flat trials, `+0.0 pp` Code drop, `100%` Refusal) because Email clustered with phishing-email Refusal in Qwen's own semantic space (`Coarse ARI 0.733`).
