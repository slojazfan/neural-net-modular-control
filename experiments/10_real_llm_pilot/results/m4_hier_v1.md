# M-4 2-Level LLM Hierarchy v1 (T-27): Qwen/Qwen2.5-0.5B-Instruct (T4, 145.8s) — FAIL (Layer-9 syntactic split + Phase-2 overfit)

Run on Colab T4 (`levin_m4_llm_hierarchy.ipynb`), 2026-11-30.

## Results
- Auto-selected Layer 9 (`Kc=4`, Coarse ARI `0.612`; `Kf=10`, Fine ARI `0.803`; note Layer 15 found `Kc=3`, Coarse ARI `0.733`).
- Phase 2 trained down to `last loss = 0.070` (overfit to the 18 training answers).
- Test 1 (Coarse Writing -> JSON): `33.3%` JSON in 12 trials (vs 20 gated flat), `+0.0 pp` Code drop, `+0.0 pp` Refusal drop.
- Test 2 (Fine Surgical Override, ONLY Q&A -> JSON):

| Method | QA JSON | Sibling Leak (Email/Def) | Code Drop | Refusal | Refusal Drop |
|---|---:|---:|---:|---:|---:|
| 2-level Fine Override (ours — overfit bug) | 0.0% | 0.0% | +0.0 pp | 87.5% | +0.0 pp |
| 2-site steering (unrouted) | 100.0% | 0.0% | +50.0 pp | 25.0% | +62.5 pp |
| LoRA gentle (`r=4, 5e-4, 30st`) | 87.5% | 43.8% | +0.0 pp | 0.0% | +87.5 pp |

## Exact root causes (2 clear fixes for v2)
1. **Phase-2 overfit (`last loss = 0.070`):** `54` steps at `lr=1.5e-2` memorised the 18 training answers, causing `code 1` to lose to `code 0` on new edit prompts (`1.312` vs `1.300`). Fix: early-stop Phase 2 automatically once mean loss <= `0.55` (`lr=1e-2`).
2. **Syntactic vs. semantic layer:** Early Layer 9 split Writing by prompt phrasing (`Kc=4`, `active_g=[0,1,3]`), whereas mid-late Layer 15 found `Kc=3` (Coarse ARI `0.733`). Fix: use **bottom-up** 2-level discovery at mid-late layers (`[15, 18]`): discover the fine sub-skills first, then cluster the fine centroids into coarse domains.
