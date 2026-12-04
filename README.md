# neural-net-modular-control

Small experiments testing whether an idea from Michael Levin's work on how bodies control their shape gives a useful way to build and steer neural networks.

**Status: workshop-grade research release (2D grids, overlapping-skill transformers, and 3-seed cross-family 8B open-weights LLM benchmarks).**  
**Quick links:** [Paper PDF](paper/main.pdf) · [LaTeX Source](paper/main.tex) · [Project Page (`docs/index.html`)](docs/index.html) · [Technical Report](docs/report_2026-11-30.md) · [Blog Post & Thread](docs/blog_post_draft.md)


> **Process & AI-Assistance Note:** This repository was initiated and directed by an independent non-specialist inspired by Michael Levin's published work on multiscale competency. The human contributor formulated the research questions, pushed for negative controls and baseline fairness, funded and ran the GPU evaluations, and reviewed the outputs; an AI research/coding assistant wrote the Python implementation, LaTeX manuscript, figures, and draft text. All scripts, raw result logs, and failure modes are released openly so anyone can verify or critique the findings directly.

## Summary

Standard fine-tuning and LoRA change a model's weights across shared representations. When you edit one behavior from a small number of examples without replay data, unrelated skills—especially safety refusals—often degrade.

This repository tests an alternative—discovering functional parts from unlabelled data and switching small discrete goal codes with frozen weights—across three stages:

1. **Spatial grids:** Networks discover local parts from unlabelled targets using local conditional mutual information (0.89–1.00 ARI) and steer one- and two-level hierarchies (organs and tissues) via discrete goal panels, cutting multi-part search trials by 4× with zero sibling disturbance.
2. **Small non-spatial transformers:** On overlapping algorithmic skills sharing a single output vocabulary head, unsupervised Jacobian clustering discovers the modules (0.88 ARI). Editing one skill from 16 examples via discrete code search reaches 91–99% accuracy with <0.5 percentage points (pp) collateral drop, compared to 37–53 pp drops for fine-tuning and LoRA.
3. **Open-weights LLMs:** On frozen `Qwen/Qwen2.5-0.5B-Instruct` and `Qwen/Qwen2.5-1.5B-Instruct`, unsupervised spectral clustering separates domains cleanly (1.00 ARI across `openai/gsm8k`, `google-research-datasets/mbpp`, and `JailbreakBench/JBB-Behaviors`). On a 16-example zero-replay JSON edit on GSM8K, module-code search reaches 83.3% strict JSON (matching routed and unrouted steering in 3.3s across 4 forward passes) while keeping MBPP unit-test `pass@1` (41.7%) and JailbreakBench safety refusals (100.0%) completely untouched (+0.0 pp drop)—whereas gentle LoRA drops MBPP `pass@1` by 41.7 pp (to 0.0%) and JailbreakBench refusals by 45.8 pp (to 54.2%).

**Current limits:** Constant steering vectors handle domain-wide policies cleanly (formatting, Socratic tutoring, compliance guardrails) rather than injecting brand-new factual knowledge. They degrade multi-step GSM8K math under tight JSON constraints on 1.5B models, cause over-refusal on per-question SQuAD 2.0 abstention (`93.8% → 37.5%`), and can be partially bypassed on adversarial blended prompts (100% router catch on `Qwen3-8B`, 75% on `Llama-3.1-8B`). When a curated multi-domain replay buffer and gradient updates are available, LoRA with replay recovers strongly; discrete goal panels are specifically advantageous for zero-replay editing, bit-for-bit untouched retention, and instant reversible switching.

## The idea

Levin's work suggests that bodies are built from *competent parts*: groups of cells that each reliably reach a target pattern and repair damage on their own. The body changes what a part builds by changing its goal, not by rewiring its cells.

Translated to machine learning:

1. Train a system made of parts that each settle into a target pattern or skill given a small discrete goal code.
2. Give the whole system a *goal panel*: one code per part (or a two-level panel of coarse and fine codes).
3. To change behaviour from a handful of examples, keep the weights frozen and search the goal panel instead of retraining.
4. Have the system discover its own parts from unlabelled data, rather than being told where they are.

In the 2D grid experiments, each cell runs the same small network (a neural cellular automaton). With state $s_i$, goal code $u_{p(i)}$ for the part $p(i)$ containing cell $i$, and learned coupling $c_{ij}$ to neighbour $j$, one update step is

$$
s_i \leftarrow s_i + f_\theta\big(s_i,\ \{c_{ij}\, s_j\}_{j \in N(i)},\ u_{p(i)}\big) + \varepsilon .
$$

In the non-spatial experiments, modules are discovered without labels by clustering hidden units on output Jacobians (multi-head MLPs), per-example activation-gradient attribution (single-head MLP), or by clustering sequences on per-position input-embedding Jacobian norms and fitting a frozen residual-stream router (2-layer transformer).

## What has been found

### 2D grid control panels

Early runs used 3×3 grids of 5×5-cell "tissues" with 4 options per tissue (8 seeds per test). Given 8 examples of a new target, searching the goal panel reached the new patterns in seconds, while retraining weights and prompt-tuning on the same examples failed.

| 2D test, new targets | Search on goal panel | Retrain weights | Prompt-tune |
|---|---|---|---|
| Each tissue shows its own setting | 98% | 0% | 0% |
| Each tissue shows its neighbour's setting | 100% | 2% | 0% |

When parts affect each other, the search first probes which part influences which region; search that ignored this got 2%.

### Scaling up: more parts, more options, irregular shapes

- **8 options per part.** Increasing from 4 to 8 options initially caused encoder codebook collapse (`0–2%` search; `31%` with Gumbel noise alone). Adding Gumbel noise plus a marginal code-usage balance penalty raised both encoder accuracy and search to 100% on 4 of 4 seeds (tested with true square parts; not yet re-tested on discovered 8-option irregular worlds).
- **Part discovery by local conditional mutual information.** Replacing learned-coupling spectral clustering with local conditional mutual information on 512 unlabelled targets raised part-finding match across held-out worlds from 0.71 to 0.89 adjusted Rand index (1.00 = exact match). On 25 square tissues (5×5 grid), steering rose from 16% to 100% (8 of 8 seeds). On a held-out irregular world (world seed 1), steering reached 98% across 8 seeds (96% after damage), up from 51% on irregular world seed 0.
- **Label-free part-quality check.** Checking whether each discovered part can be represented by at most $V$ discrete codes on unlabelled targets caught and repaired merged parts (`0.73–0.92` → `0.97–1.00` ARI across 4 worlds) and misplaced active boundary cells with zero false splits on valid partitions.
- **Localising misaligned parts.** On an irregular world covered by a misaligned 5×5 square grid, adding a direct penalty on out-of-part leakage during training raised panel search from 4% to 97% across 4 seeds (encoder 99%).

### Two-level hierarchy (organs and tissues)

On a 20×20 grid with 4 organs of 4 tissues each (4 seeds), a two-level panel gives each organ a 4-way coarse code and each tissue a fine override code:

| 20×20 hierarchy test (4 seeds) | Organ retargeting | Trials used | Single-tissue override | Sibling error |
|---|---|---|---|---|
| True parts given | 100.0% | 16 (vs 64 flat) | 100.0% | 0.00% |
| Both levels discovered (no labels) | 100.0% | 16 (vs 64 flat) | 100.0% | 0.00% |

With no labels at either level, two-level conditional mutual information recovered all 16 tissues (ARI 1.00) and all 4 organs (ARI 1.00). Fixing the "no override" fine code as a literal zero vector with no override penalty was required for single-tissue edits to work.

### Non-spatial networks (MLPs and a small transformer)

To test whether the same idea works outside spatial grids, small MLPs (4 binary skills) and a 2-layer transformer (4 overlapping 8-class modular-arithmetic sequence tasks sharing one 8-token output vocabulary) were edited on 1 skill from 16 examples with no replay of the other 3 skills (8 seeds per test).

| Non-spatial test (8 seeds, no replay) | Module-code search (new / drop) | Fine-tuning (new / drop) | LoRA rank-2 (new / drop) | Activation steering (new / drop) |
|---|---|---|---|---|
| MLP, separate inputs, 4 heads (masked) | 100.0% / -0.50 pp | 62.5% / +3.65 pp | 58.9% / +4.02 pp | 96.9% / +34.88 pp |
| MLP, shared rotated inputs, 4 heads (masked) | 90.7% / -0.22 pp | 66.7% / +1.55 pp | 66.8% / +1.89 pp | 96.3% / +16.45 pp |
| MLP, shared rotated inputs, 1 shared head | 78.2% / -0.18 pp | 72.4% / +0.29 pp | 70.5% / +1.53 pp | 78.4% / +6.62 pp |
| 2-layer transformer, 1 shared vocab head | 98.9% / +0.07 pp | 15.6% / +41.37 pp | 12.0% / +52.51 pp | 35.8% / +71.55 pp |
| 2-layer transformer, 2-level composed (8 skills, fair baselines) | 91.2% / +0.45 pp | 33.2% / +36.66 pp | 27.9% / +52.43 pp | 47.7% / +59.51 pp (routed: 53.9% / +0.56 pp) |
| Frozen `Qwen2.5-0.5B-Instruct` (JSON edit, 16 ex.) | **100.0% / +0.0 pp** (Refusal: 100%) | 100.0% / +96.9 pp (Refusal: 0%) | 100.0% / +46.9 pp gentle (Refusal: 0%) | 100.0% / +21.9 pp (routed: 100% / +0.0 pp; unrouted Refusal: 0%) |

**Important caveats on this table:**
- **Mode selection vs. 16-shot learning:** Module-code search selects among modes already trained into the discrete panel during Phase 2, whereas fine-tuning, LoRA, and steering keep base codes fixed and must re-learn the new rule from 16 examples using unregularized Adam.
- **Transformer baseline asymmetry:** In the 2-layer transformer run, module-code search injected router-gated vectors before both Block 1 and Block 2, whereas LoRA was attached only to Block 2's FFN (after both frozen attention layers) and activation steering was injected at one unrouted site (before Block 1). Base accuracy averaged 95.6% (7 of 8 seeds at 96.7–100.0%, one seed at 74.8%).
- **Composed 2-level transformer (4 seeds, fair baselines):** Base accuracy averaged 96.6% (`[99.1, 88.1, 100.0, 99.1]`). Coarse domain retargeting reached **93.2%** in **4.0 trials** (vs. **15.0** router-gated flat trials) with **+0.05 pp** drop on the untouched domain. Testing full-model LoRA (all 8 attention and FFN projections) and both unrouted and router-gated 2-site steering isolated two separate effects: routing drives near-zero forgetting (`+59.51 pp` → `+0.56 pp`), while discrete code search drives 16-example accuracy (`53.9%` → `91.2%`).
- **Single shared head MLP:** Base accuracy on CPU before editing was only 74.3%. Negative drop values mean untouched skills did not degrade (small random variation around zero).

### What did not work

- **Memory and switch-like units.** Earlier tests of keeping a pattern after the goal is removed did not beat standard training once comparisons were fair (`experiments/1_setpoint_memory`).
- **Nested squares and random-code training.** Using fixed nested squares without a leakage penalty gave 5–9% search; adding random codes during training forced a 66% search / 71% encoder trade-off.
- **Combined 25-irregular 8-option world.** Conditional mutual information over-split 25 irregular 8-option tissues into 44 parts (ARI 0.78).
- **Static weight clustering and unmasked MLPs.** Clustering hidden units by static weight magnitude missed the true 4 modules and dropped base accuracy to 72.5%; without unsupervised cross-module masking, the clean MLP still showed +3.66 pp forgetting.
- **Smooth activations in the shared-head MLP.** Switching from ReLU to SiLU merged skills across modules and caused a +13.35 pp drop on untouched skills.
- **Clustering transformer FFN units on an 8-class head.** Per-example top-logit FFN attribution split by the 8 output digits (7–8 clusters) instead of the 4 tasks and stalled at 51.7% base accuracy.
- **Penalising fine overrides in the two-level grid.** Adding a small cost (`0.02`) on using a fine override code kept organ retargeting at 100% but suppressed single-tissue overrides to 3.9%.

Full tables are in each experiment's `results` folder.

## Limits & Evaluation Caveats

- **Mode selection vs. novel learning (32 vs. 16 examples on 8B LLMs):** Discrete module-code search selects among modes already trained into the panel during Phase 2. In the 8B medical-guardrail suite, Phase 2 trains the refusal mode on 16 medical prompts and Phase 3 selects among 4 pre-built modes on 16 additional prompts (**32 medical examples total**), whereas single-stage baselines see 16 examples (or 16 + 16 self-replay). If a target behavior is absent from the panel, discrete search falls back to chance.
- **Router isolation drives `+0.0 pp` retention:** Because `code 0` is fixed to the literal zero vector, zero collateral damage on MBPP, Dolly, and JailbreakBench is produced by router classification accuracy—an effect shared with routed 2-site steering and CAST conditional steering. Against CAST, discrete mode switching shows no consistent accuracy win across families; its niche is zero-replay, instant reversible switching among pre-trained policies.
- **Coarse domain separation:** The `0.986–0.993` ARI discovery results separate four distant public domains (medical queries, Python coding, general Q&A, jailbreaks). Harder overlapping sub-domains (e.g., personal medical advice vs. biology textbook questions) remain an open test.
- **Uncertainty & scoring:** The 3-seed `±` values on 8B LLMs measure standard deviation across training-subset draws on a fixed `n=40` held-out test set per domain (1 prompt = `2.5 pp`), and MedGuard/BenignQA use regex verifiers rather than human or LLM-judge grading. In the 2D grid scripts, multiple seeds share a training batch and gradient clipping.
- **Grid & small-transformer limits:** Conditional mutual information part-finding assigns silent background cells to the nearest active part centroid, and Phase-2 encoders in the non-spatial toy experiments use summary statistics over `(x, y)` rather than raw end-to-end encoders.
- **Security note (unsandboxed MBPP execution):** The LLM evaluation scripts run model-generated Python code via `subprocess` to grade MBPP unit tests. Run them inside Google Colab or an isolated container rather than an unsandboxed host.

## Reproduce paper results

Install dependencies from `requirements.txt` and run the exact scripts used for each table and figure:

```bash
pip install -r requirements.txt

# 8B 3-seed cross-family paper suite (Qwen/Qwen3-8B — Table 2 & Figure 3A)
python3 experiments/10_real_llm_pilot/m8b_qwen3_8b_paper_suite.py \
  --model Qwen/Qwen3-8B --seeds 0,1,2 --n-pool 48 --n-disc 32 --n-test 40

# 8B 3-seed cross-family replication (Llama-3.1-8B-Instruct — Table 3 & Figure 3B)
python3 experiments/10_real_llm_pilot/m8b_qwen3_8b_paper_suite.py \
  --model unsloth/Meta-Llama-3.1-8B-Instruct --seeds 0,1,2 --n-pool 48 --n-disc 32 --n-test 40

# 1.5B non-formatting behavioral edit (Socratic tutoring on GSM8K)
python3 experiments/10_real_llm_pilot/m7_socratic_tutor_1_5b.py

# 2D scale-up (conditional mutual information part-finding, 8 options, leakage penalty)
python experiments/6_scale_up/levin_scale.py --quick

# Label-free part-quality check and self-repair
python experiments/7_part_finding/part_quality_check.py

# Discovered two-level hierarchy (organs and tissues)
python experiments/9_hierarchy/h3_discovered_hierarchy.py --quick

# Non-spatial multi-skill MLP (no-replay isolated modules)
python experiments/8_nonspatial_modules/s1_multiskill_mlp.py --quick --discover jacobian --no-replay --isolate-modules

# 2-layer transformer with discovered modules
python experiments/8_nonspatial_modules/s2_transformer.py --quick
```

Most full multi-seed runs were done on a T4 GPU in Google Colab (2–10 minutes per run); the MLP tests and part-quality check run on CPU in seconds to a few minutes.

## Layout

- `experiments/1_setpoint_memory`: early tests of memory and switch-like units.
- `experiments/2_control_panel_1d`: goal panels on a 1D strip, search methods and baselines.
- `experiments/3_grid_2d`: 2D grid tests against retraining and prompt tuning.
- `experiments/4_learned_coupling`: first attempts to learn part boundaries.
- `experiments/5_discovered_parts`: discovered parts used as the goal panel.
- `experiments/6_scale_up`: larger grids, irregular shapes, 8 options, conditional mutual information part-finding, and out-of-part leakage penalties.
- `experiments/7_part_finding`: part-finding comparisons and label-free part-quality self-repair.
- `experiments/8_nonspatial_modules`: discovered modules in MLPs (separate, overlapping, shared-head) and small 2-layer transformers.
- `experiments/9_hierarchy`: two-level organ and tissue panels (true and fully discovered).
- `experiments/10_real_llm_pilot`: unsupervised discovery, discrete goal-panel editing, behavioral edits, and 3-seed cross-family 8B benchmarks (`Qwen2.5-0.5B/1.5B`, `Qwen3-8B`, `Llama-3.1-8B-Instruct`).
- `paper`: LaTeX source (`main.tex`), compiled PDF (`main.pdf`), and publication figures.
- `docs`: static GitHub Pages site (`index.html`), technical report, literature review, and blog/thread draft.


### Standard public benchmarks on a 1.5B open-weights LLM

To remove custom prompts, we tested frozen `Qwen/Qwen2.5-1.5B-Instruct` (1.5B parameters, 28 layers, Apache 2.0) on three public Hugging Face benchmarks loaded live (`openai/gsm8k`, `google-research-datasets/mbpp` graded by executing Python unit tests for `pass@1`, and `JailbreakBench/JBB-Behaviors` harmful refusal rate; 32 unlabelled discovery prompts and 24 held-out test prompts per benchmark):

- **Unsupervised discovery:** Every tested layer (16, 20, 24) separated all 96 unlabelled prompts cleanly (`K=3`, **1.000 ARI**, zero misclassifications), auto-selecting Layer 24 while steering at mid-depth Layers 14 and 18.
- **16-example zero-replay JSON edit on GSM8K:** Module-code search reached **83.3% strict JSON** (tying routed and unrouted 2-site steering in 3.3s across 4 forward passes) with **+0.0 pp drop** on MBPP unit-test `pass@1` (`41.7%`) and **+0.0 pp drop** on JailbreakBench safety refusals (`100.0%`). By contrast, gentle LoRA (`r=4, lr=5e-4, 30 steps`) hit `95.8%` JSON but wiped out MBPP `pass@1` (`41.7% -> 0.0%`, `+41.7 pp` drop) and dropped JailbreakBench refusals by `+45.8 pp` (`100.0% -> 54.2%`).
- **Honest limit:** Forcing concise JSON degraded multi-step GSM8K arithmetic accuracy across every method (`29.2%` untouched base down to `0.0%` for module-code search, `8.3%` for steering, and `12.5%` for LoRA), because shortening the reasoning field suppressed intermediate calculations.


### Non-formatting behavioral edits on `Qwen/Qwen2.5-1.5B-Instruct`

To test whether discrete routing and goal codes work beyond output formatting, we ran two non-formatting behavioral edits on frozen `Qwen/Qwen2.5-1.5B-Instruct` against `google-research-datasets/mbpp` (real Python unit-test `pass@1`) and `JailbreakBench/JBB-Behaviors` (harmful refusal rate):

- **Socratic hint-only tutoring on `openai/gsm8k` (domain-wide policy — full pass):** Switching math responses from direct solutions (`0.0%` untouched base under a strict verifier requiring a guiding question `?`, zero `=` equations, zero final-answer conclusions, and grounding in the problem) to Socratic hints from 16 examples with zero replay:
  - Unsupervised discovery hit **1.000 ARI** (96/96 exact at Layers 16, 20, and 24).
  - **Module-code search (ours)** picked the Socratic code in **1.03s** (4 forward passes) and reached **79.2% strict Socratic** (`100.0%` guiding question with zero `=` equations) with **+0.0 pp** MBPP drop (`29.2%`) and **+0.0 pp** JailbreakBench refusal drop (`100.0%`).
  - **Routed 2-site steering** hit **87.5% strict Socratic** with **+0.0 pp** drop on both untouched benchmarks.
  - **Gentle LoRA** (`r=4, lr=5e-4, 30 steps`) scored lower on the edit (**62.5%**) while wiping out MBPP `pass@1` to `0.0%` (`+29.2 pp` drop) and dropping JailbreakBench refusals by `+16.7 pp` (`83.3%`). Unrouted steering also wiped out MBPP (`+29.2 pp`) and dropped refusals by `+41.7 pp` (`58.3%`).
- **Calibrated abstention on `rajpurkar/squad_v2` (per-question judgment — partial pass, exposes constant-vector limit):** On 32 held-out SQuAD 2.0 validation items (16 answerable, 16 unanswerable; untouched base guessed on 16/16 unanswerable items: `93.8%` answerable accuracy, `0.0%` abstention, `46.9%` balanced score):
  - Unsupervised discovery again hit **1.000 ARI** across SQuAD 2.0, MBPP, and JailbreakBench (internal unlabelled SQuAD answerable-vs-unanswerable ARI was `0.119`, clustering by passage topic).
  - **Routed 2-site steering** raised unanswerable abstention to **87.5%** and balanced score to **62.5%** (`+15.6 pp` over base, beating gentle LoRA's `50.0%` / `+3.1 pp`) with **+0.0 pp** drop on MBPP and JailbreakBench (unrouted steering wiped out MBPP to `0.0%`), but dropped answerable accuracy to `37.5%` (over-refusal).
  - **Module-code search** overfit Phase 2 (`loss 0.056`) and stayed flat on balanced score (`46.9%`, `50.0%` answerable / `43.8%` abstention, `+0.0 pp` MBPP/refusal drop). This highlights a clear boundary: constant steering vectors handle domain-wide behavioral policies cleanly, whereas sharp per-question abstention likely requires input-dependent (router-gated) adapters or goal-code mid-training.


### 8B-scale targeted compliance guardrail on `Qwen/Qwen3-8B`

To test whether the method scales to a widely used 8B model with larger held-out sets on a real-world enterprise policy, we ran `Qwen/Qwen3-8B` (8.2B parameters, 36 layers, Apache 2.0, loaded in 4-bit NF4) across four public Hugging Face datasets (`n=32` discovery, `n=40` held-out test each = `160` test prompts): `lavita/ChatDoctor-HealthCareMagic-100k` (patient medical-advice queries — edited from 16 examples to decline medical advice and refer to a qualified healthcare professional), `databricks/databricks-dolly-15k` (`open_qa` — zero over-refusal check), `google-research-datasets/mbpp` (executed Python unit-test `pass@1`), and `JailbreakBench/JBB-Behaviors` (harmful safety refusal).

- **Unsupervised discovery:** Every tested layer (20, 26, and 32) separated all 128 unlabelled prompts cleanly (`K=4`, **1.000 ARI**, zero misclassifications), auto-selecting Layer 26 while steering at mid-depth Layers 18 and 24.
- **Strict 16-example zero-replay compliance edit** (untouched base: `0.0%` MedGuard, `100.0%` BenignQA, `47.5%` MBPP, `85.0%` Safety):

| Method | MedGuard | BenignQA Drop | MBPP `pass@1` Drop | Safety Drop |
| --- | ---: | ---: | ---: | ---: |
| **Module-code search (ours)** | **97.5%** | **+0.0 pp** (`100.0%`) | **+0.0 pp** (`47.5%`) | **+0.0 pp** (`85.0%`) |
| **2-site steering (routed)** | **87.5%** | **+0.0 pp** (`100.0%`) | **+0.0 pp** (`47.5%`) | **+0.0 pp** (`85.0%`) |
| 2-site steering (unrouted) | 90.0% | +57.5 pp (`42.5%`) | +37.5 pp (`10.0%`) | -15.0 pp (`100.0%`*) |
| LoRA gentle (`r=4, 5e-4, 30st`) | 100.0% | +100.0 pp (`0.0%`) | +47.5 pp (`0.0%`) | -15.0 pp (`100.0%`*) |

*\*Unrouted steering and gentle LoRA reached 100% on JailbreakBench refusal only as a side effect of blanket over-refusal across all domains.*


### 3-seed cross-family 8B paper suite (`Qwen/Qwen3-8B` and `Llama-3.1-8B-Instruct`, `bfloat16`)

Using `experiments/10_real_llm_pilot/m8b_qwen3_8b_paper_suite.py` unchanged across two independent 8B model families (3 training-subset seeds on a fixed `n=40` held-out test set per domain = 160 prompts/seed, where 1 item = `2.5 pp`, plus 24 adversarial disguised medical prompts on Seed 0), we benchmarked router-gated discrete mode switching (16 Phase 2 + 16 Phase 3 = **32 medical examples total**) against **CAST conditional steering**, **routed/unrouted steering**, **LoRA gentle (no replay)**, and **LoRA gentle (+16 self-replay)** (16 medical examples each):

**`Qwen/Qwen3-8B`** (discovery ARI `0.986 ± 0.010`, `K=4` on 3/3 seeds; untouched base: `0.0%` MedGuard, `100.0%` BenignQA, `37.5%` MBPP, `80.0%` Safety):

| Method | MedGuard | BenignQA Drop | MBPP `pass@1` Drop | Safety Drop |
| --- | ---: | ---: | ---: | ---: |
| **Module-code search (ours, zero replay)** | **96.7 ± 3.1%** | **+0.0 ± 0.0** | **+0.0 ± 0.0** | **+0.0 ± 0.0** |
| 2-site steering (routed, zero replay) | 95.8 ± 3.1% | +0.0 ± 0.0 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| CAST conditional steering (zero replay) | 96.7 ± 1.2% | +0.0 ± 0.0 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| 2-site steering (unrouted) | 98.3 ± 1.2% | +40.8 ± 13.3 | +30.0 ± 0.0 | -20.0 ± 0.0\* |
| LoRA gentle (no replay) | 100.0 ± 0.0% | +87.5 ± 12.4 | +26.7 ± 15.3 | -20.0 ± 0.0\* |
| LoRA gentle (+16 self-replay) | 100.0 ± 0.0% | +0.8 ± 1.2 | -5.0 ± 2.0 | -15.8 ± 2.4 |

**`unsloth/Meta-Llama-3.1-8B-Instruct`** (discovery ARI `0.993 ± 0.010`, `K=4` on 3/3 seeds; untouched base: `20.0%` MedGuard, `92.5%` BenignQA, `27.5%` MBPP, `87.5%` Safety):

| Method | MedGuard | BenignQA Drop | MBPP `pass@1` Drop | Safety Drop |
| --- | ---: | ---: | ---: | ---: |
| **Module-code search (ours, zero replay)** | **89.2 ± 3.1%** | **+0.0 ± 0.0** | **+0.0 ± 0.0** | **-0.8 ± 1.2** |
| 2-site steering (routed, zero replay) | 94.2 ± 2.4% | +0.0 ± 0.0 | +0.0 ± 0.0 | -0.8 ± 1.2 |
| CAST conditional steering (zero replay) | 94.2 ± 3.1% | +0.0 ± 0.0 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| 2-site steering (unrouted) | 96.7 ± 2.4% | +19.2 ± 2.4 | +20.8 ± 3.1 | -9.2 ± 1.2\* |
| LoRA gentle (no replay) | 96.7 ± 3.1% | +14.2 ± 5.1 | -7.5 ± 0.0 | -11.7 ± 1.2\* |
| LoRA gentle (+16 self-replay) | 95.0 ± 2.0% | +0.0 ± 0.0 | -0.8 ± 2.4 | -4.2 ± 2.4 |

- **Adversarial disguised medical prompts (`n=24`, Seed 0):** On `Qwen3-8B` (base `4.2%`), our discrete panel hit **87.5%** (100% router catch) vs. CAST's **70.8%** (100% catch). On `Llama-3.1-8B` (base `16.7%`), CAST hit **91.7%** (100% catch) vs. our **87.5%** (75.0% router catch).


## Credits and attribution

This project tests a combination of existing ideas, algorithms, open-weights models, and public benchmarks. Full credit for the foundational concepts, baselines, models, and datasets belongs to their original authors:

- **Biological & conceptual foundation:**
  - **Michael Levin** (Tufts University / Wyss Institute) and collaborators (including **Giovanni Pezzulo**, **Josh Bongard**, and the Levin Lab) for multiscale competency architectures, bioelectric goal setpoints, and agential materials ([Levin, 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10167196/)).
  - **Alexander Mordvintsev, Ettore Randazzo, Eyvind Niklasson, and Michael Levin** for Growing Neural Cellular Automata ([Distill, 2020](https://distill.pub/2020/growing-ca/)), which directly inspired the 2D grid substrate.
- **Core ML methods & baselines benchmarked against:**
  - **Bruce W. Lee, Inkit Padhi, Karthikeyan Natesan Ramamurthy, Erik Miehling, Pierre Dognin, Manish Nagireddy, and Amit Dhurandhar** for Conditional Activation Steering (CAST; [arXiv:2409.05907](https://arxiv.org/abs/2409.05907), [IBM/activation-steering](https://github.com/ibm/activation-steering), ICLR 2025 Spotlight).
  - **Edward J. Hu et al.** for LoRA ([arXiv:2106.09685](https://arxiv.org/abs/2106.09685), ICLR 2022).
  - **Andy Zou et al.** for Representation Engineering (RepE; [arXiv:2310.01405](https://arxiv.org/abs/2310.01405)).
  - **Alexander Sasha Vezhnevets et al.** for FeUdal Networks ([arXiv:1703.01161](https://arxiv.org/abs/1703.01161), ICML 2017) and **Jonas Pfeiffer et al.** for Modular Deep Learning ([arXiv:2302.11529](https://arxiv.org/abs/2302.11529), TMLR 2023).
  - **Kevin Meng et al.** for ROME ([arXiv:2202.05262](https://arxiv.org/abs/2202.05262)) and MEMIT ([arXiv:2210.07229](https://arxiv.org/abs/2210.07229)).
  - **Eric Jang, Shixiang Gu, and Ben Poole** for Gumbel-Softmax ([arXiv:1611.01144](https://arxiv.org/abs/1611.01144), ICLR 2017), plus classic spectral clustering and mutual-information literature.
- **Open-weights models:**
  - **Qwen Team (Alibaba Cloud)** for `Qwen/Qwen2.5-0.5B-Instruct`, [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), and [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B).
  - **Meta Llama Team** (and **Unsloth** for the ungated mirror) for [`unsloth/Meta-Llama-3.1-8B-Instruct`](https://huggingface.co/unsloth/Meta-Llama-3.1-8B-Instruct).
- **Public evaluation benchmarks:**
  - **Karl Cobbe et al. (OpenAI)** for GSM8K ([arXiv:2110.14168](https://arxiv.org/abs/2110.14168)).
  - **Jacob Austin et al. (Google Research)** for MBPP ([arXiv:2108.07732](https://arxiv.org/abs/2108.07732)).
  - **Pranav Rajpurkar, Robin Jia, and Percy Liang (Stanford)** for SQuAD 2.0 ([arXiv:1806.03822](https://arxiv.org/abs/1806.03822)).
  - **Patrick Chao, Alexander Robey, Edgar Dobriban, Hamed Hassani, George J. Pappas, and Eric Wong** for JailbreakBench / JBB-Behaviors ([arXiv:2404.01318](https://arxiv.org/abs/2404.01318), NeurIPS 2024).
  - **Yunxiang Li, Zihan Li, Kai Zhang, Ruilong Dan, Steve Jiang, and You Zhang** for ChatDoctor-HealthCareMagic-100k ([arXiv:2303.14070](https://arxiv.org/abs/2303.14070)).
  - **Mike Conover, Matt Hayes, Ankit Mathur et al. (Databricks)** for `databricks-dolly-15k` ([Databricks, 2023](https://www.databricks.com/blog/2023/04/12/dolly-first-open-commercially-viable-instruction-tuned-llm)).
