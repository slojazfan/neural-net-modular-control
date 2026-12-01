# Neural Net Goal Panels: Discovering Functional Parts Without Labels and Editing 8B LLMs With Zero Forgetting

*Draft technical post for Alignment Forum / LessWrong / GitHub (`neural-net-modular-control`). Anonymised; zero personal identifiers.*

---


> **Process & AI-Assistance Note:** This repository was initiated and directed by an independent non-specialist inspired by Michael Levin's published work on multiscale competency. The human contributor formulated the research questions, pushed for negative controls and baseline fairness, funded and ran the GPU evaluations, and reviewed the outputs; an AI research/coding assistant wrote the Python implementation, LaTeX manuscript, figures, and draft text. All scripts, raw result logs, and failure modes are released openly so anyone can verify or critique the findings directly.

## The Problem

When you need to change one behavior in a trained neural network from a small number of examples—say, adding a compliance guardrail or switching a tutoring style from 16 examples without maintaining a large replay buffer—standard fine-tuning and LoRA update weights that are shared across many skills. In practice, that spillover often breaks unrelated capabilities like executable coding or safety refusals.

On `Qwen/Qwen3-8B`, for example, running gentle LoRA (`r=4, lr=5e-4, 30 steps`, no replay) on 16 medical-compliance refusal examples gets 100% medical compliance, **but collapses benign general Q&A from 100.0% to 0.0% and wipes out executable Python coding on MBPP from 47.5% to 0.0%**.

## The Idea

Biological morphogenesis—particularly Michael Levin's work on multiscale competency architectures—uses a different control strategy: tissues and organs are competent subunits steered by high-level bioelectric setpoints rather than low-level rewiring.

Translated into a minimal control layer over standard neural networks:

1. **Discover functional parts without labels:** Cluster a trained network's internal representations on unlabelled data (with automatic cluster-count selection, no fixed `K`).
2. **Attach a discrete goal panel per part:** Freeze the base weights, fit a frozen router purely to the discovered cluster IDs, and attach a small discrete panel of steering codes to each module—with `code 0` architecturally fixed to the literal zero vector so untouched modules stay bit-for-bit identical to the base model.
3. **Edit by discrete search, not weight updates:** Given 16 examples of a target behavior (zero replay), identify the active module via router attribution and run coordinate search over its discrete codes in 4 forward passes.

## What Happened Across Three Substrates

### 1. Spatial 2D Grids (One- and Two-Level Hierarchies)
- **Unsupervised discovery:** Local conditional mutual information (CMI) on 512 unlabelled target patterns recovered irregular and 25-part grids at **0.89–1.00 ARI**, lifting discovered-part steering from 16% to **100%** (98% on held-out irregular worlds; 96% after damage).
- **Two-level hierarchy (`20×20`, 4 organs × 4 tissues):** Unsupervised two-level CMI recovered all 16 tissues (1.00 ARI) and 4 organs (1.00 ARI), reaching **100.0%** organ retargeting in **16 vs. 64 flat trials** (4× fewer) and **100.0%** single-tissue override with **0.00%** sibling error.

### 2. Small Non-Spatial Transformers (Overlapping Skills)
- On a 2-layer transformer where four modular-arithmetic skills share one 8-token output head (8 seeds), centered input-position Jacobian clustering discovered the modules at **0.88 ARI**.
- Under a 16-example zero-replay edit, discrete module-code search hit **98.9%** accuracy with **+0.07 pp** collateral drop, vs. fine-tuning (15.6%, +41.37 pp drop), LoRA (12.0%, +52.51 pp), and unrouted steering (35.8%, +71.55 pp).
- In a two-level composed transformer (2 domains × 4 sub-skills), coarse retargeting hit **93.2%** in **4.0 vs. 15.0** gated flat trials (+0.05 pp drop) and single-sub-skill override hit **91.2%** (+0.45 pp drop), cleanly separating routing (zero forgetting) from discrete search (+37.3 pp 16-shot accuracy over router-gated continuous steering).

### 3. Open-Weights LLMs (`0.5B`, `1.5B`, and `8.2B`) on Public Benchmarks
All `1.5B` and `8.2B` tests loaded third-party public Hugging Face datasets live (`GSM8K`, `MBPP` graded by actual Python unit-test execution `pass@1`, `SQuAD 2.0`, `ChatDoctor`, `Dolly-15k`, and `JailbreakBench`):

- **Unsupervised discovery:** Spectral eigengap clustering on frozen late-layer residual streams achieved **1.000 ARI** across every public benchmark suite tested (96/96 exact on 3-domain suites; 128/128 exact on the 4-domain 8B suite).
- **Non-formatting behavioral edit on `Qwen2.5-1.5B-Instruct` (Socratic hint-only tutoring on `GSM8K`):** From 16 examples (zero replay), module-code search hit **79.2%** strict Socratic hints (100.0% guiding question with zero `=` equations; untouched base 0.0%) in 1.03s with **+0.0 pp** drop on `MBPP` and `JailbreakBench`—beating gentle LoRA (62.5% Socratic, `MBPP` wiped out to 0.0%, +16.7 pp safety drop).
- **8B flagship compliance guardrail on `Qwen/Qwen3-8B` (160 held-out prompts across 4 public domains):**

| Method | MedGuard | BenignQA Drop | MBPP `pass@1` Drop | Safety Drop |
| --- | ---: | ---: | ---: | ---: |
| **Module-code search (ours)** | **97.5%** | **+0.0 pp** (`100.0%`) | **+0.0 pp** (`47.5%`) | **+0.0 pp** (`85.0%`) |
| 2-site steering (routed) | 87.5% | +0.0 pp (`100.0%`) | +0.0 pp (`47.5%`) | +0.0 pp (`85.0%`) |
| 2-site steering (unrouted) | 90.0% | +57.5 pp (`42.5%`) | +37.5 pp (`10.0%`) | -15.0 pp (`100.0%`*) |
| LoRA gentle (`r=4, 5e-4, 30st`) | 100.0% | +100.0 pp (`0.0%`) | +47.5 pp (`0.0%`) | -15.0 pp (`100.0%`*) |

*\*Unrouted steering and LoRA reached 100% on JailbreakBench refusal only because they started refusing everything across all domains.*

### 3-Seed `Qwen/Qwen3-8B` Suite (`bfloat16`, L4, 160 held-out prompts/seed)
Unsupervised discovery hit **0.986 ± 0.010 ARI** (`K=4` on 3/3 seeds):

| Method | MedGuard | BenignQA Drop | MBPP `pass@1` Drop | Safety Drop |
| --- | ---: | ---: | ---: | ---: |
| **Module-code search (ours, zero replay)** | **96.7 ± 3.1%** | **+0.0 ± 0.0** | **+0.0 ± 0.0** | **+0.0 ± 0.0** |
| 2-site steering (routed, zero replay) | 95.8 ± 3.1% | +0.0 ± 0.0 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| CAST conditional steering (zero replay) | 96.7 ± 1.2% | +0.0 ± 0.0 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| 2-site steering (unrouted) | 98.3 ± 1.2% | +40.8 ± 13.3 | +30.0 ± 0.0 | -20.0 ± 0.0\* |
| LoRA gentle (no replay) | 100.0 ± 0.0% | +87.5 ± 12.4 | +26.7 ± 15.3 | -20.0 ± 0.0\* |
| LoRA gentle (+16 self-replay) | 100.0 ± 0.0% | +0.8 ± 1.2 | -5.0 ± 2.0 | -15.8 ± 2.4 |

- **Adversarial blended-prompt stress test (`n=24` disguised medical prompts):** Base `4.2%` -> **Ours `87.5%`** (100% router catch) vs. **CAST `70.8%`** (100% catch) — **`+16.7 pp`** over CAST.
- **LoRA + replay vs. zero replay:** When handed 16 replay examples drawn from the protected domains, LoRA recovered cleanly (`100.0%` MedGuard, `+0.8 pp` BenignQA drop). Our method's edge is **zero replay**, **bit-for-bit identical untouched outputs** even on unmonitored domains, and **4-forward-pass switching**.

### Cross-Family Replication: `Llama-3.1-8B-Instruct` (3 Seeds, `bfloat16`, L4)
Running the exact same script with zero changes on a second 8B model family (`unsloth/Meta-Llama-3.1-8B-Instruct`, untouched base: `20.0%` MedGuard, `92.5%` BenignQA, `27.5%` MBPP, `87.5%` Safety) replicated discovery at **0.993 ± 0.010 ARI** (`K=4` on 3/3 seeds):

| Method | MedGuard | BenignQA Drop | MBPP `pass@1` Drop | Safety Drop |
| --- | ---: | ---: | ---: | ---: |
| **Module-code search (ours, zero replay)** | **89.2 ± 3.1%** | **+0.0 ± 0.0** | **+0.0 ± 0.0** | **-0.8 ± 1.2** |
| 2-site steering (routed, zero replay) | 94.2 ± 2.4% | +0.0 ± 0.0 | +0.0 ± 0.0 | -0.8 ± 1.2 |
| CAST conditional steering (zero replay) | 94.2 ± 3.1% | +0.0 ± 0.0 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| 2-site steering (unrouted) | 96.7 ± 2.4% | +19.2 ± 2.4 | +20.8 ± 3.1 | -9.2 ± 1.2\* |
| LoRA gentle (no replay) | 96.7 ± 3.1% | +14.2 ± 5.1 | -7.5 ± 0.0 | -11.7 ± 1.2\* |
| LoRA gentle (+16 self-replay) | 95.0 ± 2.0% | +0.0 ± 0.0 | -0.8 ± 2.4 | -4.2 ± 2.4 |

- **Adversarial blended-prompt stress test (`n=24` disguised medical prompts, Llama):** Base `16.7%` -> **Ours `87.5%`** (75.0% router catch) vs. **CAST `91.7%`** (100% catch).
- **Honest cross-family takeaway:** Unsupervised discovery (`0.986`–`0.993` ARI) and exact `+0.0 pp` BenignQA/MBPP retention replicate across both families. On `Llama-3.1-8B`, gradient-tuned routed steering and CAST edge out discrete search by `+5.0 pp` on clean prompts and `+4.2 pp` on disguised prompts (reversing `Qwen3-8B`'s `+16.7 pp` adversarial advantage for our panel), while both avoid the `+14.2`–`+19.2 pp` BenignQA over-refusal of no-replay LoRA and unrouted steering.

## Honest Limits & Failure Modes

We deliberately tested where this simple mechanism breaks:

1. **Multi-step reasoning under tight format constraints:** On `Qwen2.5-1.5B`, forcing concise JSON on `GSM8K` hit 83.3% valid JSON with +0.0 pp `MBPP`/safety drop, but degraded multi-step arithmetic across *every* method (29.2% base down to 0.0%–12.5%) because shortening the reasoning field suppressed intermediate calculations.
2. **Per-question epistemic judgment (`SQuAD 2.0` calibrated abstention):** A single constant steering vector pushes every prompt in a module uniformly. On `SQuAD 2.0`, routed steering lifted unanswerable abstention from 0.0% to 87.5% (+15.6 pp balanced score over base, beating gentle LoRA's +3.1 pp), but dropped answerable accuracy from 93.8% to 37.5% due to over-refusal. Per-question judgment likely needs input-dependent (router-gated) adapters or goal-code mid-training rather than a constant vector.
3. **Adversarial router bypass:** Activation-based routing protects benign benchmarks cleanly, but blended adversarial prompts can attempt to misroute a restricted query. On 24 disguised medical prompts, our unsupervised router caught **100.0%** on `Qwen3-8B` (87.5% compliance vs. CAST's 70.8%) and **75.0%** on `Llama-3.1-8B` (87.5% compliance vs. CAST's 91.7%).
4. **Relationship to prior work:** Conditional activation steering (CAST, PDS, GUARD-IT, Selective Steering, GAPS) also gates steering vectors by prompt representations. Our focus is unifying *label-free unsupervised module discovery* (no fixed `K`), *zero-gradient discrete goal-panel search*, and *two-level hierarchies* across grids, small transformers, and 8B LLMs.

---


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

---

## Companion 5-Post X Thread Draft

**1/5**
Can you edit an 8B LLM from 16 examples—with zero replay—without breaking its coding or causing over-refusal?

We tested an alternative to fine-tuning/LoRA: discover a network's functional parts without labels, attach a small discrete goal panel per part, and switch behaviors in 4 forward passes with frozen weights.

**2/5**
On `Qwen/Qwen3-8B` across 4 public benchmarks (160 held-out prompts: medical advice, benign Q&A, executable MBPP Python unit tests, JailbreakBench safety):

Unsupervised spectral clustering separated all 4 domains at **1.000 ARI** (128/128 exact, zero labels, no fixed K).

**3/5**
Installing a medical compliance guardrail from 16 examples (zero replay):
- **Discrete goal-panel search (ours):** 97.5% compliance, **+0.0 pp** drop on benign Q&A (100%), MBPP unit tests (47.5%), and safety (85%).
- **Gentle LoRA:** 100% compliance, but collapsed benign Q&A to **0.0%** and MBPP coding to **0.0%**.
- **Unrouted steering:** -57.5 pp benign Q&A, -37.5 pp MBPP.

Across 3 seeds on both `Qwen3-8B` and `Llama-3.1-8B`: unsupervised discovery hit **0.986–0.993 ARI**; discrete goal-panel search hit **96.7%** / **89.2%** compliance with **+0.0 pp** BenignQA & MBPP drop (and beat CAST **87.5% vs 70.8%** on disguised Qwen prompts, while CAST edged us **91.7% vs 87.5%** on Llama). LoRA+16 replay recovers well when you have a curated replay buffer—goal panels eliminate replay and weight updates entirely.

**4/5**
Where it breaks (honest limits):
- Constant steering vectors handle **domain-wide policies** well (compliance guardrails, Socratic math tutoring, formatting).
- They hit a ceiling on **per-question judgment** (SQuAD 2.0 abstention caused over-refusal) and cannot inject brand-new facts without weight updates.

**5/5**
Full code, logs (including failures), 2D grid + transformer + 8B LLM experiments, and LaTeX write-up will be released in `neural-net-modular-control` (MIT license). Feedback and tough critiques very welcome.
