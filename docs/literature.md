# Related work (first pass, 2026-11-24)

A quick scan to see what already exists near this project. Not exhaustive; to be extended before any write-up.

## Neural cellular automata (NCA) with goals or conditions
- **Growing neural cellular automata** (Mordvintsev, Randazzo, Niklasson, Levin, Distill 2020): the base method; a shared local rule grows and regrows a target image.
- **Goal-guided NCA** (Sudhakaran et al., 2022, arXiv:2205.06806): goal encodings change cell behaviour during growth; robust when only some cells receive the goal. Goals are trained, not searched, and cover the whole pattern.
- **Conditional NCA** (Sakour, 2025, arXiv:2512.08360): a class vector broadcast to every cell grows different MNIST digits with one rule.
- **Reusable regulatory handles** (Hartl, Montero, Barylli, Risi, Levin, arXiv:2609.29755): low-rank weight directions (LoRA) steer a frozen NCA's growth, such as scaling, and can be combined. The handles are global, not tied to parts, and isolating feature-specific directions proved hard. Closest in spirit to this project.
- Levin lab overviews: Hartl, Levin, Pio-Lopez, *Neural cellular automata: applications to biology and beyond classical AI* (arXiv:2509.11131); *BraiNCA* (arXiv:2604.01932).

## Modularity from a cost on connections
- Clune, Mouret, Lipson (2013, PMC3574393): a cost on connections makes evolved networks modular.
- Brain-inspired modular training, BIMT (Liu, Khona, Tegmark, arXiv:2305.08746) and *Growing Brains* (Liu, Khona, Fiete, Tegmark, arXiv:2310.07711): a connection-length cost gives visibly modular, more interpretable networks.
- Qian, Liang, Fiete (PRX Life 2026): noise-motivated regularisation yields modular connectivity that improves robustness and compositional generalisation.

## Finding modules in trained networks
- Filan et al., *Clusterability in neural networks* (arXiv:2003.04881 → 2103.03386): spectral clustering of weights; pruning and dropout make networks more modular.
- Golechha et al. (arXiv:2502.02470): standard models form enmeshed clusters; a clusterability loss makes separable modules, though they did not specialise more than in ordinary models.

## Steering frozen models without retraining
- Steer2Adapt (arXiv:2602.07276): adapts a language model to a new task by searching a combination of existing steering vectors from a handful of examples.
- Compositional steering tokens (arXiv:2601.05062) and vision–language steering of frozen robot policies (arXiv:2602.03973).

## What looks new here, tentatively
Each ingredient exists on its own: goal-conditioned NCAs, connection-cost modularity, clustering to find modules, and steering frozen models by search over a few controls. Not yet seen together:
1. one goal code **per part**, rather than a global goal or global weight direction;
2. parts **discovered** from learned, costly coupling and used directly as the control panel;
3. **search** over those per-part codes, with influence probing when parts interact, compared head-to-head with retraining and prompt tuning.

The novelty claim rests on that combination and on whether it holds beyond toy worlds. Comparisons a write-up would need: goal-guided NCA (trained global goals), LoRA-style regulatory handles, and search over steering-vector combinations.

## Cross-model alignment and interventional steering (added 2026-11-29)
- **Proving and Improving the Platonic Representation Hypothesis with JEPAs** (Balestriero & LeCun, Oct 2026, arXiv:2610.39302): proves that JEPAs trained on paired "good views" of the same scene converge to identical representations up to a rotation across modalities, highlighting observation co-variation structure over raw scale.
- **The Platonic Representation Hypothesis in Jacobian-Space** (Nov 2026): shows that steering/Jacobian directions converge up to a single rotation across vision and language models, and injecting a rotated vector into visual patch tokens edits only that spatial region.
- **Plato's Key** (Hazy Research, Stanford, Nov 2026): swaps hidden states between separately trained LLMs via one closed-form rotation and scale (median 41% factual transfer, zero gradient descent), and shows passive similarity metrics (mutual nearest neighbors, 4.5% transfer) fail to predict functional steerability compared to direct interventional swaps.

## Hierarchical and multi-scale goal control (added 2026-11-30)
- **[FeUdal Networks for Hierarchical Reinforcement Learning](https://arxiv.org/abs/1703.01161)** (Vezhnevets et al., 2017): separates a Manager that outputs coarse latent goals from a Worker that executes primitive actions to satisfy them. Closest conceptual precedent for our 2-level organ/tissue goal panel, though FeUdal goals are continuous and learned end-to-end by RL rather than discrete per-part codes discovered without labels and searched at test time.
- **[Modular Deep Learning](https://arxiv.org/abs/2302.11529)** (Pfeiffer, Ruder, Vulić, Ponti, 2023): survey covering computation routing, adapters, sparse Mixture-of-Experts, and modular composition. Highlights that most modular architectures pre-specify the module count and routing structure rather than discovering both from unlabeled data and pairing them with discrete test-time search.

## Surgical model editing and parameter-efficient adaptation (added 2026-11-30)
- **[LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)** (Hu et al., 2021): adapts frozen weights via low-rank weight updates trained by gradient descent. Serves as a core baseline in Track B; without replay of untouched skills, low-rank gradient updates still cause collateral forgetting on shared layers.
- **[Locating and Editing Factual Associations in GPT](https://arxiv.org/abs/2202.05262)** (ROME; Meng et al., 2022) and **[Mass-Editing Memory in a Transformer](https://arxiv.org/abs/2210.07229)** (MEMIT; Meng et al., 2022): locate factual associations in MLP layers and apply closed-form rank-one/multi-layer weight edits. Unlike our discrete goal-panel search (which keeps weights 100% frozen and switches per-module control codes), ROME/MEMIT directly rewrite MLP weights.
- **[Representation Engineering: A Top-Down Approach to AI Transparency](https://arxiv.org/abs/2310.01405)** (RepE; Zou et al., 2023): monitors and steers model behaviour by adding directions in activation space rather than retraining weights. Serves as our activation-steering baseline in Track B; global residual/FFN steering vectors can shift a target skill but leak into untouched skills unless gated by discovered modules.

## Conditional and routed activation steering in LLMs (added 2026-11-30)
- **[Programming Refusal with Conditional Activation Steering (CAST)](https://arxiv.org/abs/2409.05907)** (Sept 2024 / ICLR 2025): inspects LLM hidden activations at inference time to selectively apply or withhold steering vectors based on input context, avoiding indiscriminate collateral effects on other prompt types. Uses labelled category pairs to build condition vectors.
- **[Prototype-Based Dynamic Steering (PDS)](https://arxiv.org/html/2510.05498v1)** (Oct 2025): clusters contrastive activation differences via K-Means into prototypes and dynamically routes inputs to prototype steering vectors at inference time.
- **[Inference-Time Machine Unlearning via Gated Activation Redirection (GUARD-IT)](https://arxiv.org/html/2605.12765v3)** (July 2026): partitions a forget corpus into semantic clusters and uses a similarity gateway at inference time to route queries to cluster-specific steering vectors without weight updates. Also notes the dual-use reversibility trade-off of externalised steering controls.
- **[Selective Steering](https://arxiv.org/html/2601.19375v1)** (Jan 2026) and **[GAPS: Dimension-Level Gates for Conditional Activation Steering](https://arxiv.org/html/2609.01878v1)** (Sept 2026): refine conditional steering with norm-preserving rotations, discriminative layer selection, and dimension-level gating.

*Novelty note:* Context-gated steering on frozen LLMs is already established by CAST, PDS, and GUARD-IT. What remains distinct in `levin-ai` is combining **label-free discovery of both module count `K` and 2-level coarse/fine hierarchies** with **discrete per-module goal panels searched at test time** across both spatial neural cellular automata and non-spatial transformers.
