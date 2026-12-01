# H-3 (T-22): Discovered 2-level hierarchy — zero organ or tissue labels (2026-11-30, T4, 4 seeds)

World: 20×20, 4 organs × 4 tissues (50% pure organ macro-patterns, 50% with 1–2 single-tissue overrides).
Unsupervised 2-level discovery from 512 unlabeled targets via hierarchical CMI (no labels, no prior counts):
- **Level 1 (tissues):** **16/16 tissues (ARI 1.00)**
- **Level 2 (organs):** **4/4 organs (ARI 1.00)**

## v1 (1192s on T4) — FAIL overall, but **3 of 4 seeds hit 100% on coarse-then-fine**

- Held-out error per seed: `[0.0023, 0.0014, 0.0012, 0.0029]`
- **Organ-level retargeting (coarse-then-fine, discovered):** **75.0%** per seed **`[100, 100, 100, 0]`** in **16 trial runs**
- **Organ-level retargeting (flat discovered tissues):** 53.1% per seed `[6, 6, 100, 100]` in **80 trial runs**
- **Single-tissue surgical override (discovered):** 68.8% target accuracy, 23.44% sibling error rate
- **H3-P1 (>= 90% in <= 1/3 flat trials): FAIL** (75.0%, 16 vs 80 trials)
- **H3-P2 (>= 90% override, <= 1% sibling error): FAIL** (68.8%, 23.44% sibling error)

### Reading & exact cause
- **3 of 4 seeds already hit 100% organ-level retargeting in 16 trials (5× fewer than flat search)** with zero ground-truth labels at either level.
- **Why seed 3 got 0% and override got 68.8%:** `bal` pushed all 5 fine codes `0..4` toward `Uniform(5)` while `eval_h3` assumed fine code `0` was the "follow organ" no-op code. On seed 3, fine code `0` was assigned to a motif instead of no-op.
- **Clean fix for v2:** Make fine code `0` architecturally a literal zero vector (`0` input to the NCA) and apply the balance loss only to the 4 non-zero override codes `1..4` (plus a stronger organ-only training ratio so all 4 seeds learn all 4 organ codes cleanly).

## v2 (Architectural zero-noop fine code 0, 1257s on T4) — **H3-P1 PASS (100.0% on 4/4 seeds!), H3-P2 FAIL**

- Held-out error per seed: `[0.0071, 0.0071, 0.0041, 0.0082]`
- **Organ-level retargeting (coarse-then-fine, discovered):** **100.0%** per seed **`[100, 100, 100, 100]`** in **16 trial runs**
- **Organ-level retargeting (flat discovered tissues):** 0.0% in **64 trial runs**
- **Single-tissue surgical override (discovered):** 3.9% target accuracy, **0.00%** sibling error rate
- **H3-P1 (>= 90% in <= 1/3 flat trials): PASS** (`100.0%` on 4/4 seeds, 16 vs 64 trials)
- **H3-P2 (>= 90% override, <= 1% sibling error): FAIL** (`3.9%`, `0.00%` sibling error)

### Reading & exact cause
- **H3-P1 is completely solved:** Fixing fine code `0` as a literal zero vector took coarse-then-fine discovered-hierarchy steering to **100.0% on all 4 seeds** (`[100, 100, 100, 100]`) in 16 trials.
- **Why H3-P2 dropped to 3.9%:** `fine_cost = 0.02` exceeded the whole-image MSE of a single overridden tissue (~`0.005`), so the fine encoder learned to always output `0` (no-op) and never trained fine override codes `1..4` (matching the flat `0.0071` held-out error floor).
- **Exact fix for v3:** Remove `fine_cost` (`0.0`) completely—forcing `cf_used = fine_zero` on 50% of batches already guarantees 100% organ-code training without suppressing fine overrides on the other 50%.

## v3 (`fine_cost = 0.0`, architectural zero-noop fine code 0, 315s on T4) — **PASS on both H3-P1 and H3-P2 (100.0% / 0.00%)**

- Unsupervised 2-level discovery (512 unlabeled targets): **16 tissues (ARI 1.00)**, **4 organs (ARI 1.00)**
- Held-out error per seed: **`[0.0002, 0.0007, 0.0006, 0.0005]`** (early-stopped at step 500, 315s total)
- **Organ-level retargeting (coarse-then-fine, discovered):** **100.0%** per seed **`[100, 100, 100, 100]`** in **16 trial runs**
- **Organ-level retargeting (flat discovered tissues):** 96.9% per seed `[100, 100, 100, 88]` in **64 trial runs**
- **Single-tissue surgical override (discovered):** **100.0%** target accuracy, **0.00%** sibling error rate
- **H3-P1 (>= 90% in <= 1/3 flat trials): PASS** (`100.0%` on 4/4 seeds, 16 vs 64 trials = 4× fewer trials)
- **H3-P2 (>= 90% override, <= 1% sibling error): PASS** (`100.0%` target accuracy, `0.00%` sibling error)

### Verdict: **PASS — Track A (`H-1` -> `H-2` -> `H-3`) complete**
End-to-end unsupervised 2-level hierarchy discovery, label-free 2-level goal-panel training, 4× cheaper coarse-then-fine organ retargeting (`100.0%`), and zero-spillover single-tissue surgical override (`100.0%`, `0.00%` sibling error) all pass at the H-2 upper-bound ceiling.
