# H-1 (T-19): Direct leakage penalty on small squares (`--leak-cost`, 2026-11-29, T4, 4 seeds)

World: `irregular world 0`, small squares (`--hier 5`, 25 parts of 3×3 cells, no true tissue labels), 4 options, 8 codes, `--encode-noise --code-bal 0.05 --skip-grad`.
Pre-registered pass criterion (PLAN.md, T-19): **best search >= 80% AND encoder >= 90%** (mean of 4 seeds).

| Variant | Held-out error per seed | Encoder | Search (probe influence) | Search (own cells) | Verdict |
|---|---|---|---|---|---|
| baseline (`T-17`, no noise/leak) | 0.0003 | 100% | 4% | 0% | baseline |
| best random codes (`T-18`, 60% noise) | — | 71% [59, 50, 88, 78] | 62% [59, 28, 72, 88] | 66% [69, 31, 75, 91] | FAIL (trade-off) |
| `h1_leak2` (`--leak-cost 2.0`) | 0.0004, 0.0009, 0.0005, 0.0004 | **98%** [100, 94, 100, 100] | **68%** [81, 62, 41, 88] | 41% [47, 44, 12, 59] | FAIL (close; trade-off broken) |
| `h1_leak10` (`--leak-cost 10.0`) | 0.0076, 0.0014, 0.0018, 0.0005 | 82% [28, 100, 100, 100] | 55% [16, 75, 50, 81] | 39% [3, 47, 28, 78] | FAIL (too strong on seed 0) |

## Reading
- **Broke the encoder vs. search trade-off:** `--leak-cost 2.0` kept the encoder at **98%** (`[100, 94, 100, 100]`) while lifting search from **4% -> 68%** (2 of 4 seeds cleared 80%: `81%` and `88%`), beating random-code training on both metrics simultaneously (vs. 71% encoder / 66% search).
- `leak=10.0` was too strong (seed 0 failed to converge cleanly), suggesting the sweet spot is around `leak=3.0–5.0` or combining `leak=2.0` with search-in-the-loop.
- Still short of the 80% mean search bar (`68%`), so H-1 (`T-19`) remains open.

## Follow-up v2: `leak=4.0 (k=1)` and `leak=2.0 (k=3)` (2026-11-29, T4, 4 seeds)

Same setup (`irregular world 0`, `--hier 5`, 25 small squares, 4 seeds, `--encode-noise --code-bal 0.05 --skip-grad`). Early stopping triggered at steps 1100 and 1300 (1149s and 1215s total).

| Variant | Held-out error per seed | Encoder | Search (probe influence) | Search (own cells) | Verdict |
|---|---|---|---|---|---|
| `h1_leak4_k1` (`--leak-cost 4.0 --leak-k 1`) | 0.0006, 0.0005, 0.0005, 0.0006 | **100%** [100, 100, 100, 100] | 68% [53, 50, 84, 84] | 49% [50, 34, 34, 78] | FAIL |
| `h1_leak2_k3` (`--leak-cost 2.0 --leak-k 3`) | 0.0006, 0.0004, 0.0007, 0.0005 | **100%** [100, 100, 100, 100] | **77%** [66, 91, 50, 100] | 50% [47, 25, 44, 84] | FAIL (3 pts shy; 1 seed 100%, 1 seed 91%) |

Reading: denser locality perturbations (`k=3` parts per leak rollout) kept the encoder at **100% on all 4 seeds** and lifted search from **68% -> 77%** (seeds hitting `91%` and `100%`), just 3 points short of the 80% mean bar. Next: test `k=5` / `k=6` (or `leak=3.0, k=5`).

## Follow-up v3: `leak=2.0 (k=6)` and `leak=3.0 (k=6)` (2026-11-30, T4, 4 seeds) — **PASS**

Same setup (`irregular world 0`, `--hier 5`, 25 small squares, 4 seeds, `--encode-noise --code-bal 0.05 --skip-grad`). Early stopping triggered at steps 1100 and 1500.

| Variant | Held-out error per seed | Encoder | Search (probe influence) | Search (own cells) | Verdict |
|---|---|---|---|---|---|
| `h1_leak2_k6` (`--leak-cost 2.0 --leak-k 6`) | 0.0007, 0.0007, 0.0005, 0.0006 | **100%** [100, 100, 100, 100] | **81%** [78, 62, 94, 91] | 66% [66, 44, 59, 97] | **PASS** |
| `h1_leak3_k6` (`--leak-cost 3.0 --leak-k 6`) | 0.0007, 0.0005, 0.0008, 0.0006 | **99%** [100, 100, 97, 100] | **97%** [100, 94, 94, 100] | 72% [72, 72, 66, 78] | **PASS** |

### Verdict: **PASS (H-1 / T-19 and Gate T-20 complete)**
- Both `k=6` variants clear both pre-registered bars (`search >= 80%` AND `encoder >= 90%`).
- `h1_leak3_k6` reaches **97% search** (`[100, 94, 94, 100]`) and **99% encoder** (`[100, 100, 97, 100]`) on 25 misaligned small squares over an irregular world with zero knowledge of true tissue boundaries—completely solving the T-17/T-18 trade-off and unblocking **H-2 (`T-21`, True 2-level hierarchy)**.
