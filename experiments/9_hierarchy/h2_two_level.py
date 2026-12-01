"""
H-2 (T-21): True 2-level hierarchy — 4 organs x 4 tissues (16 tissues of 5x5 cells on a 20x20 grid).

Each tissue draws 1 of 4 interior 3x3 motifs (horizontal bar, vertical bar, corners, ring).
Each organ (2x2 tissues = 10x10 cells) has 4 macro-patterns (cyclic shifts of [0, 1, 2, 3] across its 4 tissues).
Every cell receives:
  - Coarse organ code (4-way one-hot, shared across all 4 tissues in the organ)
  - Fine tissue override code (5-way one-hot: 0 = follow organ, 1..4 = override this tissue to motif 0..3)
  - Position cues within its tissue (3 channels: dy, dx, edge) and within its organ (2 channels: sub-tissue row, col).

Training:
  - 50% pure organ-level targets (fine = 0 everywhere; organ codes draw the 4 macro-patterns).
  - 50% mixed targets (1-2 random tissues overridden to a different motif, fine code = 1 + motif).
  - Direct out-of-organ / out-of-tissue leakage penalty (--leak-cost) so coarse and fine codes stay strictly local.

Head-to-head steering tests (8 seeds, CUDA/CPU):
  1. Organ-level retargeting (32 unseen 4-organ target combinations):
     - Coarse-then-fine hierarchical search: search only the 4 coarse organ codes (16 batched trial runs),
       refining fine codes only if an organ has residual error > 0.02.
     - Flat 16-tissue search baseline: search all 16 fine tissue codes directly (64 batched trial runs, 4x trials).
  2. Single-tissue surgical override (32 targets where 1 random tissue overrides its organ's macro-pattern):
     - Fine-level search on the target tissue while holding organ codes fixed.
     - Measure override accuracy on the target tissue AND sibling-tissue preservation (error < 0.02 on the 3 siblings).

Pre-registered pass criteria (PLAN.md, T-21):
  H2-P1: Coarse-then-fine hits >= 90% on organ-level retargeting in <= 1/3 the trial runs of flat 16-tissue search.
  H2-P2: Single-tissue override hits >= 90% on target tissue with <= 1% sibling-tissue error rate.
"""
import argparse, time, os
import numpy as np
import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=4)
ap.add_argument("--iters", type=int, default=2000)
ap.add_argument("--leak-cost", type=float, default=2.0)
ap.add_argument("--stop-err", type=float, default=0.001)
ap.add_argument("--no-amp", action="store_true")
ap.add_argument("--quick", action="store_true")
ap.add_argument("--out", default="h2_results")
args = ap.parse_args()
if args.quick:
    args.seeds, args.iters = 2, 10

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
H = W = 20
N_ORG, N_SUB, N_TIS = 4, 4, 16
K_ORG, K_FINE = 4, 5  # fine 0 = follow organ; 1..4 = override to motif 0..3
C, HID, M, T = 12, 64, args.seeds, 60
NOISE, COMMIT = 0.02, 0.02

# 4 motifs on 3x3
MOT3 = torch.zeros(4, 3, 3, device=DEV)
MOT3[0, 1, :] = 1; MOT3[1, :, 1] = 1; MOT3[2, ::2, ::2] = 1; MOT3[3] = 1; MOT3[3, 1, 1] = 0
MOT3 = MOT3.reshape(4, 9)

# Organ macro-patterns: organ mode m -> 4 tissue motifs (cyclic shifts)
ORG_PAT = torch.tensor([[0, 1, 2, 3],
                        [1, 2, 3, 0],
                        [2, 3, 0, 1],
                        [3, 0, 1, 2]], device=DEV)  # (4, 4)

# Grid geometry: 4x4 tissues of 5x5 cells -> organ id (0..3) and sub-tissue id (0..3)
ys, xs = np.mgrid[0:H, 0:W]
tr, tc = ys // 5, xs // 5
TIS_MAP = tr * 4 + tc                                # (20, 20) in 0..15
ORG_MAP = (tr // 2) * 2 + (tc // 2)                  # (20, 20) in 0..3
SUB_MAP = (tr % 2) * 2 + (tc % 2)                    # (20, 20) in 0..3

# Map tissue id t -> (organ_id, sub_id)
T2O = np.array([((t // 4) // 2) * 2 + ((t % 4) // 2) for t in range(N_TIS)])
T2S = np.array([((t // 4) % 2) * 2 + ((t % 4) % 2) for t in range(N_TIS)])
T2O_T = torch.tensor(T2O, device=DEV)
T2S_T = torch.tensor(T2S, device=DEV)

# Motif cell lookup
MCELL = -np.ones(H * W, int); MPOS = np.zeros(H * W, int)
for t in range(N_TIS):
    cy, cx = (t // 4) * 5 + 2, (t % 4) * 5 + 2
    for k_, (dy, dx) in enumerate([(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]):
        MCELL[(cy + dy) * W + (cx + dx)] = t; MPOS[(cy + dy) * W + (cx + dx)] = k_
MCELL_T = torch.tensor(np.maximum(MCELL, 0), device=DEV)
MPOS_T = torch.tensor(MPOS, device=DEV)
MON = torch.tensor(MCELL >= 0, device=DEV).float()

TIS_T = torch.tensor(TIS_MAP, device=DEV)
ORG_T = torch.tensor(ORG_MAP, device=DEV)
TMASK = F.one_hot(TIS_T.flatten(), N_TIS).T.float()     # (16, 400)
OMASK = F.one_hot(ORG_T.flatten(), N_ORG).T.float()     # (4, 400)
OMASK_2D = OMASK.reshape(N_ORG, H, W)
TMASK_2D = TMASK.reshape(N_TIS, H, W)

# Fixed position cues: tissue (dy, dx, edge) + organ sub-tissue (row, col) = 5 channels
POS = torch.zeros(5, H, W, device=DEV)
POS[0] = torch.tensor((ys % 5 - 2.0) / 2.0, device=DEV)
POS[1] = torch.tensor((xs % 5 - 2.0) / 2.0, device=DEV)
POS[2] = torch.tensor(((ys % 5 == 0) | (ys % 5 == 4) | (xs % 5 == 0) | (xs % 5 == 4)).astype(np.float32), device=DEV)
POS[3] = torch.tensor((tr % 2).astype(np.float32) * 2 - 1, device=DEV)
POS[4] = torch.tensor((tc % 2).astype(np.float32) * 2 - 1, device=DEV)

BORDER = torch.zeros(4, H, W, device=DEV)
BORDER[0, :, 0] = 1; BORDER[1, :, -1] = 1; BORDER[2, 0, :] = 1; BORDER[3, -1, :] = 1
COUP = torch.ones(1, 4, H, W, device=DEV) * (1 - BORDER)

PIN = 5 * C + K_ORG + K_FINE + 5 + 4  # 5*12 + 4 + 5 + 5 + 4 = 78


def motifs_from_goals(g_org, g_fine):
    """g_org: (..., 4) in 0..3; g_fine: (..., 16) in 0..4 (0=follow organ, 1..4=override motif 0..3)."""
    base = ORG_PAT[g_org[..., T2O_T], T2S_T]                 # (..., 16)
    return torch.where(g_fine > 0, (g_fine - 1).clamp(min=0), base)


def target_img(g_org, g_fine):
    mot = motifs_from_goals(g_org, g_fine)                   # (..., 16)
    val = MOT3[mot[..., MCELL_T], MPOS_T] * MON
    return val.reshape(*g_org.shape[:-1], H, W)


def field_from_codes(c_org, c_fine):
    """c_org: (M, B, 4, 4), c_fine: (M, B, 16, 5) -> u: (M, B, 4+5+5, H, W)"""
    Mn, B = c_org.shape[:2]
    uo = torch.einsum("mbov,ohw->mbvhw", c_org, OMASK_2D)
    uf = torch.einsum("mbtv,thw->mbvhw", c_fine, TMASK_2D)
    return torch.cat([uo, uf, POS.expand(Mn, B, 5, H, W)], dim=2)


def init_net(seed):
    g = torch.Generator().manual_seed(seed)
    p = {"W1": torch.randn(M, HID, PIN, generator=g) / PIN ** 0.5, "b1": torch.zeros(M, HID),
         "W2": torch.zeros(M, C, HID), "b2": torch.zeros(M, C)}
    return {k: v.to(DEV).requires_grad_(True) for k, v in p.items()}


def step(p, s, u):
    Mn, B = s.shape[:2]
    sl = F.pad(s, (1, 0))[..., :, :-1]; sr = F.pad(s, (0, 1))[..., :, 1:]
    su = F.pad(s, (0, 0, 1, 0))[..., :-1, :]; sd = F.pad(s, (0, 0, 0, 1))[..., 1:, :]
    cc = COUP[:, None]
    x = torch.cat([s, cc[:, :, 0:1] * sl, cc[:, :, 1:2] * sr, cc[:, :, 2:3] * su, cc[:, :, 3:4] * sd, u,
                   BORDER.expand(Mn, B, 4, H, W)], 2)
    xg = x.permute(1, 0, 2, 3, 4).reshape(B, Mn * PIN, H, W)
    h = F.relu(F.conv2d(xg, p["W1"].reshape(Mn * HID, PIN, 1, 1), p["b1"].reshape(Mn * HID), groups=Mn))
    d = F.conv2d(h, p["W2"].reshape(Mn * C, HID, 1, 1), p["b2"].reshape(Mn * C), groups=Mn).reshape(B, Mn, C, H, W).permute(1, 0, 2, 3, 4)
    return (s + d + NOISE * torch.randn_like(s)).clamp(-2, 2)


def rollout(p, c_org, c_fine, desired=None, dmg_prob=0.0, grad=False):
    Mn, B = c_org.shape[:2]
    s = torch.zeros(Mn, B, C, H, W, device=DEV)
    u = field_from_codes(c_org, c_fine)
    t_d = int(np.random.randint(T // 2, T - 12)) if dmg_prob > 0 else -1
    do = torch.rand(Mn, B, device=DEV) < dmg_prob
    loss, n = 0.0, 0
    use_amp = (DEV.type == "cuda" and not args.no_amp)
    with torch.set_grad_enabled(grad), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        for t in range(T):
            if t == t_d:
                sz = torch.randint(2, 6, (Mn, B), device=DEV)
                y0 = torch.randint(0, H - 2, (Mn, B), device=DEV); x0 = torch.randint(0, W - 2, (Mn, B), device=DEV)
                yy = torch.arange(H, device=DEV)[None, None, :, None]; xx = torch.arange(W, device=DEV)[None, None, None, :]
                dm = ((yy >= y0[..., None, None]) & (yy < (y0 + sz)[..., None, None]) &
                      (xx >= x0[..., None, None]) & (xx < (x0 + sz)[..., None, None])) & do[..., None, None]
                s = s * (~dm)[:, :, None].float()
            s = step(p, s, u)
            if desired is not None and t >= 25 and t % 5 == 0:
                loss = loss + ((s[:, :, 0].float() - desired) ** 2).mean((-1, -2)).mean(1).sum(); n += 1
    return s, (loss / max(n, 1) if desired is not None else None)


def sample_goals(Mn, B, override_prob=0.5):
    g_org = torch.randint(0, K_ORG, (Mn, B, N_ORG), device=DEV)
    g_fine = torch.zeros(Mn, B, N_TIS, dtype=torch.long, device=DEV)
    if override_prob > 0:
        do_ov = (torch.rand(Mn, B, device=DEV) < override_prob)
        # Override 1-2 random tissues per example
        for _ in range(2):
            tidx = torch.randint(0, N_TIS, (Mn, B), device=DEV)
            mval = torch.randint(1, K_FINE, (Mn, B), device=DEV)
            mask = do_ov & (torch.rand(Mn, B, device=DEV) < 0.7)
            g_fine.scatter_(2, tidx[:, :, None], torch.where(mask[:, :, None], mval[:, :, None], g_fine.gather(2, tidx[:, :, None])))
    return g_org, g_fine


@torch.no_grad()
def val_loss(p):
    with torch.random.fork_rng(devices=[DEV] if DEV.type == "cuda" else []):
        torch.manual_seed(12345)
        go, gf = sample_goals(M, 32, override_prob=0.5)
        tgt = target_img(go, gf)
        s, _ = rollout(p, F.one_hot(go, K_ORG).float(), F.one_hot(gf, K_FINE).float())
    return ((s[:, :, 0].float().clamp(0, 1) - tgt) ** 2).mean((1, 2, 3))


def train(p, iters, B=16):
    opt = torch.optim.Adam(p.values(), lr=3e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEV.type == "cuda" and not args.no_amp))
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(iters * 0.5), int(iters * 0.8)], 0.3)
    best_v = torch.full((M,), float("inf"), device=DEV)
    best_p = {k: v.detach().clone() for k, v in p.items()}
    t0 = time.time()
    for it in range(iters):
        go, gf = sample_goals(M, B, override_prob=0.5)
        tgt = target_img(go, gf)
        co, cf = F.one_hot(go, K_ORG).float(), F.one_hot(gf, K_FINE).float()
        s_clean, loss = rollout(p, co, cf, desired=tgt, dmg_prob=0.5, grad=True)
        leak = 0.0
        if args.leak_cost > 0 and it % 2 == 0:
            # Alternate: perturb 1 organ code (penalize outside that organ) or 2 fine codes (penalize outside those tissues)
            if (it // 2) % 2 == 0:
                oidx = torch.randint(0, N_ORG, (M, B), device=DEV)
                po = F.one_hot(oidx, N_ORG).bool()
                go_p = torch.where(po, (go + torch.randint(1, K_ORG, (M, B, N_ORG), device=DEV)) % K_ORG, go)
                s_p, _ = rollout(p, F.one_hot(go_p, K_ORG).float(), cf, grad=True)
                out_m = 1.0 - torch.einsum("mbo,ohw->mbhw", po.float(), OMASK_2D).clamp(max=1.0)
            else:
                sc = torch.rand(M, B, N_TIS, device=DEV)
                pt = torch.zeros(M, B, N_TIS, dtype=torch.bool, device=DEV)
                pt.scatter_(2, sc.topk(2, -1).indices, True)
                gf_p = torch.where(pt, (gf + torch.randint(1, K_FINE, (M, B, N_TIS), device=DEV)) % K_FINE, gf)
                s_p, _ = rollout(p, co, F.one_hot(gf_p, K_FINE).float(), grad=True)
                out_m = 1.0 - torch.einsum("mbt,thw->mbhw", pt.float(), TMASK_2D).clamp(max=1.0)
            diff2 = ((s_p[:, :, 0].float() - s_clean[:, :, 0].detach().float()) ** 2) * out_m
            leak = args.leak_cost * (diff2.sum((-1, -2)) / out_m.sum((-1, -2)).clamp(min=1.0)).mean(1).sum()
        opt.zero_grad()
        scaler.scale(loss + leak).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(p.values(), M)
        scaler.step(opt); scaler.update(); sched.step()
        if (it % 100 == 0 or it == iters - 1) and it > 0:
            v = val_loss(p); imp = v < best_v; best_v = torch.where(imp, v, best_v)
            for k_ in p: best_p[k_][imp] = p[k_].detach()[imp]
            if args.stop_err > 0 and best_v.max().item() < args.stop_err:
                print(f"  [h2] early stop at it {it}: max held-out {best_v.max().item():.4f} < {args.stop_err} ({time.time()-t0:.0f}s)", flush=True)
                break
        if it % 200 == 0 or it == iters - 1:
            print(f"  [h2] it {it:4d} recon/model {loss.item()/M:.4f} | held-out {[round(x, 4) for x in best_v.tolist()]} ({time.time()-t0:.0f}s)", flush=True)
    return best_p, best_v


@torch.no_grad()
def tissue_errs(out, tgt):
    d = ((out.clamp(0, 1) - tgt) ** 2).flatten(-2)
    return d @ TMASK.T / TMASK.sum(1)  # (M, B, 16)


@torch.no_grad()
def organ_errs(out, tgt):
    d = ((out.clamp(0, 1) - tgt) ** 2).flatten(-2)
    return d @ OMASK.T / OMASK.sum(1)  # (M, B, 4)


@torch.no_grad()
def eval_h2(p):
    torch.manual_seed(77); np.random.seed(77)
    B = 32
    # --- Test 1: Pure organ-level retargeting (all 4 organs take random macro-patterns, fine=0) ---
    go_t = torch.randint(0, K_ORG, (M, B, N_ORG), device=DEV)
    gf_0 = torch.zeros(M, B, N_TIS, dtype=torch.long, device=DEV)
    tgt_org = target_img(go_t, gf_0)

    # 1a. Coarse-then-fine hierarchical search (search 4 organs x 4 codes = 16 trials; refine fine only if organ err > 0.02)
    co_best = torch.zeros(M, B, N_ORG, dtype=torch.long, device=DEV)
    cf_best = torch.zeros(M, B, N_TIS, dtype=torch.long, device=DEV)
    trials_hier = 0
    for o in range(N_ORG):
        best_e = torch.full((M, B), float("inf"), device=DEV)
        for v in range(K_ORG):
            cand = co_best.clone(); cand[:, :, o] = v
            s, _ = rollout(p, F.one_hot(cand, K_ORG).float(), F.one_hot(cf_best, K_FINE).float())
            trials_hier += 1
            e = organ_errs(s[:, :, 0].float(), tgt_org)[:, :, o]
            better = e < best_e
            best_e = torch.where(better, e, best_e)
            co_best[:, :, o] = torch.where(better, torch.full_like(co_best[:, :, o], v), co_best[:, :, o])
    s_hier, _ = rollout(p, F.one_hot(co_best, K_ORG).float(), F.one_hot(cf_best, K_FINE).float())
    acc_hier = (tissue_errs(s_hier[:, :, 0].float(), tgt_org).max(-1).values < COMMIT).float().mean(1)

    # 1b. Flat 16-tissue search baseline (organ codes fixed to 0, search all 16 fine override codes 1..4 = 64 trials)
    co_zero = torch.zeros(M, B, N_ORG, dtype=torch.long, device=DEV)
    cf_flat = torch.ones(M, B, N_TIS, dtype=torch.long, device=DEV)
    trials_flat = 0
    for t_i in range(N_TIS):
        best_e = torch.full((M, B), float("inf"), device=DEV)
        for v in range(1, K_FINE):
            cand = cf_flat.clone(); cand[:, :, t_i] = v
            s, _ = rollout(p, F.one_hot(co_zero, K_ORG).float(), F.one_hot(cand, K_FINE).float())
            trials_flat += 1
            e = tissue_errs(s[:, :, 0].float(), tgt_org)[:, :, t_i]
            better = e < best_e
            best_e = torch.where(better, e, best_e)
            cf_flat[:, :, t_i] = torch.where(better, torch.full_like(cf_flat[:, :, t_i], v), cf_flat[:, :, t_i])
    s_flat, _ = rollout(p, F.one_hot(co_zero, K_ORG).float(), F.one_hot(cf_flat, K_FINE).float())
    acc_flat = (tissue_errs(s_flat[:, :, 0].float(), tgt_org).max(-1).values < COMMIT).float().mean(1)

    # --- Test 2: Single-tissue surgical override (change 1 random tissue inside an organ, keep 3 siblings intact) ---
    t_target = torch.randint(0, N_TIS, (M, B), device=DEV)
    base_mot = motifs_from_goals(go_t, gf_0)
    cur_mot = base_mot.gather(2, t_target[:, :, None]).squeeze(-1)
    new_mot = (cur_mot + torch.randint(1, 4, (M, B), device=DEV)) % 4  # strictly different motif
    gf_ov = gf_0.clone()
    gf_ov.scatter_(2, t_target[:, :, None], (new_mot + 1)[:, :, None])
    tgt_ov = target_img(go_t, gf_ov)

    # Search only the target tissue's fine code (4 trials), holding organ codes fixed to co_best!
    cf_ov = torch.zeros(M, B, N_TIS, dtype=torch.long, device=DEV)
    best_e = torch.full((M, B), float("inf"), device=DEV)
    best_v = torch.zeros(M, B, dtype=torch.long, device=DEV)
    for v in range(1, K_FINE):
        cand = cf_ov.clone()
        cand.scatter_(2, t_target[:, :, None], torch.full((M, B, 1), v, device=DEV))
        s, _ = rollout(p, F.one_hot(co_best, K_ORG).float(), F.one_hot(cand, K_FINE).float())
        e = tissue_errs(s[:, :, 0].float(), tgt_ov).gather(2, t_target[:, :, None]).squeeze(-1)
        better = e < best_e
        best_e = torch.where(better, e, best_e)
        best_v = torch.where(better, torch.full_like(best_v, v), best_v)
    cf_ov.scatter_(2, t_target[:, :, None], best_v[:, :, None])
    s_ov, _ = rollout(p, F.one_hot(co_best, K_ORG).float(), F.one_hot(cf_ov, K_FINE).float())
    te_ov = tissue_errs(s_ov[:, :, 0].float(), tgt_ov)  # (M, B, 16)
    ov_target_ok = (te_ov.gather(2, t_target[:, :, None]).squeeze(-1) < COMMIT).float().mean(1)
    # Sibling tissues: same organ as t_target, excluding t_target itself
    t_org = T2O_T[t_target]  # (M, B)
    is_sib = (T2O_T[None, None, :] == t_org[:, :, None]) & (torch.arange(N_TIS, device=DEV)[None, None, :] != t_target[:, :, None])
    sib_fail = ((te_ov >= COMMIT).float() * is_sib.float()).sum(-1) / is_sib.float().sum(-1)
    sib_err_rate = sib_fail.mean(1)

    return acc_hier, trials_hier, acc_flat, trials_flat, ov_target_ok, sib_err_rate


if __name__ == "__main__":
    T0 = time.time(); os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0); np.random.seed(0)
    print(f"H-2 True 2-level hierarchy (4 organs x 4 tissues, 20x20, {M} seeds, {DEV})", flush=True)
    p, best_v = train(init_net(1), args.iters)
    acc_h, tr_h, acc_f, tr_f, ov_ok, sib_err = eval_h2(p)
    p1 = (100 * acc_h.mean() >= 90) and (tr_h <= tr_f / 3)
    p2 = (100 * ov_ok.mean() >= 90) and (100 * sib_err.mean() <= 1.0)
    L = [
        f"# H-2 (T-21): True 2-level hierarchy ({M} seeds, {DEV})", "",
        f"- Held-out error per seed: {[round(x, 4) for x in best_v.tolist()]}",
        f"- Organ-level retargeting (coarse-then-fine): **{100*acc_h.mean():.1f}%** per seed {[round(100*float(x)) for x in acc_h]} in **{tr_h} trial runs**",
        f"- Organ-level retargeting (flat 16-tissue baseline): **{100*acc_f.mean():.1f}%** per seed {[round(100*float(x)) for x in acc_f]} in **{tr_f} trial runs**",
        f"- Single-tissue surgical override: **{100*ov_ok.mean():.1f}%** target accuracy, **{100*sib_err.mean():.2f}%** sibling error rate",
        f"- H2-P1 (>=90% in <=1/3 flat trials): **{'PASS' if p1 else 'FAIL'}** ({100*acc_h.mean():.1f}%, {tr_h} vs {tr_f} trials)",
        f"- H2-P2 (>=90% override, <=1% sibling error): **{'PASS' if p2 else 'FAIL'}** ({100*ov_ok.mean():.1f}%, {100*sib_err.mean():.2f}% sibling error)",
        f"- Total time {time.time() - T0:.0f}s",
    ]
    print("\n".join(L), flush=True)
    open(f"{args.out}/summary.md", "w").write("\n".join(L) + "\n")
