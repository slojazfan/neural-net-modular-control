"""
H-3 (T-22): Discovered 2-level hierarchy — discover BOTH tissue and organ boundaries from unlabeled targets,
train 2-level goal panels WITHOUT ground-truth labels (via learned encoders + Gumbel + balance loss + leak penalty),
and steer via coarse-then-fine search vs. flat search (20x20, 4 organs x 4 tissues).

Discovery (512 unlabeled target images Y, no labels, no prior counts of organs or tissues):
  Level 1 (tissues): Local 4-neighbor pairwise/3-way CMI > 0.15 bits on active cells + nearest-centroid fill.
  Level 2 (organs):  Hash each discovered tissue's active-cell pattern across the 512 targets into discrete tissue
                     states S_t; compute pairwise MI I(S_a; S_b) between all tissue pairs; link pairs with MI > 0.25
                     bits -> connected components give the discovered organs!

Pre-registered criteria (PLAN.md, T-22):
  H3-P1: Coarse-then-fine steering through DISCOVERED hierarchy within 10 points of H-2 (>= 90%) in <= 1/3 flat trials.
  H3-P2: Single-tissue surgical override through DISCOVERED hierarchy >= 90% target accuracy, <= 1% sibling error.
"""
import argparse, time, os
from collections import deque
import numpy as np
import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=4)
ap.add_argument("--iters", type=int, default=2000)
ap.add_argument("--leak-cost", type=float, default=2.0)
ap.add_argument("--code-bal", type=float, default=0.05)
ap.add_argument("--stop-err", type=float, default=0.001)
ap.add_argument("--no-amp", action="store_true")
ap.add_argument("--quick", action="store_true")
ap.add_argument("--out", default="h3_results")
args = ap.parse_args()
if args.quick:
    args.seeds, args.iters = 2, 10

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
H = W = 20
N_ORG_TRUE, N_TIS_TRUE = 4, 16
V_ORG, V_FINE = 4, 5   # 4 organ codes, 5 fine codes (learned end-to-end without labels!)
C, HID, M, T = 12, 64, args.seeds, 60
NOISE, COMMIT = 0.02, 0.02

# Ground-truth world (used ONLY to generate unlabeled target images and score final accuracy/ARI)
MOT3 = torch.zeros(4, 3, 3, device=DEV)
MOT3[0, 1, :] = 1; MOT3[1, :, 1] = 1; MOT3[2, ::2, ::2] = 1; MOT3[3] = 1; MOT3[3, 1, 1] = 0
MOT3 = MOT3.reshape(4, 9)
ORG_PAT = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0], [2, 3, 0, 1], [3, 0, 1, 2]], device=DEV)

ys, xs = np.mgrid[0:H, 0:W]
tr, tc = ys // 5, xs // 5
TIS_TRUE = tr * 4 + tc
ORG_TRUE = (tr // 2) * 2 + (tc // 2)
T2O_TRUE = np.array([((t // 4) // 2) * 2 + ((t % 4) // 2) for t in range(N_TIS_TRUE)])
T2S_TRUE = np.array([((t // 4) % 2) * 2 + ((t % 4) % 2) for t in range(N_TIS_TRUE)])
T2O_T = torch.tensor(T2O_TRUE, device=DEV); T2S_T = torch.tensor(T2S_TRUE, device=DEV)

MCELL = -np.ones(H * W, int); MPOS = np.zeros(H * W, int)
for t in range(N_TIS_TRUE):
    cy, cx = (t // 4) * 5 + 2, (t % 4) * 5 + 2
    for k_, (dy, dx) in enumerate([(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]):
        MCELL[(cy + dy) * W + (cx + dx)] = t; MPOS[(cy + dy) * W + (cx + dx)] = k_
MCELL_T = torch.tensor(np.maximum(MCELL, 0), device=DEV); MPOS_T = torch.tensor(MPOS, device=DEV)
MON = torch.tensor(MCELL >= 0, device=DEV).float()
TMASK_TRUE = F.one_hot(torch.tensor(TIS_TRUE, device=DEV).flatten(), N_TIS_TRUE).T.float()

BORDER = torch.zeros(4, H, W, device=DEV)
BORDER[0, :, 0] = 1; BORDER[1, :, -1] = 1; BORDER[2, 0, :] = 1; BORDER[3, -1, :] = 1
COUP = torch.ones(1, 4, H, W, device=DEV) * (1 - BORDER)


def ari(a, b):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    _, a = np.unique(a, return_inverse=True); _, b = np.unique(b, return_inverse=True)
    n = len(a); tab = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(tab, (a, b), 1)
    c2 = lambda x: x * (x - 1) / 2
    idx = c2(tab).sum(); ai = c2(tab.sum(1)).sum(); bi = c2(tab.sum(0)).sum(); tot = c2(n)
    exp = ai * bi / max(tot, 1); den = 0.5 * (ai + bi) - exp
    return float((idx - exp) / den) if den > 1e-12 else 0.0


def motifs_from_goals(g_org, g_fine):
    base = ORG_PAT[g_org[..., T2O_T], T2S_T]
    return torch.where(g_fine > 0, (g_fine - 1).clamp(min=0), base)


def target_img(g_org, g_fine):
    mot = motifs_from_goals(g_org, g_fine)
    val = MOT3[mot[..., MCELL_T], MPOS_T] * MON
    return val.reshape(*g_org.shape[:-1], H, W)


def sample_goals(Mn, B, override_prob=0.5):
    g_org = torch.randint(0, 4, (Mn, B, N_ORG_TRUE), device=DEV)
    g_fine = torch.zeros(Mn, B, N_TIS_TRUE, dtype=torch.long, device=DEV)
    if override_prob > 0:
        do_ov = (torch.rand(Mn, B, device=DEV) < override_prob)
        for _ in range(2):
            tidx = torch.randint(0, N_TIS_TRUE, (Mn, B), device=DEV)
            mval = torch.randint(1, 5, (Mn, B), device=DEV)
            mask = do_ov & (torch.rand(Mn, B, device=DEV) < 0.7)
            g_fine.scatter_(2, tidx[:, :, None], torch.where(mask[:, :, None], mval[:, :, None], g_fine.gather(2, tidx[:, :, None])))
    return g_org, g_fine


def discover_hierarchy_cmi(Y, thr_cell=0.15, thr_org=0.25):
    """Unsupervised 2-level hierarchical CMI discovery from unlabeled target images Y (B, H, W)."""
    Yb = (np.asarray(Y) > 0.5).astype(np.int32)
    B, HH, WW = Yb.shape
    active = Yb.var(axis=0) > 1e-4

    def h_bits(cols):
        codes = np.zeros(B, dtype=np.int32)
        for j in range(cols.shape[1]): codes = (codes << 1) | cols[:, j]
        cnt = np.bincount(codes, minlength=1 << cols.shape[1]); p_ = cnt[cnt > 0] / B
        return float(-(p_ * np.log2(p_)).sum())

    def edge_score(y1, x1, y2, x2):
        a, b = Yb[:, y1, x1:x1+1], Yb[:, y2, x2:x2+1]
        best = h_bits(a) + h_bits(b) - h_bits(np.hstack([a, b]))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                for yy, xx in ((y1+dy, x1+dx), (y2+dy, x2+dx)):
                    if not (0 <= yy < HH and 0 <= xx < WW and active[yy, xx]): continue
                    if (yy, xx) in ((y1, x1), (y2, x2)): continue
                    if max(abs(yy-y1), abs(xx-x1)) <= 1 and max(abs(yy-y2), abs(xx-x2)) <= 1:
                        w = Yb[:, yy, xx:xx+1]
                        cmi = h_bits(np.hstack([a, w])) + h_bits(np.hstack([b, w])) - h_bits(w) - h_bits(np.hstack([a, b, w]))
                        if cmi > best: best = cmi
        return best

    # Level 1: discover tissues from active-cell CMI
    lab_act = -np.ones((HH, WW), dtype=int); n_tis = 0
    for y in range(HH):
        for x in range(WW):
            if not active[y, x] or lab_act[y, x] >= 0: continue
            q = deque([(y, x)]); lab_act[y, x] = n_tis
            while q:
                cy, cx = q.popleft()
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < HH and 0 <= nx < WW and active[ny, nx] and lab_act[ny, nx] < 0:
                        if edge_score(cy, cx, ny, nx) > thr_cell:
                            lab_act[ny, nx] = n_tis; q.append((ny, nx))
            n_tis += 1
    yy, xx = np.mgrid[0:HH, 0:WW]
    cents = np.array([[yy[lab_act == c].mean(), xx[lab_act == c].mean()] for c in range(n_tis)])
    tis_map = lab_act.copy(); silent = tis_map < 0
    if silent.any():
        d = (yy[silent, None] - cents[:, 0]) ** 2 + (xx[silent, None] - cents[:, 1]) ** 2
        tis_map[silent] = d.argmin(-1)

    # Level 2: discover organs via pairwise MI between discovered tissues' active-cell patterns!
    states = []
    for t in range(n_tis):
        pts = np.argwhere(lab_act == t)
        # Hash binary vector of active cells in tissue t into discrete integer state IDs
        rows = [tuple(Yb[b, pts[:, 0], pts[:, 1]].tolist()) for b in range(B)]
        _, inv = np.unique(rows, axis=0, return_inverse=True)
        states.append(inv)

    def mi_disc(a, b):
        ka, kb = int(a.max()) + 1, int(b.max()) + 1
        joint = np.zeros((ka, kb), dtype=np.float64)
        np.add.at(joint, (a, b), 1.0 / len(a))
        pa, pb = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
        nz = joint > 0
        return float((joint[nz] * np.log2(joint[nz] / (pa * pb)[nz])).sum())

    adj = np.zeros((n_tis, n_tis), dtype=bool)
    for a in range(n_tis):
        for b in range(a + 1, n_tis):
            if mi_disc(states[a], states[b]) > thr_org:
                adj[a, b] = adj[b, a] = True

    t2o = -np.ones(n_tis, dtype=int); n_org = 0
    for t in range(n_tis):
        if t2o[t] >= 0: continue
        q = deque([t]); t2o[t] = n_org
        while q:
            u = q.popleft()
            for v in np.nonzero(adj[u])[0]:
                if t2o[v] < 0:
                    t2o[v] = n_org; q.append(v)
        n_org += 1

    org_map = t2o[tis_map]
    return tis_map, n_tis, org_map, n_org, t2o


# Discover hierarchy once from 512 unlabeled training targets
torch.manual_seed(0); np.random.seed(0)
with torch.no_grad():
    go_u, gf_u = sample_goals(1, 512, override_prob=0.5)
    Y_unlab = target_img(go_u, gf_u)[0].cpu().numpy()

TIS_DISC, N_TIS, ORG_DISC, N_ORG, T2O_DISC = discover_hierarchy_cmi(Y_unlab)
ARI_TIS = ari(TIS_DISC, TIS_TRUE)
ARI_ORG = ari(ORG_DISC, ORG_TRUE)
print(f"Discovered hierarchy (512 unlabeled targets): {N_TIS} tissues (ARI {ARI_TIS:.2f}), {N_ORG} organs (ARI {ARI_ORG:.2f})", flush=True)

# Build discovered masks & position cues (purely from TIS_DISC and ORG_DISC!)
TMASK_D = F.one_hot(torch.tensor(TIS_DISC, device=DEV).flatten(), N_TIS).T.float()     # (N_TIS, 400)
OMASK_D = F.one_hot(torch.tensor(ORG_DISC, device=DEV).flatten(), N_ORG).T.float()     # (N_ORG, 400)
TMASK_2D = TMASK_D.reshape(N_TIS, H, W)
OMASK_2D = OMASK_D.reshape(N_ORG, H, W)
T2O_D = torch.tensor(T2O_DISC, device=DEV)

# Position cues purely from discovered masks: (dy, dx, edge) within tissue + (dy, dx) within organ = 5 channels
POS = torch.zeros(5, H, W, device=DEV)
for t in range(N_TIS):
    m = (TIS_DISC == t)
    cy, cx = ys[m].mean(), xs[m].mean()
    POS[0, m] = torch.tensor((ys[m] - cy) / 2.5, device=DEV, dtype=torch.float32)
    POS[1, m] = torch.tensor((xs[m] - cx) / 2.5, device=DEV, dtype=torch.float32)
    # Tissue border: any 4-neighbor in a different discovered tissue
    edge = np.zeros_like(m)
    edge[1:, :] |= m[1:, :] & (TIS_DISC[:-1, :] != t)
    edge[:-1, :] |= m[:-1, :] & (TIS_DISC[1:, :] != t)
    edge[:, 1:] |= m[:, 1:] & (TIS_DISC[:, :-1] != t)
    edge[:, :-1] |= m[:, :-1] & (TIS_DISC[:, 1:] != t)
    POS[2, m] = torch.tensor(edge[m].astype(np.float32), device=DEV)
for o in range(N_ORG):
    m = (ORG_DISC == o)
    cy, cx = ys[m].mean(), xs[m].mean()
    POS[3, m] = torch.tensor((ys[m] - cy) / 5.0, device=DEV, dtype=torch.float32)
    POS[4, m] = torch.tensor((xs[m] - cx) / 5.0, device=DEV, dtype=torch.float32)

# Tissue & organ centroid indices for 7x7 / 11x11 encoder windows (purely from discovered masks!)
TIS_CENT_IDX = torch.tensor([int(round(ys[TIS_DISC == t].mean())) * W + int(round(xs[TIS_DISC == t].mean())) for t in range(N_TIS)], device=DEV)
ORG_CENT_IDX = torch.tensor([int(round(ys[ORG_DISC == o].mean())) * W + int(round(xs[ORG_DISC == o].mean())) for o in range(N_ORG)], device=DEV)

PIN = 5 * C + V_ORG + V_FINE + 5 + 4  # 78


def init_net(seed):
    g = torch.Generator().manual_seed(seed)
    p = {
        "W1": torch.randn(M, HID, PIN, generator=g) / PIN ** 0.5, "b1": torch.zeros(M, HID),
        "W2": torch.zeros(M, C, HID), "b2": torch.zeros(M, C),
        # Organ encoder: reads 11x11 window around discovered organ centroid -> V_ORG codes
        "eo1": torch.randn(M, 64, 121, generator=g) / 11, "eo1b": torch.zeros(M, 64),
        "eo2": torch.randn(M, V_ORG, 64, generator=g) / 8, "eo2b": torch.zeros(M, V_ORG),
        # Fine encoder: reads 7x7 window around discovered tissue centroid + its organ's code -> V_FINE codes
        "ef1": torch.randn(M, 64, 49 + V_ORG, generator=g) / 7.5, "ef1b": torch.zeros(M, 64),
        "ef2": torch.randn(M, V_FINE, 64, generator=g) / 8, "ef2b": torch.zeros(M, V_FINE),
    }
    return {k: v.to(DEV).requires_grad_(True) for k, v in p.items()}


def encode_hier(p, tgt, tau=1.0, noise=True, return_soft=False):
    Mn, B = tgt.shape[:2]
    # Organ encoder (11x11 window around organ centroid)
    wo = F.unfold(F.pad(tgt.reshape(Mn * B, 1, H, W), (5, 5, 5, 5)), 11).reshape(Mn, B, 121, H * W)
    xo = wo.gather(3, ORG_CENT_IDX[None, None, None, :].expand(Mn, B, 121, N_ORG)).permute(0, 1, 3, 2)  # (M,B,N_ORG,121)
    ho = F.relu(torch.einsum("mboi,mji->mboj", xo, p["eo1"]) + p["eo1b"][:, None, None])
    lo = torch.einsum("mboj,mvj->mbov", ho, p["eo2"]) + p["eo2b"][:, None, None]
    if noise: lo = lo - torch.log(-torch.log(torch.rand_like(lo).clamp(1e-9, 1)))
    so = F.softmax(lo / tau, -1)
    co = so + (F.one_hot(so.argmax(-1), V_ORG).float() - so).detach()

    # Fine tissue encoder (7x7 window around tissue centroid + its organ's code)
    wf = F.unfold(F.pad(tgt.reshape(Mn * B, 1, H, W), (3, 3, 3, 3)), 7).reshape(Mn, B, 49, H * W)
    xf = wf.gather(3, TIS_CENT_IDX[None, None, None, :].expand(Mn, B, 49, N_TIS)).permute(0, 1, 3, 2)   # (M,B,N_TIS,49)
    co_for_t = co[:, :, T2O_D, :]                                                                        # (M,B,N_TIS,V_ORG)
    xf_in = torch.cat([xf, co_for_t.detach()], dim=-1)
    hf = F.relu(torch.einsum("mbti,mji->mbtj", xf_in, p["ef1"]) + p["ef1b"][:, None, None])
    lf = torch.einsum("mbtj,mvj->mbtv", hf, p["ef2"]) + p["ef2b"][:, None, None]
    if noise: lf = lf - torch.log(-torch.log(torch.rand_like(lf).clamp(1e-9, 1)))
    sf = F.softmax(lf / tau, -1)
    cf = sf + (F.one_hot(sf.argmax(-1), V_FINE).float() - sf).detach()
    return (co, cf, so, sf) if return_soft else (co, cf)


def field_from_codes(c_org, c_fine):
    Mn, B = c_org.shape[:2]
    uo = torch.einsum("mbov,ohw->mbvhw", c_org, OMASK_2D)
    cf_eff = c_fine.clone(); cf_eff[..., 0] = 0.0  # fine code 0 is architecturally a literal zero (no-op: follow organ)
    uf = torch.einsum("mbtv,thw->mbvhw", cf_eff, TMASK_2D)
    return torch.cat([uo, uf, POS.expand(Mn, B, 5, H, W)], dim=2)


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
    s = torch.zeros(Mn, B, C, H, W, device=DEV); u = field_from_codes(c_org, c_fine)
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


@torch.no_grad()
def val_loss(p):
    with torch.random.fork_rng(devices=[DEV] if DEV.type == "cuda" else []):
        torch.manual_seed(12345)
        go, gf = sample_goals(M, 32, override_prob=0.5); tgt = target_img(go, gf)
        co, cf = encode_hier(p, tgt, noise=False)
        s, _ = rollout(p, co, cf)
    return ((s[:, :, 0].float().clamp(0, 1) - tgt) ** 2).mean((1, 2, 3))


def train(p, iters, B=16):
    opt = torch.optim.Adam(p.values(), lr=3e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEV.type == "cuda" and not args.no_amp))
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(iters * 0.5), int(iters * 0.8)], 0.3)
    best_v = torch.full((M,), float("inf"), device=DEV)
    best_p = {k: v.detach().clone() for k, v in p.items()}
    t0 = time.time()
    for it in range(iters):
        # Mix 50% pure organ patterns (force fine code = 0 so organ code MUST carry organ pattern!)
        # and 50% mixed patterns (fine encoder active so fine codes learn surgical override!)
        go, gf = sample_goals(M, B, override_prob=0.5); tgt = target_img(go, gf)
        tau = max(0.5, 1.0 - it / iters)
        co, cf, so, sf = encode_hier(p, tgt, tau=tau, noise=True, return_soft=True)
        # Unsupervised sparsity on fine override: on half the batch (or soft penalty pushing fine -> code 0),
        # encourage fine code 0 ("follow organ") so organ codes do the heavy lifting!
        fine_zero = F.one_hot(torch.zeros(M, B, N_TIS, dtype=torch.long, device=DEV), V_FINE).float()
        is_pure = (torch.rand(M, B, device=DEV) < 0.50)
        cf_used = torch.where(is_pure[:, :, None, None], fine_zero, cf)

        s_clean, loss = rollout(p, co, cf_used, desired=tgt, dmg_prob=0.5, grad=True)
        # Balance organ codes over V_ORG=4, and balance ONLY the 4 override codes (1..4) so code 0 stays a pure no-op
        pbo = so.mean((1, 2))
        pbf_ov = sf[:, :, :, 1:].mean((1, 2))
        pbf_ov = pbf_ov / pbf_ov.sum(-1, keepdim=True).clamp(min=1e-8)
        bal = args.code_bal * ((pbo * (pbo.clamp(min=1e-8) * V_ORG).log()).sum(-1) +
                               0.5 * (pbf_ov * (pbf_ov.clamp(min=1e-8) * (V_FINE - 1)).log()).sum(-1)).sum()
        fine_cost = 0.0  # 50% pure-organ batches already train organ codes without suppressing fine overrides

        leak = 0.0
        if args.leak_cost > 0 and it % 2 == 0:
            if (it // 2) % 2 == 0:
                oidx = torch.randint(0, N_ORG, (M, B), device=DEV)
                po = F.one_hot(oidx, N_ORG).bool()
                rnd_o = F.one_hot((co.argmax(-1) + torch.randint(1, V_ORG, (M, B, N_ORG), device=DEV)) % V_ORG, V_ORG).float()
                co_p = torch.where(po[..., None], rnd_o, co.detach())
                s_p, _ = rollout(p, co_p, cf_used.detach(), grad=True)
                out_m = 1.0 - torch.einsum("mbo,ohw->mbhw", po.float(), OMASK_2D).clamp(max=1.0)
            else:
                sc = torch.rand(M, B, N_TIS, device=DEV)
                pt = torch.zeros(M, B, N_TIS, dtype=torch.bool, device=DEV)
                pt.scatter_(2, sc.topk(2, -1).indices, True)
                rnd_f = F.one_hot((cf_used.argmax(-1) + torch.randint(1, V_FINE, (M, B, N_TIS), device=DEV)) % V_FINE, V_FINE).float()
                cf_p = torch.where(pt[..., None], rnd_f, cf_used.detach())
                s_p, _ = rollout(p, co.detach(), cf_p, grad=True)
                out_m = 1.0 - torch.einsum("mbt,thw->mbhw", pt.float(), TMASK_2D).clamp(max=1.0)
            diff2 = ((s_p[:, :, 0].float() - s_clean[:, :, 0].detach().float()) ** 2) * out_m
            leak = args.leak_cost * (diff2.sum((-1, -2)) / out_m.sum((-1, -2)).clamp(min=1.0)).mean(1).sum()

        opt.zero_grad()
        scaler.scale(loss + bal + fine_cost + leak).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(p.values(), M)
        scaler.step(opt); scaler.update(); sched.step()
        if (it % 100 == 0 or it == iters - 1) and it > 0:
            v = val_loss(p); imp = v < best_v; best_v = torch.where(imp, v, best_v)
            for k_ in p: best_p[k_][imp] = p[k_].detach()[imp]
            if args.stop_err > 0 and best_v.max().item() < args.stop_err:
                print(f"  [h3] early stop at it {it}: max held-out {best_v.max().item():.4f} < {args.stop_err} ({time.time()-t0:.0f}s)", flush=True)
                break
        if it % 200 == 0 or it == iters - 1:
            print(f"  [h3] it {it:4d} recon/model {loss.item()/M:.4f} | held-out {[round(x, 4) for x in best_v.tolist()]} ({time.time()-t0:.0f}s)", flush=True)
    return best_p, best_v


@torch.no_grad()
def true_tis_errs(out, tgt):
    d = ((out.clamp(0, 1) - tgt) ** 2).flatten(-2)
    return d @ TMASK_TRUE.T / TMASK_TRUE.sum(1)  # (M, B, 16)


@torch.no_grad()
def disc_org_errs(out, tgt):
    d = ((out.clamp(0, 1) - tgt) ** 2).flatten(-2)
    return d @ OMASK_D.T / OMASK_D.sum(1)


@torch.no_grad()
def disc_tis_errs(out, tgt):
    d = ((out.clamp(0, 1) - tgt) ** 2).flatten(-2)
    return d @ TMASK_D.T / TMASK_D.sum(1)


@torch.no_grad()
def eval_h3(p):
    torch.manual_seed(77); np.random.seed(77)
    B = 32
    # Test 1: Pure organ-level retargeting (all 4 organs take random macro-patterns)
    go_t = torch.randint(0, 4, (M, B, N_ORG_TRUE), device=DEV)
    gf_0 = torch.zeros(M, B, N_TIS_TRUE, dtype=torch.long, device=DEV)
    tgt_org = target_img(go_t, gf_0)

    # 1a. Coarse-then-fine search over DISCOVERED organ codes (fine held at 0)
    co_best = torch.zeros(M, B, N_ORG, dtype=torch.long, device=DEV)
    cf_zero = torch.zeros(M, B, N_TIS, dtype=torch.long, device=DEV)
    trials_hier = 0
    for o in range(N_ORG):
        best_e = torch.full((M, B), float("inf"), device=DEV)
        for v in range(V_ORG):
            cand = co_best.clone(); cand[:, :, o] = v
            s, _ = rollout(p, F.one_hot(cand, V_ORG).float(), F.one_hot(cf_zero, V_FINE).float())
            trials_hier += 1
            e = disc_org_errs(s[:, :, 0].float(), tgt_org)[:, :, o]
            better = e < best_e
            best_e = torch.where(better, e, best_e)
            co_best[:, :, o] = torch.where(better, torch.full_like(co_best[:, :, o], v), co_best[:, :, o])
    s_hier, _ = rollout(p, F.one_hot(co_best, V_ORG).float(), F.one_hot(cf_zero, V_FINE).float())
    acc_hier = (true_tis_errs(s_hier[:, :, 0].float(), tgt_org).max(-1).values < COMMIT).float().mean(1)

    # 1b. Flat search over all discovered tissue codes (organ fixed to 0)
    co_zero = torch.zeros(M, B, N_ORG, dtype=torch.long, device=DEV)
    cf_flat = torch.zeros(M, B, N_TIS, dtype=torch.long, device=DEV)
    trials_flat = 0
    for t_i in range(N_TIS):
        best_e = torch.full((M, B), float("inf"), device=DEV)
        for v in range(1, V_FINE):
            cand = cf_flat.clone(); cand[:, :, t_i] = v
            s, _ = rollout(p, F.one_hot(co_zero, V_ORG).float(), F.one_hot(cand, V_FINE).float())
            trials_flat += 1
            e = disc_tis_errs(s[:, :, 0].float(), tgt_org)[:, :, t_i]
            better = e < best_e
            best_e = torch.where(better, e, best_e)
            cf_flat[:, :, t_i] = torch.where(better, torch.full_like(cf_flat[:, :, t_i], v), cf_flat[:, :, t_i])
    s_flat, _ = rollout(p, F.one_hot(co_zero, V_ORG).float(), F.one_hot(cf_flat, V_FINE).float())
    acc_flat = (true_tis_errs(s_flat[:, :, 0].float(), tgt_org).max(-1).values < COMMIT).float().mean(1)

    # Test 2: Single-tissue surgical override on discovered fine codes (find which discovered tissue has max error, search its 5 codes)
    t_target_true = torch.randint(0, N_TIS_TRUE, (M, B), device=DEV)
    base_mot = motifs_from_goals(go_t, gf_0)
    cur_mot = base_mot.gather(2, t_target_true[:, :, None]).squeeze(-1)
    new_mot = (cur_mot + torch.randint(1, 4, (M, B), device=DEV)) % 4
    gf_ov = gf_0.clone(); gf_ov.scatter_(2, t_target_true[:, :, None], (new_mot + 1)[:, :, None])
    tgt_ov = target_img(go_t, gf_ov)

    # Unsupervised: detect which discovered tissue has highest error against tgt_ov, then search its V_FINE codes
    init_err_d = disc_tis_errs(s_hier[:, :, 0].float(), tgt_ov)  # (M, B, N_TIS)
    t_disc_pick = init_err_d.argmax(-1)                         # (M, B)
    cf_ov = torch.zeros(M, B, N_TIS, dtype=torch.long, device=DEV)
    best_e = torch.full((M, B), float("inf"), device=DEV)
    best_v = torch.zeros(M, B, dtype=torch.long, device=DEV)
    for v in range(V_FINE):
        cand = cf_ov.clone()
        cand.scatter_(2, t_disc_pick[:, :, None], torch.full((M, B, 1), v, device=DEV))
        s, _ = rollout(p, F.one_hot(co_best, V_ORG).float(), F.one_hot(cand, V_FINE).float())
        e = disc_tis_errs(s[:, :, 0].float(), tgt_ov).gather(2, t_disc_pick[:, :, None]).squeeze(-1)
        better = e < best_e
        best_e = torch.where(better, e, best_e)
        best_v = torch.where(better, torch.full_like(best_v, v), best_v)
    cf_ov.scatter_(2, t_disc_pick[:, :, None], best_v[:, :, None])
    s_ov, _ = rollout(p, F.one_hot(co_best, V_ORG).float(), F.one_hot(cf_ov, V_FINE).float())
    te_ov = true_tis_errs(s_ov[:, :, 0].float(), tgt_ov)
    ov_target_ok = (te_ov.gather(2, t_target_true[:, :, None]).squeeze(-1) < COMMIT).float().mean(1)
    t_org_true = T2O_T[t_target_true]
    is_sib = (T2O_T[None, None, :] == t_org_true[:, :, None]) & (torch.arange(N_TIS_TRUE, device=DEV)[None, None, :] != t_target_true[:, :, None])
    sib_err_rate = (((te_ov >= COMMIT).float() * is_sib.float()).sum(-1) / is_sib.float().sum(-1)).mean(1)

    return acc_hier, trials_hier, acc_flat, trials_flat, ov_target_ok, sib_err_rate


if __name__ == "__main__":
    T0 = time.time(); os.makedirs(args.out, exist_ok=True)
    p, best_v = train(init_net(1), args.iters)
    acc_h, tr_h, acc_f, tr_f, ov_ok, sib_err = eval_h3(p)
    p1 = (100 * acc_h.mean() >= 90) and (tr_h <= tr_f / 3)
    p2 = (100 * ov_ok.mean() >= 90) and (100 * sib_err.mean() <= 1.0)
    L = [
        f"# H-3 (T-22): Discovered 2-level hierarchy ({M} seeds, {DEV})", "",
        f"- Unsupervised 2-level discovery (512 unlabeled targets): **{N_TIS} tissues (ARI {ARI_TIS:.2f})**, **{N_ORG} organs (ARI {ARI_ORG:.2f})**",
        f"- Held-out error per seed: {[round(x, 4) for x in best_v.tolist()]}",
        f"- Organ-level retargeting (coarse-then-fine, discovered): **{100*acc_h.mean():.1f}%** per seed {[round(100*float(x)) for x in acc_h]} in **{tr_h} trial runs**",
        f"- Organ-level retargeting (flat discovered tissues): **{100*acc_f.mean():.1f}%** per seed {[round(100*float(x)) for x in acc_f]} in **{tr_f} trial runs**",
        f"- Single-tissue surgical override (discovered): **{100*ov_ok.mean():.1f}%** target accuracy, **{100*sib_err.mean():.2f}%** sibling error rate",
        f"- H3-P1 (>=90% in <=1/3 flat trials): **{'PASS' if p1 else 'FAIL'}** ({100*acc_h.mean():.1f}%, {tr_h} vs {tr_f} trials)",
        f"- H3-P2 (>=90% override, <=1% sibling error): **{'PASS' if p2 else 'FAIL'}** ({100*ov_ok.mean():.1f}%, {100*sib_err.mean():.2f}% sibling error)",
        f"- Total time {time.time() - T0:.0f}s",
    ]
    print("\n".join(L), flush=True)
    open(f"{args.out}/summary.md", "w").write("\n".join(L) + "\n")
