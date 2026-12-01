"""
S-3 Composed / Nested Skills v3 (T-24): Unifies Track A (2-level hierarchy) and Track B (unsupervised steerable
modules in a standard 2-layer Transformer with a single shared vocabulary LM head), with fair full-model baselines
(addressing T-6 fresh-eyes review Findings 1, 5, and 6).

World: 2 composite domains ("organs") x 4 sub-skills ("tissues") = 8 sub-skills total.
Sequence: [TASK_TOK, t0, t1, t2, t3, t4, t5, t6, t7] -> next token y in {0..3} (shared 4-token vocab).
  - Domain 0 (sub-skills 0..3): modular arithmetic on tokens (t0..t3)
  - Domain 1 (sub-skills 4..7): modular arithmetic on tokens (t4..t7)
  - Each sub-skill k has 4 rules: (a+b)%4, (a-b)%4, (c+d)%4, (c-d)%4 on its local 4-token block.

Unsupervised 2-level discovery (zero labels at either level, no fixed K_fine or K_coarse):
  - Level 1 (Coarse): un-centered spectral eigengap clustering on multi-class per-position input-embedding
    Jacobian norms across 768 unlabeled sequences -> discovers K_coarse domains.
  - Level 2 (Fine): centered spectral eigengap clustering inside each discovered coarse domain
    -> discovers K_fine sub-skills + fits frozen unsupervised router on Phase-1 residual features.

2-level goal panel multiplexor (zero-noop fine code 0):
  - u_eff[m] = u_fine[m, 0] * u_coarse[g(m)] + u_fine[m, 1..4].
  - Sinkhorn-balanced clean-softmax encoder training prevents 3-of-4 codebook collapse.
  - Symmetric cyclic adjacent-pair relation bank across all 8 tokens (no hardcoded domain blocks).

Fair baselines on Test 2 (exact same net2 checkpoint & 16 examples, no replay):
  - Full fine-tuning (all weights)
  - Full-model LoRA (rank 2 on attn1 in/out, ff1 in/out, attn2 in/out, ff2 in/out)
  - 2-site Activation steering (before Blocks 1 & 2, unrouted)
  - 2-site Router-gated Activation steering (before Blocks 1 & 2, gated by the same discovered router)
"""
import argparse, copy, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=4)
ap.add_argument("--steps1", type=int, default=1400)
ap.add_argument("--steps2", type=int, default=2000)
ap.add_argument("--edit-examples", type=int, default=16)
ap.add_argument("--edit-steps", type=int, default=150)
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
if args.quick:
    args.seeds, args.steps1, args.steps2, args.edit_steps = 1, 200, 120, 20

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_DOMAINS, SUB_PER_DOM = 2, 4
N_TASKS = N_DOMAINS * SUB_PER_DOM  # 8 sub-skills
N_RULES, VOCAB_VAL = 4, 4
VOCAB_IN = VOCAB_VAL + N_TASKS  # 0..3 values, 4..11 task tokens
SEQ_LEN, D_MODEL, N_HEAD, D_FF = 9, 64, 4, 256


def apply_sub_rule(toks, task_id, rule_id):
    dom = task_id // SUB_PER_DOM
    off = dom * 4
    k = task_id % SUB_PER_DOM
    a = toks[:, off + (k % 4)]
    b = toks[:, off + ((k + 1) % 4)]
    c = toks[:, off + ((k + 2) % 4)]
    d = toks[:, off + ((k + 3) % 4)]
    if rule_id == 0: return (a + b) % VOCAB_VAL
    if rule_id == 1: return (a - b) % VOCAB_VAL
    if rule_id == 2: return (c + d) % VOCAB_VAL
    if rule_id == 3: return (c - d) % VOCAB_VAL
    raise ValueError(rule_id)


def make_batch(B, rules, rng, task_ids=None):
    toks = torch.from_numpy(rng.integers(0, VOCAB_VAL, size=(B, 8))).to(DEV)
    if task_ids is None:
        t = rng.integers(0, N_TASKS, size=B)
    elif isinstance(task_ids, int):
        t = np.full(B, task_ids, dtype=int)
    else:
        t = rng.choice(task_ids, size=B)
    task_tok = torch.as_tensor(t + VOCAB_VAL, device=DEV, dtype=torch.long)[:, None]
    seq = torch.cat([task_tok, toks], dim=1)  # (B, 9)
    y = torch.zeros(B, dtype=torch.long, device=DEV)
    for k in range(N_TASKS):
        m = (t == k)
        if m.any():
            y[m] = apply_sub_rule(toks[m], k, int(rules[k]))
    return seq, y, t


def ari(a, b):
    n = len(a)
    ca, cb = np.unique(a, return_inverse=True)[1], np.unique(b, return_inverse=True)[1]
    M = np.zeros((ca.max() + 1, cb.max() + 1), dtype=np.int64)
    np.add.at(M, (ca, cb), 1)
    comb2 = lambda x: x * (x - 1) / 2.0
    s_ij, s_i, s_j, tot = comb2(M).sum(), comb2(M.sum(1)).sum(), comb2(M.sum(0)).sum(), comb2(n)
    exp = s_i * s_j / max(tot, 1.0)
    return float((s_ij - exp) / max(0.5 * (s_i + s_j) - exp, 1e-12))


def spectral_eigengap(X, kmin=2, kmax=6, power=4, center=True):
    if center:
        X = X - X.mean(0, keepdims=True)
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    A = np.maximum(0.0, Xn @ Xn.T) ** power
    np.fill_diagonal(A, 0.0)
    d = A.sum(1)
    inv_s = np.where(d > 0, 1.0 / np.sqrt(np.maximum(d, 1e-12)), 0.0)
    L = np.eye(len(Xn)) - (inv_s[:, None] * A * inv_s[None, :])
    vals, vecs = np.linalg.eigh(L)
    kmax_eff = min(kmax, len(Xn) - 1)
    gaps = np.diff(vals[:kmax_eff + 1])
    K_est = int(np.argmax(gaps[kmin - 1:kmax_eff]) + kmin)
    U = vecs[:, :K_est]
    U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-8)
    cents = [U[0]]
    for _ in range(1, K_est):
        cents.append(U[int(np.argmax(np.min([((U - c) ** 2).sum(1) for c in cents], axis=0)))])
    cents = np.array(cents)
    for _ in range(30):
        lab = np.argmin(((U[:, None, :] - cents[None, :, :]) ** 2).sum(-1), axis=1)
        for c in range(K_est):
            if (lab == c).any():
                cents[c] = U[lab == c].mean(0)
    return K_est, lab


def sinkhorn(logits_mat, tau=0.5, iters=4):
    """Differentiable Sinkhorn-Knopp normalization on (K_coarse, N_RULES, N_RULES) -> doubly stochastic."""
    log_p = logits_mat / tau
    for _ in range(iters):
        log_p = log_p - torch.logsumexp(log_p, dim=-1, keepdim=True)
        log_p = log_p - torch.logsumexp(log_p, dim=-2, keepdim=True)
    return log_p.exp()


def mha_with_lora(mha, x, lora_in=None, lora_out=None):
    """Exact multi-head self-attention supporting optional rank-r LoRA on QKV in_proj and out_proj."""
    w_in = mha.in_proj_weight
    if lora_in is not None:
        w_in = w_in + (lora_in[0] @ lora_in[1]).T  # (3*D, D)
    w_out = mha.out_proj.weight
    if lora_out is not None:
        w_out = w_out + (lora_out[0] @ lora_out[1]).T  # (D, D)
    qkv = F.linear(x, w_in, mha.in_proj_bias)
    B, L, _ = x.shape
    dh = D_MODEL // N_HEAD
    q, k, v = qkv.chunk(3, dim=-1)
    q = q.view(B, L, N_HEAD, dh).transpose(1, 2)
    k = k.view(B, L, N_HEAD, dh).transpose(1, 2)
    v = v.view(B, L, N_HEAD, dh).transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v)
    out = out.transpose(1, 2).contiguous().view(B, L, D_MODEL)
    return F.linear(out, w_out, mha.out_proj.bias)


class HierTransformer(nn.Module):
    def __init__(self, k_fine=0):
        super().__init__()
        self.tok_emb = nn.Embedding(VOCAB_IN, D_MODEL)
        self.pos_emb = nn.Embedding(SEQ_LEN, D_MODEL)
        self.ln1a = nn.LayerNorm(D_MODEL); self.attn1 = nn.MultiheadAttention(D_MODEL, N_HEAD, batch_first=True)
        self.ln1b = nn.LayerNorm(D_MODEL); self.ff1_in = nn.Linear(D_MODEL, D_FF); self.ff1_out = nn.Linear(D_FF, D_MODEL)
        self.ln2a = nn.LayerNorm(D_MODEL); self.attn2 = nn.MultiheadAttention(D_MODEL, N_HEAD, batch_first=True)
        self.ln2b = nn.LayerNorm(D_MODEL); self.ff2_in = nn.Linear(D_MODEL, D_FF); self.ff2_out = nn.Linear(D_FF, D_MODEL)
        self.ln_f = nn.LayerNorm(D_MODEL)
        self.lm_head = nn.Linear(D_MODEL, VOCAB_VAL)
        self.k_fine = k_fine
        if k_fine > 0:
            self.mod_c1 = nn.Parameter(torch.randn(k_fine, N_RULES, D_MODEL) * 0.1)
            self.mod_c2 = nn.Parameter(torch.randn(k_fine, N_RULES, D_MODEL) * 0.1)

    def _code_vecs(self, u_coarse, u_fine, rp_fine, f2c):
        uc_m = torch.einsum("mg,bgr->bmr", f2c, u_coarse)
        u_eff = u_fine[:, :, 0:1] * uc_m + u_fine[:, :, 1:]
        v1 = torch.einsum("bm,bmr,mrd->bd", rp_fine, u_eff, self.mod_c1)
        v2 = torch.einsum("bm,bmr,mrd->bd", rp_fine, u_eff, self.mod_c2)
        return v1, v2

    def forward_from_emb(self, x, u_coarse=None, u_fine=None, rp_fine=None, f2c=None, steer=None, steer_gate=None, lora=None, return_h=False):
        v1 = v2 = None
        if u_coarse is not None and rp_fine is not None:
            v1, v2 = self._code_vecs(u_coarse, u_fine, rp_fine, f2c)
            x = x + v1[:, None, :]
        if steer is not None:
            s1 = steer[0] if steer_gate is None else (steer_gate[:, None] * steer[0])
            x = x + s1[:, None, :]
        xn = self.ln1a(x)
        x = x + mha_with_lora(self.attn1, xn,
                              lora["a1_in"] if lora is not None else None,
                              lora["a1_out"] if lora is not None else None)
        h1_in = self.ln1b(x)
        ff1_pre = self.ff1_in(h1_in)
        if lora is not None: ff1_pre = ff1_pre + (h1_in @ lora["f1_in"][0]) @ lora["f1_in"][1]
        ff1_h = F.gelu(ff1_pre)
        ff1_out = self.ff1_out(ff1_h)
        if lora is not None: ff1_out = ff1_out + (ff1_h @ lora["f1_out"][0]) @ lora["f1_out"][1]
        x = x + ff1_out

        if v2 is not None:
            x = x + v2[:, None, :]
        if steer is not None:
            s2 = steer[1] if steer_gate is None else (steer_gate[:, None] * steer[1])
            x = x + s2[:, None, :]
        xn2 = self.ln2a(x)
        x = x + mha_with_lora(self.attn2, xn2,
                              lora["a2_in"] if lora is not None else None,
                              lora["a2_out"] if lora is not None else None)
        h_in = self.ln2b(x)
        ff2_pre = self.ff2_in(h_in)
        if lora is not None: ff2_pre = ff2_pre + (h_in @ lora["f2_in"][0]) @ lora["f2_in"][1]
        ff2_h = F.relu(ff2_pre)
        ff2_out = self.ff2_out(ff2_h)
        if lora is not None: ff2_out = ff2_out + (ff2_h @ lora["f2_out"][0]) @ lora["f2_out"][1]
        x = x + ff2_out
        logits = self.lm_head(self.ln_f(x[:, -1, :]))
        return (logits, h_in) if return_h else logits

    def forward(self, seq, u_coarse=None, u_fine=None, rp_fine=None, f2c=None, steer=None, steer_gate=None, lora=None, return_h=False):
        pos = torch.arange(SEQ_LEN, device=DEV)[None, :]
        x = self.tok_emb(seq) + self.pos_emb(pos)
        return self.forward_from_emb(x, u_coarse, u_fine, rp_fine, f2c, steer, steer_gate, lora, return_h)


def make_full_lora(r=2):
    """Rank-r LoRA on ALL 8 linear projections across Blocks 1 & 2 (attn1, ff1, attn2, ff2)."""
    def pair(din, dout):
        return (
            (torch.randn(din, r, device=DEV) * 0.1).requires_grad_(True),
            torch.zeros(r, dout, device=DEV, requires_grad=True),
        )
    return {
        "a1_in": pair(D_MODEL, 3 * D_MODEL), "a1_out": pair(D_MODEL, D_MODEL),
        "f1_in": pair(D_MODEL, D_FF),        "f1_out": pair(D_FF, D_MODEL),
        "a2_in": pair(D_MODEL, 3 * D_MODEL), "a2_out": pair(D_MODEL, D_MODEL),
        "f2_in": pair(D_MODEL, D_FF),        "f2_out": pair(D_FF, D_MODEL),
    }


def discover_hierarchy(net1, rng):
    """Unsupervised top-down 2-level discovery: coarse domains then fine sub-skills (zero labels at either level)."""
    seq, y, t_true = make_batch(768, np.zeros(N_TASKS, dtype=int), rng)
    pos = torch.arange(SEQ_LEN, device=DEV)[None, :]
    x_emb = (net1.tok_emb(seq) + net1.pos_emb(pos)).detach().requires_grad_(True)
    logits, h_in = net1.forward_from_emb(x_emb, return_h=True)
    p1_acc = (logits.argmax(-1) == y).float().mean().item()
    S_acc = np.zeros((len(seq), SEQ_LEN), dtype=np.float64)
    for c in range(VOCAB_VAL):
        if x_emb.grad is not None: x_emb.grad.zero_()
        logits[:, c].sum().backward(retain_graph=(c < VOCAB_VAL - 1))
        S_acc += x_emb.grad.detach().pow(2).sum(-1).cpu().numpy()
    S_tok = np.sqrt(S_acc[:, 1:])
    S_tok = S_tok / np.maximum(S_tok.sum(1, keepdims=True), 1e-8)

    K_coarse, coarse_lab = spectral_eigengap(S_tok, kmin=2, kmax=6, power=2, center=False)
    coarse_ari = ari(coarse_lab, t_true // SUB_PER_DOM)

    fine_lab = np.zeros(len(S_tok), dtype=int)
    f2c_list = []
    offset = 0
    for g in range(K_coarse):
        idx = np.nonzero(coarse_lab == g)[0]
        kg, sub_l = spectral_eigengap(S_tok[idx], kmin=2, kmax=6, power=4, center=True)
        fine_lab[idx] = offset + sub_l
        f2c_list.extend([g] * kg)
        offset += kg
    K_fine = offset
    f2c_idx = np.array(f2c_list, dtype=int)
    fine_ari = ari(fine_lab, t_true)

    f2c = torch.zeros(K_fine, K_coarse, device=DEV)
    for m in range(K_fine):
        f2c[m, f2c_idx[m]] = 1.0
    r_feat = torch.cat([h_in[:, 0, :], h_in.mean(dim=1)], dim=-1).detach()
    pseudo_lab = torch.as_tensor(fine_lab, dtype=torch.long, device=DEV)
    return K_fine, K_coarse, f2c, f2c_idx, r_feat, pseudo_lab, p1_acc, fine_ari, coarse_ari


def run_seed(seed):
    t_s = time.time()
    torch.manual_seed(seed); np.random.seed(seed); rng = np.random.default_rng(seed)
    base_rules = np.zeros(N_TASKS, dtype=int)

    # Phase 1: plain 2-layer transformer on base rules (early-stop once >= 99.5%)
    net1 = HierTransformer(0).to(DEV)
    opt1 = torch.optim.Adam(net1.parameters(), lr=3e-3)
    for step1 in range(args.steps1):
        seq, y, _ = make_batch(256, base_rules, rng)
        loss = F.cross_entropy(net1(seq), y)
        opt1.zero_grad(); loss.backward(); opt1.step()
        if (step1 + 1) % 200 == 0:
            with torch.no_grad():
                sv, yv, _ = make_batch(512, base_rules, rng)
                if (net1(sv).argmax(-1) == yv).float().mean().item() >= 0.995:
                    break

    K_fine, K_coarse, f2c, f2c_idx, r_feat, pseudo_lab, p1_acc, fine_ari, coarse_ari = discover_hierarchy(net1, rng)

    for p in net1.parameters():
        p.requires_grad_(False)
    router = nn.Sequential(nn.Linear(D_MODEL * 2, 64), nn.ReLU(), nn.Linear(64, K_fine)).to(DEV)
    opt_r = torch.optim.Adam(router.parameters(), lr=1e-2)
    for _ in range(180):
        l_r = F.cross_entropy(router(r_feat), pseudo_lab)
        opt_r.zero_grad(); l_r.backward(); opt_r.step()
    for p in router.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def get_route(seq):
        _, hi = net1(seq, return_h=True)
        return F.softmax(router(torch.cat([hi[:, 0, :], hi.mean(dim=1)], dim=-1)), dim=-1)

    @torch.no_grad()
    def eval_acc(net, rules, uc, uf, steer=None, steer_mod=None, lora=None, eval_seed=999):
        erng = np.random.default_rng(eval_seed)
        accs = np.zeros(N_TASKS)
        for k in range(N_TASKS):
            seq, y, _ = make_batch(128, rules, erng, task_ids=k)
            rp = get_route(seq)
            sg = rp[:, steer_mod].sum(dim=-1) if steer_mod is not None else None
            logits = net(seq, uc[None].expand(128, -1, -1), uf[None].expand(128, -1, -1), rp, f2c,
                         steer=steer, steer_gate=sg, lora=lora)
            accs[k] = (logits.argmax(-1) == y).float().mean().item()
        return accs

    # Phase 2: 2-level multiplexor transformer + Sinkhorn-balanced local per-domain encoder (zero task IDs)
    net2 = HierTransformer(K_fine).to(DEV)
    dom_members = [[m for m in range(K_fine) if f2c_idx[m] == g] for g in range(K_coarse)]
    enc_c = nn.ModuleList([
        nn.Sequential(nn.Linear(len(dom_members[g]) * 16, 64), nn.ReLU(), nn.Linear(64, N_RULES))
        for g in range(K_coarse)
    ]).to(DEV)

    def rel_matrix(seq, y):
        # Symmetric cyclic adjacent pairs across all 8 tokens (zero hardcoded domain blocks)
        toks = seq[:, 1:]
        cols = []
        for j in range(8):
            a, b = toks[:, j], toks[:, (j + 1) % 8]
            cols.append(((a + b) % VOCAB_VAL == y))
            cols.append(((a - b) % VOCAB_VAL == y))
        return torch.stack(cols, dim=1).float()  # (B, 16)

    def encode_coarse(seq, y, rp_fine):
        rels = rel_matrix(seq, y)
        sigs_f = (rp_fine.T @ rels) / rp_fine.sum(0, keepdim=True).T.clamp(min=1e-6)
        return torch.stack([enc_c[g](sigs_f[dom_members[g]].flatten()) for g in range(K_coarse)], dim=0)

    opt2 = torch.optim.Adam([
        {"params": net2.parameters(), "lr": 3e-3},
        {"params": enc_c.parameters(), "lr": 1e-2},
    ])
    sched2 = torch.optim.lr_scheduler.MultiStepLR(opt2, [int(args.steps2 * 0.7), int(args.steps2 * 0.88)], 0.3)

    zero_fine = torch.zeros(K_fine, N_RULES + 1, device=DEV)
    zero_fine[:, 0] = 1.0

    for step in range(args.steps2):
        frac = step / max(args.steps2 - 1, 1)
        tau = max(0.35, 1.0 - 0.65 * frac)
        perms_c = [rng.permutation(N_RULES) for _ in range(N_DOMAINS)]
        batches, lc_list = [], []
        for bi in range(N_RULES):
            dom_rules = [int(perms_c[d][bi]) for d in range(N_DOMAINS)]
            r_tuple = np.array([dom_rules[k // SUB_PER_DOM] for k in range(N_TASKS)], dtype=int)
            seq, y, _ = make_batch(192, r_tuple, rng)
            rp = get_route(seq)
            lc = encode_coarse(seq, y, rp)  # (K_coarse, 4)
            batches.append((seq, y, rp))
            lc_list.append(lc)

        # Stack across the 4 balanced batches -> (K_coarse, 4_batches, 4_codes)
        L_mat = torch.stack(lc_list, dim=1)
        # First 45% of training: Sinkhorn doubly-stochastic assignment prevents any 3-of-4 collapse;
        # then plain softmax + KL/entropy locks enc_c into an exact 4-way bijection!
        if frac < 0.45:
            S_mat = sinkhorn(L_mat, tau=tau, iters=4)
        else:
            S_mat = F.softmax(L_mat / tau, dim=-1)

        loss = 0.0
        for bi in range(N_RULES):
            seq, y, rp = batches[bi]
            sc = S_mat[:, bi, :]  # (K_coarse, 4)
            hc = sc + (F.one_hot(sc.argmax(-1), N_RULES).float() - sc).detach()
            logits = net2(seq, hc[None].expand(192, -1, -1), zero_fine[None].expand(192, -1, -1), rp, f2c)
            loss = loss + F.cross_entropy(logits, y) / N_RULES

        p_clean = F.softmax(L_mat, dim=-1)  # (K_coarse, 4, 4)
        pbar = p_clean.mean(dim=1)          # (K_coarse, 4)
        cond_ent = -(p_clean * p_clean.clamp(min=1e-8).log()).sum(-1).mean()
        bal = 2.0 * (pbar * (pbar.clamp(min=1e-8) * N_RULES).log()).sum(-1).mean() + 0.2 * cond_ent
        tot = loss + bal
        opt2.zero_grad(); tot.backward(); opt2.step(); sched2.step()

    seq_ref, y_ref, _ = make_batch(384, base_rules, rng)
    with torch.no_grad():
        base_uc = F.one_hot(encode_coarse(seq_ref, y_ref, get_route(seq_ref)).argmax(-1), N_RULES).float()
    base_uf = zero_fine.clone()
    base_acc = eval_acc(net2, base_rules, base_uc, base_uf)

    # --- TEST 1 (S3-P1): Coarse domain retargeting (Domain 0 -> rule 2, Domain 1 untouched) ---
    dom_new_rules = np.array([2, 2, 2, 2, 0, 0, 0, 0])
    seq_dom, y_dom, _ = make_batch(args.edit_examples, dom_new_rules, rng, task_ids=[0, 1, 2, 3])
    rp_dom = get_route(seq_dom)
    rp_dom_c = (rp_dom @ f2c).mean(0).cpu().numpy()
    active_g = [g for g in range(K_coarse) if rp_dom_c[g] >= 0.25 * max(rp_dom_c.max(), 1e-12)] or [int(np.argmax(rp_dom_c))]
    best_uc = base_uc.clone()
    trials_coarse = 0
    with torch.no_grad():
        best_l = F.cross_entropy(net2(seq_dom, best_uc[None].expand(args.edit_examples, -1, -1), base_uf[None].expand(args.edit_examples, -1, -1), rp_dom, f2c), y_dom).item()
        for g in active_g:
            cur = best_uc[g].clone()
            for cid in range(N_RULES):
                trials_coarse += 1
                cand = best_uc.clone(); cand[g] = F.one_hot(torch.tensor(cid, device=DEV), N_RULES).float()
                l = F.cross_entropy(net2(seq_dom, cand[None].expand(args.edit_examples, -1, -1), base_uf[None].expand(args.edit_examples, -1, -1), rp_dom, f2c), y_dom).item()
                if l < best_l - 1e-6: best_l, cur = l, cand[g].clone()
            best_uc[g] = cur
    acc_dom = eval_acc(net2, dom_new_rules, best_uc, base_uf)
    attr_dom_f = rp_dom.mean(0).cpu().numpy()
    active_m_dom = [m for m in range(K_fine) if attr_dom_f[m] >= 0.25 * max(attr_dom_f.max(), 1e-12)] or [int(np.argmax(attr_dom_f))]
    flat_trials = len(active_m_dom) * N_RULES  # apples-to-apples router-gated flat trials

    # --- TEST 2 (S3-P2): Single-sub-skill surgical override (ONLY sub-skill 0 -> rule 2; 7 others untouched) ---
    ov_rules = np.array([2, 0, 0, 0, 0, 0, 0, 0])
    seq_ed, y_ed, _ = make_batch(args.edit_examples, ov_rules, rng, task_ids=0)
    rp_ed = get_route(seq_ed)
    attr_m = rp_ed.mean(0).cpu().numpy()
    active_m = [m for m in range(K_fine) if attr_m[m] >= 0.25 * max(attr_m.max(), 1e-12)] or [int(np.argmax(attr_m))]
    best_uf = base_uf.clone()
    with torch.no_grad():
        best_l = F.cross_entropy(net2(seq_ed, base_uc[None].expand(args.edit_examples, -1, -1), best_uf[None].expand(args.edit_examples, -1, -1), rp_ed, f2c), y_ed).item()
        for m in active_m:
            cur = best_uf[m].clone()
            for cid in range(N_RULES + 1):
                cand = best_uf.clone(); cand[m] = F.one_hot(torch.tensor(cid, device=DEV), N_RULES + 1).float()
                l = F.cross_entropy(net2(seq_ed, base_uc[None].expand(args.edit_examples, -1, -1), cand[None].expand(args.edit_examples, -1, -1), rp_ed, f2c), y_ed).item()
                if l < best_l - 1e-6: best_l, cur = l, cand[m].clone()
            best_uf[m] = cur
    acc_ours = eval_acc(net2, ov_rules, base_uc, best_uf)

    # 2. Full fine-tuning
    net_ft = copy.deepcopy(net2)
    opt_ft = torch.optim.Adam(net_ft.parameters(), lr=2e-3)
    for _ in range(args.edit_steps):
        l = F.cross_entropy(net_ft(seq_ed, base_uc[None].expand(args.edit_examples, -1, -1), base_uf[None].expand(args.edit_examples, -1, -1), rp_ed, f2c), y_ed)
        opt_ft.zero_grad(); l.backward(); opt_ft.step()
    acc_ft = eval_acc(net_ft, ov_rules, base_uc, base_uf)

    # 3. Full-model LoRA (rank 2 on ALL 8 projections: attn1, ff1, attn2, ff2)
    lora = make_full_lora(r=2)
    lora_params = [p for pair in lora.values() for p in pair]
    opt_l = torch.optim.Adam(lora_params, lr=1e-2)
    for _ in range(args.edit_steps):
        l = F.cross_entropy(net2(seq_ed, base_uc[None].expand(args.edit_examples, -1, -1), base_uf[None].expand(args.edit_examples, -1, -1), rp_ed, f2c, lora=lora), y_ed)
        opt_l.zero_grad(); l.backward(); opt_l.step()
    acc_lora = eval_acc(net2, ov_rules, base_uc, base_uf, lora=lora)

    # 4. 2-site Activation steering (unrouted, before Blocks 1 & 2)
    st_u = [torch.zeros(1, D_MODEL, device=DEV, requires_grad=True), torch.zeros(1, D_MODEL, device=DEV, requires_grad=True)]
    opt_su = torch.optim.Adam(st_u, lr=5e-2)
    for _ in range(args.edit_steps):
        l = F.cross_entropy(net2(seq_ed, base_uc[None].expand(args.edit_examples, -1, -1), base_uf[None].expand(args.edit_examples, -1, -1), rp_ed, f2c, steer=st_u), y_ed)
        opt_su.zero_grad(); l.backward(); opt_su.step()
    acc_steer_u = eval_acc(net2, ov_rules, base_uc, base_uf, steer=st_u)

    # 5. 2-site Router-gated Activation steering (same discovered router, separates routing from discrete code search)
    st_g = [torch.zeros(1, D_MODEL, device=DEV, requires_grad=True), torch.zeros(1, D_MODEL, device=DEV, requires_grad=True)]
    opt_sg = torch.optim.Adam(st_g, lr=5e-2)
    sg_ed = rp_ed[:, active_m].sum(dim=-1)
    for _ in range(args.edit_steps):
        l = F.cross_entropy(net2(seq_ed, base_uc[None].expand(args.edit_examples, -1, -1), base_uf[None].expand(args.edit_examples, -1, -1), rp_ed, f2c, steer=st_g, steer_gate=sg_ed), y_ed)
        opt_sg.zero_grad(); l.backward(); opt_sg.step()
    acc_steer_g = eval_acc(net2, ov_rules, base_uc, base_uf, steer=st_g, steer_mod=active_m)

    dom_drop = 100 * (base_acc[4:].mean() - acc_dom[4:].mean())
    print(
        f"  seed {seed}: p1={100*p1_acc:.1f}% Kf={K_fine}(ARI {fine_ari:.2f}) Kc={K_coarse}(ARI {coarse_ari:.2f}) | "
        f"base={100*base_acc.mean():.1f}% | coarse={100*acc_dom[:4].mean():.1f}%({trials_coarse}/{flat_trials}tr, {dom_drop:+.2f}pp) | "
        f"ours={100*acc_ours[0]:.1f}%/{100*(base_acc[1:].mean()-acc_ours[1:].mean()):+.2f}pp | "
        f"ft={100*acc_ft[0]:.1f}%/{100*(base_acc[1:].mean()-acc_ft[1:].mean()):+.2f}pp | "
        f"lora={100*acc_lora[0]:.1f}%/{100*(base_acc[1:].mean()-acc_lora[1:].mean()):+.2f}pp | "
        f"steer2={100*acc_steer_u[0]:.1f}%/{100*(base_acc[1:].mean()-acc_steer_u[1:].mean()):+.2f}pp | "
        f"rsteer2={100*acc_steer_g[0]:.1f}%/{100*(base_acc[1:].mean()-acc_steer_g[1:].mean()):+.2f}pp ({time.time()-t_s:.1f}s)",
        flush=True,
    )
    return K_fine, fine_ari, K_coarse, coarse_ari, trials_coarse, flat_trials, base_acc, acc_dom, acc_ours, acc_ft, acc_lora, acc_steer_u, acc_steer_g


t0 = time.time()
rows = [run_seed(s) for s in range(args.seeds)]
Kfs = [r[0] for r in rows]; faris = [r[1] for r in rows]
Kcs = [r[2] for r in rows]; caris = [r[3] for r in rows]
tc = np.mean([r[4] for r in rows]); tf = np.mean([r[5] for r in rows])
base, dom, ours, ft, lora, stu, stg = [np.array([r[i] for r in rows]) for i in range(6, 13)]

print(f"\nS-3 Composed / Nested Skills Transformer v3 ({args.seeds} seeds, {DEV}, {time.time()-t0:.1f}s)")
print(f"Discovered fine sub-skills: {Kfs} (true 8, mean ARI {np.mean(faris):.2f})")
print(f"Discovered coarse domains:  {Kcs} (true 2, mean ARI {np.mean(caris):.2f})")
print(f"Base accuracy (all 8 sub-skills): {100*base.mean():.1f}%")
print(f"Coarse domain retargeting (Domain 0, 4 sub-skills): {100*dom[:,:4].mean():.1f}% in {tc:.1f} trials (vs {tf:.1f} gated flat) | Untouched Domain 1 drop: {100*(base[:,4:].mean()-dom[:,4:].mean()):+.2f} pp")
print(f"\nSingle-sub-skill surgical override (sub-skill 0 -> rule 2; 7 others untouched, incl. 3 siblings):")
print(f"{'Method':28s} | {'Edited':10s} | {'Untouched 7':12s} | {'Retention drop':14s}")
print("-" * 72)
for name, arr in [
    ("2-level panel override", ours),
    ("Full fine-tuning", ft),
    ("Full-model LoRA (rank 2)", lora),
    ("2-site steering (unrouted)", stu),
    ("2-site steering (routed)", stg),
]:
    print(f"{name:28s} | {100*arr[:,0].mean():9.1f}% | {100*arr[:,1:].mean():11.1f}% | {100*(base[:,1:].mean()-arr[:,1:].mean()):+13.2f} pp")
