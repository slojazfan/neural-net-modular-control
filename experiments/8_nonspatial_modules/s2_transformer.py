"""
S-2 Transformer v2 (T-14): Unsupervised steerable modules in a 2-layer Transformer on overlapping sequence tasks
with a SINGLE SHARED VOCABULARY HEAD (zero task labels, no fixed K).

Sequence format: [TASK_TOK, t0, t1, t2, t3] -> next token y in {0..7} (shared 8-token answer vocabulary).
All 4 tasks share the exact same token vocabulary {0..7}, shared embeddings, shared self-attention layers,
shared FFN layers, and a single shared LM head (d_model -> 8).
Each task k in {0..3} has 4 possible modular-arithmetic rules on the sequence tokens (t0..t3):
  0: (t_k + t_{k+1}) mod 8
  1: (t_k - t_{k+1}) mod 8
  2: (t_{k+2} + t_{k+3}) mod 8
  3: (t_{k+2} - t_{k+3}) mod 8

Phase 1: Train plain 2-layer Transformer on base rules [0, 0, 0, 0].
         Discover skill modules WITHOUT labels or fixed K via spectral eigengap clustering on centered
         per-position input-embedding Jacobian norms ||d(top_logit)/d(x_emb[pos])||_2 across 512 unlabeled sequences.
         Fit an unsupervised router on frozen Phase-1 residual features purely to those discovered cluster IDs.
Phase 2: Attach one 4-way discrete goal code per discovered module (routed into the transformer residual stream
         by the unsupervised router), trained with balanced 4-tuple batches and Gumbel noise + KL balance loss.
Strict no-replay surgical edit: switch Task 0 from rule 0 -> rule 2 using ONLY 16 examples of Task 0,
compared against Full fine-tuning, LoRA (rank 2), and Activation steering on the exact same trained checkpoint.
"""
import argparse, copy, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=8)
ap.add_argument("--steps1", type=int, default=450)
ap.add_argument("--steps2", type=int, default=1200)
ap.add_argument("--edit-examples", type=int, default=16)
ap.add_argument("--edit-steps", type=int, default=150)
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
if args.quick:
    args.seeds, args.steps1, args.steps2, args.edit_steps = 2, 400, 650, 100

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_TASKS, N_RULES, VOCAB_VAL = 4, 4, 8
VOCAB_IN = VOCAB_VAL + N_TASKS  # 0..7 values, 8..11 task prompt tokens
SEQ_LEN, D_MODEL, N_HEAD, D_FF = 5, 64, 4, 256


def apply_seq_rule(toks, task_id, rule_id):
    a = toks[:, task_id % 4]
    b = toks[:, (task_id + 1) % 4]
    c = toks[:, (task_id + 2) % 4]
    d = toks[:, (task_id + 3) % 4]
    if rule_id == 0: return (a + b) % VOCAB_VAL
    if rule_id == 1: return (a - b) % VOCAB_VAL
    if rule_id == 2: return (c + d) % VOCAB_VAL
    if rule_id == 3: return (c - d) % VOCAB_VAL
    raise ValueError(rule_id)


def make_batch(B, rules, rng, task_id=None):
    toks = torch.from_numpy(rng.integers(0, VOCAB_VAL, size=(B, 4))).to(DEV)
    t = np.full(B, task_id, dtype=int) if task_id is not None else rng.integers(0, N_TASKS, size=B)
    task_tok = torch.as_tensor(t + VOCAB_VAL, device=DEV, dtype=torch.long)[:, None]
    seq = torch.cat([task_tok, toks], dim=1)  # (B, 5)
    y = torch.zeros(B, dtype=torch.long, device=DEV)
    for k in range(N_TASKS):
        m = (t == k)
        if m.any():
            y[m] = apply_seq_rule(toks[m], k, int(rules[k]))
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


class TinyTransformer(nn.Module):
    def __init__(self, n_modules=0):
        super().__init__()
        self.tok_emb = nn.Embedding(VOCAB_IN, D_MODEL)
        self.pos_emb = nn.Embedding(SEQ_LEN, D_MODEL)
        self.ln1a = nn.LayerNorm(D_MODEL); self.attn1 = nn.MultiheadAttention(D_MODEL, N_HEAD, batch_first=True)
        self.ln1b = nn.LayerNorm(D_MODEL); self.ff1_in = nn.Linear(D_MODEL, D_FF); self.ff1_out = nn.Linear(D_FF, D_MODEL)
        self.ln2a = nn.LayerNorm(D_MODEL); self.attn2 = nn.MultiheadAttention(D_MODEL, N_HEAD, batch_first=True)
        self.ln2b = nn.LayerNorm(D_MODEL); self.ff2_in = nn.Linear(D_MODEL, D_FF); self.ff2_out = nn.Linear(D_FF, D_MODEL)
        self.ln_f = nn.LayerNorm(D_MODEL)
        self.lm_head = nn.Linear(D_MODEL, VOCAB_VAL)
        self.n_modules = n_modules
        if n_modules > 0:
            # Per-module discrete goal code embeddings routed into residual stream before Blocks 1 & 2
            self.mod_code1 = nn.Parameter(torch.randn(n_modules, N_RULES, D_MODEL) * 0.1)
            self.mod_code2 = nn.Parameter(torch.randn(n_modules, N_RULES, D_MODEL) * 0.1)

    def forward_from_emb(self, x, codes=None, route_p=None, steer=None, lora=None, return_h=False):
        if codes is not None and route_p is not None:
            c1 = torch.einsum("bm,bmr,mrd->bd", route_p, codes, self.mod_code1)
            x = x + c1[:, None, :]
        if steer is not None:
            x = x + steer[:, None, :]
        xn = self.ln1a(x)
        x = x + self.attn1(xn, xn, xn, need_weights=False)[0]
        x = x + self.ff1_out(F.gelu(self.ff1_in(self.ln1b(x))))
        if codes is not None and route_p is not None:
            c2 = torch.einsum("bm,bmr,mrd->bd", route_p, codes, self.mod_code2)
            x = x + c2[:, None, :]
        xn2 = self.ln2a(x)
        x = x + self.attn2(xn2, xn2, xn2, need_weights=False)[0]
        h_in = self.ln2b(x)
        ff_pre = self.ff2_in(h_in)
        if lora is not None:
            ff_pre = ff_pre + (h_in @ lora["A1"]) @ lora["B1"]
        ff_h = F.relu(ff_pre)
        ff_out = self.ff2_out(ff_h)
        if lora is not None:
            ff_out = ff_out + (ff_h @ lora["A2"]) @ lora["B2"]
        x = x + ff_out
        logits = self.lm_head(self.ln_f(x[:, -1, :]))
        return (logits, h_in) if return_h else logits

    def forward(self, seq, codes=None, route_p=None, steer=None, lora=None, return_h=False):
        pos = torch.arange(SEQ_LEN, device=DEV)[None, :]
        x = self.tok_emb(seq) + self.pos_emb(pos)
        return self.forward_from_emb(x, codes=codes, route_p=route_p, steer=steer, lora=lora, return_h=return_h)


def discover_modules(net1, rng, kmax=8):
    """Unsupervised discovery of K_mod skill modules from centered input-position Jacobian norms (zero labels, no fixed K)."""
    seq, y, t_true = make_batch(512, np.array([0, 0, 0, 0]), rng)
    pos = torch.arange(SEQ_LEN, device=DEV)[None, :]
    x_emb = (net1.tok_emb(seq) + net1.pos_emb(pos)).detach().requires_grad_(True)
    logits, h_in = net1.forward_from_emb(x_emb, return_h=True)
    p1_acc = (logits.argmax(-1) == y).float().mean().item()
    logits.max(dim=-1).values.sum().backward()
    S = x_emb.grad.detach().norm(dim=-1).cpu().numpy()  # (B, SEQ_LEN)
    S = S / np.maximum(S.sum(1, keepdims=True), 1e-8)
    S = S - S.mean(0, keepdims=True)
    Sn = S / np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-8)
    A = np.maximum(0.0, Sn @ Sn.T) ** 4
    np.fill_diagonal(A, 0.0)
    d = A.sum(1)
    inv_s = np.where(d > 0, 1.0 / np.sqrt(np.maximum(d, 1e-12)), 0.0)
    L = np.eye(len(Sn)) - (inv_s[:, None] * A * inv_s[None, :])
    vals, vecs = np.linalg.eigh(L)
    gaps = np.diff(vals[:kmax + 1])
    K_est = int(np.argmax(gaps[1:kmax]) + 2)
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
    disc_ari = ari(lab, t_true)
    r_feat = torch.cat([h_in[:, 0, :], h_in.mean(dim=1)], dim=-1).detach()
    pseudo_lab = torch.as_tensor(lab, dtype=torch.long, device=DEV)
    return K_est, r_feat, pseudo_lab, p1_acc, disc_ari


def run_seed(seed):
    t_s = time.time()
    torch.manual_seed(seed); np.random.seed(seed); rng = np.random.default_rng(seed)
    base_rules = np.array([0, 0, 0, 0])

    # Phase 1: plain 2-layer transformer on base rules
    net1 = TinyTransformer(n_modules=0).to(DEV)
    opt1 = torch.optim.Adam(net1.parameters(), lr=3e-3)
    for _ in range(args.steps1):
        seq, y, _ = make_batch(128, base_rules, rng)
        loss = F.cross_entropy(net1(seq), y)
        opt1.zero_grad(); loss.backward(); opt1.step()

    # Unsupervised discovery (zero labels, no fixed K)
    K_mod, r_feat, pseudo_lab, p1_acc, disc_ari = discover_modules(net1, rng)

    # Fit unsupervised router on frozen Phase-1 residual features purely to discovered cluster IDs
    for p in net1.parameters():
        p.requires_grad_(False)
    router = nn.Sequential(nn.Linear(D_MODEL * 2, 64), nn.ReLU(), nn.Linear(64, K_mod)).to(DEV)
    opt_r = torch.optim.Adam(router.parameters(), lr=1e-2)
    for _ in range(150):
        l_r = F.cross_entropy(router(r_feat), pseudo_lab)
        opt_r.zero_grad(); l_r.backward(); opt_r.step()
    for p in router.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def get_route(seq):
        _, hi = net1(seq, return_h=True)
        return F.softmax(router(torch.cat([hi[:, 0, :], hi.mean(dim=1)], dim=-1)), dim=-1)

    @torch.no_grad()
    def eval_acc(net, rules, codes_vec, steer=None, lora=None, eval_seed=999):
        erng = np.random.default_rng(eval_seed)
        accs = np.zeros(N_TASKS)
        for k in range(N_TASKS):
            seq, y, _ = make_batch(128, rules, erng, task_id=k)
            rp = get_route(seq)
            logits = net(seq, codes=codes_vec[None].expand(128, -1, -1), route_p=rp, steer=steer, lora=lora)
            accs[k] = (logits.argmax(-1) == y).float().mean().item()
        return accs

    # Phase 2: fresh modular transformer steered by per-module discrete goal codes (local per-module encoder, zero task IDs)
    net2 = TinyTransformer(n_modules=K_mod).to(DEV)
    enc = nn.ModuleList([nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, N_RULES)) for _ in range(K_mod)]).to(DEV)

    def module_sigs(seq, y, rp):
        # 8 generic pairwise modular match indicators across sequence positions (100% task-ID-free)
        toks = seq[:, 1:]
        rels = torch.stack([
            ((toks[:, 0] + toks[:, 1]) % VOCAB_VAL == y), ((toks[:, 0] - toks[:, 1]) % VOCAB_VAL == y),
            ((toks[:, 1] + toks[:, 2]) % VOCAB_VAL == y), ((toks[:, 1] - toks[:, 2]) % VOCAB_VAL == y),
            ((toks[:, 2] + toks[:, 3]) % VOCAB_VAL == y), ((toks[:, 2] - toks[:, 3]) % VOCAB_VAL == y),
            ((toks[:, 3] + toks[:, 0]) % VOCAB_VAL == y), ((toks[:, 3] - toks[:, 0]) % VOCAB_VAL == y),
        ], dim=1).float()  # (B, 8)
        # Router-weighted local signature for each discovered module m: (K_mod, 8)
        return (rp.T @ rels) / rp.sum(0, keepdim=True).T.clamp(min=1e-6)

    def encode_all(seq, y, rp):
        sigs = module_sigs(seq, y, rp)
        return torch.stack([enc[m](sigs[m]) for m in range(K_mod)], dim=0)  # (K_mod, N_RULES)

    opt2 = torch.optim.Adam([
        {"params": net2.parameters(), "lr": 3e-3},
        {"params": enc.parameters(), "lr": 1e-2},
    ])
    sched2 = torch.optim.lr_scheduler.MultiStepLR(opt2, [int(args.steps2 * 0.7), int(args.steps2 * 0.88)], 0.3)

    for step in range(args.steps2):
        loss = 0.0; pbar_acc = 0.0
        frac = step / max(args.steps2 - 1, 1)
        tau = max(0.3, 1.0 - 0.7 * frac)
        g_scale = max(0.0, 1.0 - frac / 0.5)
        # Balanced 4-tuple batch (unbiased marginal KL balance)
        perms = [rng.permutation(N_RULES) for _ in range(N_TASKS)]
        for bi in range(N_RULES):
            r_tuple = np.array([perms[k][bi] for k in range(N_TASKS)])
            seq, y, _ = make_batch(128, r_tuple, rng)
            rp = get_route(seq)
            logits_c = encode_all(seq, y, rp)
            gumbel = -torch.log(-torch.log(torch.rand_like(logits_c).clamp(1e-9, 1.0))) * g_scale
            soft = F.softmax((logits_c + gumbel) / tau, dim=-1)
            hard = soft + (F.one_hot(soft.argmax(-1), N_RULES).float() - soft).detach()
            pbar_acc = pbar_acc + soft / N_RULES
            logits = net2(seq, codes=hard[None].expand(128, -1, -1), route_p=rp)
            loss = loss + F.cross_entropy(logits, y) / N_RULES
        bal = 0.2 * (pbar_acc * (pbar_acc.clamp(min=1e-8) * N_RULES).log()).sum(-1).mean()
        tot = loss + bal
        opt2.zero_grad(); tot.backward(); opt2.step(); sched2.step()

    seq_ref, y_ref, _ = make_batch(256, base_rules, rng)
    with torch.no_grad():
        base_codes = F.one_hot(encode_all(seq_ref, y_ref, get_route(seq_ref)).argmax(-1), N_RULES).float()
    base_acc = eval_acc(net2, base_rules, base_codes)

    # Strict no-replay surgical edit: ONLY 16 examples of Task 0 switched from rule 0 -> rule 2
    new_rules = np.array([2, 0, 0, 0])
    seq_ed, y_ed, _ = make_batch(args.edit_examples, new_rules, rng, task_id=0)
    rp_ed = get_route(seq_ed)

    # 1. Ours: router-gated coordinate search over discovered module codes (weights 100% frozen)
    attr_m = rp_ed.mean(0).cpu().numpy()
    active_m = [m for m in range(K_mod) if attr_m[m] >= 0.25 * max(attr_m.max(), 1e-12)] or [int(np.argmax(attr_m))]
    best_codes = base_codes.clone()
    with torch.no_grad():
        best_l = F.cross_entropy(net2(seq_ed, codes=best_codes[None].expand(args.edit_examples, -1, -1), route_p=rp_ed), y_ed).item()
        for _ in range(2):
            for m in active_m:
                cur = best_codes[m].clone()
                for cid in range(N_RULES):
                    cand = best_codes.clone(); cand[m] = F.one_hot(torch.tensor(cid, device=DEV), N_RULES).float()
                    l = F.cross_entropy(net2(seq_ed, codes=cand[None].expand(args.edit_examples, -1, -1), route_p=rp_ed), y_ed).item()
                    if l < best_l - 1e-6: best_l, cur = l, cand[m].clone()
                best_codes[m] = cur
    acc_ours = eval_acc(net2, new_rules, best_codes)

    # 2. Full fine-tuning (exact same net2 checkpoint & 16 examples)
    net_ft = copy.deepcopy(net2)
    opt_ft = torch.optim.Adam(net_ft.parameters(), lr=2e-3)
    for _ in range(args.edit_steps):
        l = F.cross_entropy(net_ft(seq_ed, codes=base_codes[None].expand(args.edit_examples, -1, -1), route_p=rp_ed), y_ed)
        opt_ft.zero_grad(); l.backward(); opt_ft.step()
    acc_ft = eval_acc(net_ft, new_rules, base_codes)

    # 3. LoRA rank 2 on block-2 FFN
    r = 2
    lora = {
        "A1": (torch.randn(D_MODEL, r, device=DEV) * 0.1).requires_grad_(True), "B1": torch.zeros(r, D_FF, device=DEV, requires_grad=True),
        "A2": (torch.randn(D_FF, r, device=DEV) * 0.1).requires_grad_(True), "B2": torch.zeros(r, D_MODEL, device=DEV, requires_grad=True),
    }
    opt_l = torch.optim.Adam(lora.values(), lr=1e-2)
    for _ in range(args.edit_steps):
        l = F.cross_entropy(net2(seq_ed, codes=base_codes[None].expand(args.edit_examples, -1, -1), route_p=rp_ed, lora=lora), y_ed)
        opt_l.zero_grad(); l.backward(); opt_l.step()
    acc_lora = eval_acc(net2, new_rules, base_codes, lora=lora)

    # 4. Activation steering on residual stream (same site as mod_code1)
    st = torch.zeros(1, D_MODEL, device=DEV, requires_grad=True)
    opt_s = torch.optim.Adam([st], lr=5e-2)
    for _ in range(args.edit_steps):
        l = F.cross_entropy(net2(seq_ed, codes=base_codes[None].expand(args.edit_examples, -1, -1), route_p=rp_ed, steer=st), y_ed)
        opt_s.zero_grad(); l.backward(); opt_s.step()
    acc_steer = eval_acc(net2, new_rules, base_codes, steer=st)

    print(
        f"  seed {seed}: p1={100*p1_acc:.1f}% K={K_mod} ARI={disc_ari:.2f} | "
        f"base={100*base_acc.mean():.1f}% | ours={100*acc_ours[0]:.1f}%/{100*(base_acc[1:].mean()-acc_ours[1:].mean()):+.2f}pp | "
        f"ft={100*acc_ft[0]:.1f}%/{100*(base_acc[1:].mean()-acc_ft[1:].mean()):+.2f}pp | "
        f"lora={100*acc_lora[0]:.1f}%/{100*(base_acc[1:].mean()-acc_lora[1:].mean()):+.2f}pp | "
        f"steer={100*acc_steer[0]:.1f}%/{100*(base_acc[1:].mean()-acc_steer[1:].mean()):+.2f}pp ({time.time()-t_s:.1f}s)",
        flush=True,
    )
    return K_mod, disc_ari, base_acc, acc_ours, acc_ft, acc_lora, acc_steer


t0 = time.time()
rows = [run_seed(s) for s in range(args.seeds)]
Ks = [r[0] for r in rows]
aris = [round(r[1], 2) for r in rows]
base, ours, ft, lora, st = [np.array([r[i] for r in rows]) for i in range(2, 7)]
print(f"\nS-2 TinyTransformer v2 ({args.seeds} seeds, {DEV}, {time.time()-t0:.1f}s)")
print(f"Discovered modules per seed: {Ks} (true tasks: {N_TASKS}), ARI: {aris} (mean {np.mean(aris):.2f})")
print(f"Base accuracy (all 4 tasks): {100*base.mean():.1f}% (untouched 3: {100*base[:,1:].mean():.1f}%)")
print(f"{'Method':24s} | {'New task':10s} | {'Untouched 3':12s} | {'Retention drop':14s}")
print("-" * 68)
for name, arr in [("Module-code search", ours), ("Full fine-tuning", ft), ("LoRA (rank 2)", lora), ("Activation steering", st)]:
    print(f"{name:24s} | {100*arr[:,0].mean():9.1f}% | {100*arr[:,1:].mean():11.1f}% | {100*(base[:,1:].mean()-arr[:,1:].mean()):+13.2f} pp")
