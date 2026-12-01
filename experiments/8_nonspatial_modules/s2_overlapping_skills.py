"""
S-2 (T-14): Overlapping / shared-representation skills in a standard MLP (8 seeds, CPU/GPU).

Key difference from S-1:
- All 4 skills share the EXACT SAME mixed input vector x = z @ Q (where z in {-1,+1}^16 is mixed by a fixed
  random orthogonal matrix Q, so NO input coordinate belongs to any single skill).
- Layer 1 (fc1: 16 -> 64) is a completely SHARED feature trunk (no BIMT spatial split, no masking on fc1).
- Unsupervised output-Jacobian clustering discovers modules in the deeper hidden layer (h2, no labels, no fixed K).
- Per-module 4-way goal codes modulate only their discovered h2 module (with optional unsupervised fc3/h2 isolation).
- Strict no-replay surgical edit: switch Skill 0 from rule 0 (z0*z1) to rule 2 (z2*z3) from 16 examples
  supervising ONLY Skill 0, compared against Full fine-tuning, LoRA (rank 2), and Activation steering.

Pre-registered criteria (PLAN.md, T-14):
  S2-P1: Retargeted skill >= 90%
  S2-P2: Untouched skills drop <= 2.0 pp (beating fine-tuning, LoRA, and activation steering on accuracy vs. retention)
"""
import argparse, copy, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=8)
ap.add_argument("--steps1", type=int, default=1200)
ap.add_argument("--steps2", type=int, default=3000)
ap.add_argument("--l1-h2", type=float, default=0.01, help="L1 sparsity on fc3 to encourage clean specialization in h2")
ap.add_argument("--edit-examples", type=int, default=16)
ap.add_argument("--edit-steps", type=int, default=200)
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
if args.quick:
    args.seeds, args.steps1, args.steps2, args.edit_steps = 2, 200, 300, 40

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_SKILLS, BITS, N_RULES = 4, 4, 4
D_IN, HID1, HID2, D_OUT = N_SKILLS * BITS, 128, 64, N_SKILLS


def make_orthogonal(dim, seed=123):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((dim, dim)).astype(np.float32)
    Q, _ = np.linalg.qr(A)
    return torch.from_numpy(Q).to(DEV)


Q_MIX = make_orthogonal(D_IN, seed=123)


def apply_rule(zb, rule_id):
    b0, b1, b2, b3 = zb[..., 0], zb[..., 1], zb[..., 2], zb[..., 3]
    if rule_id == 0: return b0 * b1
    if rule_id == 1: return -(b0 * b1)
    if rule_id == 2: return b2 * b3
    if rule_id == 3: return -(b2 * b3)
    raise ValueError(rule_id)


def make_batch(B, rules, rng):
    z = torch.from_numpy(rng.choice([-1.0, 1.0], size=(B, D_IN)).astype(np.float32)).to(DEV)
    x = z @ Q_MIX  # Every input dim is a dense mixture of all 4 skills' latent bits!
    y = torch.zeros(B, D_OUT, device=DEV)
    for s in range(N_SKILLS):
        y[:, s] = apply_rule(z[:, s * BITS:(s + 1) * BITS], int(rules[s]))
    return x, y, z


class SharedTrunkMLP(nn.Module):
    def __init__(self, n_modules=0):
        super().__init__()
        self.fc1 = nn.Linear(D_IN, HID1)      # Completely shared feature trunk
        self.fc2 = nn.Linear(HID1, HID2)       # Shared trunk -> skill-specialized h2
        self.fc3 = nn.Linear(HID2, D_OUT)
        self.n_modules = n_modules
        if n_modules > 0:
            self.mod_proj2 = nn.Linear(N_RULES, HID2, bias=False)

    def forward(self, x, codes=None, masks2=None, m_out=None, steer1=None, steer2=None, lora=None):
        h1 = self.fc1(x)
        if lora is not None: h1 = h1 + (x @ lora["A1"]) @ lora["B1"]
        if steer1 is not None: h1 = h1 + steer1
        h1 = F.silu(h1)

        h2 = self.fc2(h1)
        if lora is not None: h2 = h2 + (h1 @ lora["A2"]) @ lora["B2"]
        if codes is not None and masks2 is not None:
            c_proj = torch.einsum("bmr,hr->bmh", codes, self.mod_proj2.weight)
            h2 = h2 + (c_proj * masks2[None, :, :]).sum(1)
        if steer2 is not None: h2 = h2 + steer2
        h2 = F.silu(h2)

        w3 = self.fc3.weight * m_out if m_out is not None else self.fc3.weight
        out = F.linear(h2, w3, self.fc3.bias)
        if lora is not None: out = out + (h2 @ lora["A3"]) @ lora["B3"]
        return out


def discover_h2_modules_jacobian(net, rng, kmax=8):
    """Unsupervised module discovery on h2 via output-Jacobian sensitivity profiles (no labels, no fixed K)."""
    x, _, _ = make_batch(256, np.array([0, 0, 0, 0]), rng)
    h1 = F.silu(net.fc1(x)).detach()
    h2 = F.silu(net.fc2(h1)).detach().requires_grad_(True)
    out = net.fc3(h2)
    J = np.zeros((HID2, D_OUT), dtype=np.float64)
    for k in range(D_OUT):
        if h2.grad is not None: h2.grad.zero_()
        out[:, k].sum().backward(retain_graph=(k < D_OUT - 1))
        J[:, k] = (h2.grad.detach() ** 2).mean(0).cpu().numpy()
    norms = np.linalg.norm(J, axis=1, keepdims=True)
    active = norms[:, 0] > 1e-4 * max(norms.max(), 1e-8)
    idx = np.nonzero(active)[0]
    V_norm = J[idx] / np.maximum(norms[idx], 1e-12)
    Aa = np.maximum(0.0, V_norm @ V_norm.T) ** 4
    np.fill_diagonal(Aa, 0.0)
    da = Aa.sum(1)
    inv_sqrt = np.where(da > 0, 1.0 / np.sqrt(np.maximum(da, 1e-12)), 0.0)
    L = np.eye(len(idx)) - (inv_sqrt[:, None] * Aa * inv_sqrt[None, :])
    vals, vecs = np.linalg.eigh(L)
    gaps = np.diff(vals[:kmax + 1])
    K_est = int(np.argmax(gaps[1:kmax]) + 2)
    U = vecs[:, :K_est]
    U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-8)
    cents = [U[0]]
    for _ in range(1, K_est):
        d2 = np.min([((U - c) ** 2).sum(1) for c in cents], axis=0)
        cents.append(U[int(np.argmax(d2))])
    cents = np.array(cents)
    for _ in range(30):
        lab_a = np.argmin(((U[:, None, :] - cents[None, :, :]) ** 2).sum(-1), axis=1)
        for c in range(K_est):
            if (lab_a == c).any(): cents[c] = U[lab_a == c].mean(0)
    lab = np.zeros(HID2, dtype=int)
    lab[idx] = lab_a
    m2 = torch.zeros(K_est, HID2, device=DEV)
    for c in range(K_est):
        m2[c, lab == c] = 1.0
    # Unsupervised readout mask from Jacobian J: each discovered module keeps links to outputs it strongly drives
    m_out = torch.zeros(D_OUT, HID2, device=DEV)
    for c in range(K_est):
        c_idx = (lab == c)
        if not c_idx.any(): continue
        j_mod = J[c_idx].mean(0)  # (D_OUT,)
        keep = j_mod >= 0.25 * max(j_mod.max(), 1e-12)
        for k in range(D_OUT):
            if keep[k]: m_out[k, c_idx] = 1.0
    return K_est, m2, m_out


@torch.no_grad()
def eval_acc(net, rules, codes_vec=None, m2=None, m_out=None, steer1=None, steer2=None, lora=None, seed=999):
    rng = np.random.default_rng(seed)
    x, y, _ = make_batch(512, rules, rng)
    codes = codes_vec[None].expand(512, -1, -1) if codes_vec is not None else None
    pred = net(x, codes=codes, masks2=m2, m_out=m_out, steer1=steer1, steer2=steer2, lora=lora)
    return (pred.sign() == y).float().mean(0).cpu().numpy()


def run_seed(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)

    # Phase 1: train plain shared-trunk MLP on dense mixed inputs with light L1 on fc3 so h2 specializes
    net1 = SharedTrunkMLP(n_modules=0).to(DEV)
    opt1 = torch.optim.Adam(net1.parameters(), lr=3e-3)
    for step in range(args.steps1):
        x, _, z = make_batch(128, np.array([0, 0, 0, 0]), rng)
        y = torch.stack([(z[:, k*4]*z[:, k*4+1] + z[:, k*4+2]*z[:, k*4+3]) * 0.5 for k in range(N_SKILLS)], 1)
        ramp = min(1.0, max(0.0, (step / args.steps1 - 0.3) / 0.4))
        loss = F.mse_loss(net1(x), y) + args.l1_h2 * ramp * net1.fc3.weight.abs().mean()
        opt1.zero_grad(); loss.backward(); opt1.step()

    K_mod, m2, m_out = discover_h2_modules_jacobian(net1, rng)

    # Phase 2: attach 4-way goal codes to discovered h2 modules (fc1 stays 100% shared!)
    net2 = SharedTrunkMLP(n_modules=K_mod).to(DEV)
    with torch.no_grad():
        net2.fc1.weight.copy_(net1.fc1.weight); net2.fc1.bias.copy_(net1.fc1.bias)
        net2.fc2.weight.copy_(net1.fc2.weight); net2.fc2.bias.copy_(net1.fc2.bias)
        net2.fc3.weight.copy_(net1.fc3.weight); net2.fc3.bias.copy_(net1.fc3.bias)

    # Encoder reads permutation-invariant task signature from (x, y) using second-order outer products x_i x_j y_k?
    # Even simpler: (x_i * x_j) has 136 pairs; project via a small linear layer or use h1 activations!
    # Using h1(x) * y (shared trunk features correlated with y) requires ZERO knowledge of Q_MIX!
    tri_i, tri_j = torch.triu_indices(D_IN, D_IN, offset=1, device=DEV)
    enc = nn.Sequential(nn.Linear(len(tri_i) * D_OUT, 128), nn.ReLU(), nn.Linear(128, K_mod * N_RULES)).to(DEV)

    def batch_sig(x, y):
        # Rotation-invariant, stationary pairwise statistics E[x_i x_j y_k] (zero knowledge of Q_MIX)
        xx = x[:, tri_i] * x[:, tri_j]  # (B, 120)
        return (xx[:, :, None] * y[:, None, :]).mean(0).flatten()

    opt2 = torch.optim.Adam(list(net2.parameters()) + list(enc.parameters()), lr=4e-3)
    sched2 = torch.optim.lr_scheduler.MultiStepLR(opt2, [int(args.steps2 * 0.6), int(args.steps2 * 0.85)], 0.3)
    for step in range(args.steps2):
        loss = 0.0; pbar_acc = 0.0
        tau = max(0.5, 1.0 - step / args.steps2)
        for _ in range(4):
            r_tuple = rng.integers(0, N_RULES, size=N_SKILLS)
            x, y, _ = make_batch(64, r_tuple, rng)
            sig = batch_sig(x, y)
            logits = enc(sig).reshape(K_mod, N_RULES)
            gumbel = -torch.log(-torch.log(torch.rand_like(logits).clamp(1e-9, 1.0)))
            soft = F.softmax((logits + gumbel) / tau, dim=-1)
            hard = soft + (F.one_hot(soft.argmax(-1), N_RULES).float() - soft).detach()
            pbar_acc = pbar_acc + soft / 4.0
            pred = net2(x, codes=hard[None].expand(64, -1, -1), masks2=m2, m_out=m_out)
            loss = loss + F.mse_loss(pred, y) / 4.0
        bal = 0.05 * (pbar_acc * (pbar_acc.clamp(min=1e-8) * N_RULES).log()).sum(-1).mean()
        tot = loss + bal + 0.005 * net2.fc3.weight.abs().mean()
        opt2.zero_grad(); tot.backward(); opt2.step(); sched2.step()

    base_rules = np.array([0, 0, 0, 0])
    x_ref, y_ref, _ = make_batch(128, base_rules, rng)
    with torch.no_grad():
        base_codes = F.one_hot(enc(batch_sig(x_ref, y_ref)).reshape(K_mod, N_RULES).argmax(-1), N_RULES).float()
    base_acc = eval_acc(net2, base_rules, base_codes, m2, m_out)

    # Strict no-replay surgical edit: switch Skill 0 from rule 0 -> rule 2 using 16 examples (loss on Skill 0 ONLY)
    new_rules = np.array([2, 0, 0, 0])
    x_ed, y_ed, _ = make_batch(args.edit_examples, new_rules, rng)
    ed_loss = lambda pred, tgt: F.mse_loss(pred[:, 0], tgt[:, 0])

    # 1. Ours: per-module code search (weights frozen, 16 forward passes)
    best_l, best_codes = float("inf"), base_codes.clone()
    with torch.no_grad():
        for m in range(K_mod):
            for c_id in range(N_RULES):
                cand = base_codes.clone()
                cand[m] = F.one_hot(torch.tensor(c_id, device=DEV), N_RULES).float()
                l = ed_loss(net2(x_ed, codes=cand[None].expand(args.edit_examples, -1, -1), masks2=m2, m_out=m_out), y_ed).item()
                if l < best_l: best_l, best_codes = l, cand
    acc_ours = eval_acc(net2, new_rules, best_codes, m2, m_out)

    # 2. Full fine-tuning
    net_ft = copy.deepcopy(net2)
    opt_ft = torch.optim.Adam(net_ft.parameters(), lr=3e-3)
    for _ in range(args.edit_steps):
        l = ed_loss(net_ft(x_ed, codes=base_codes[None].expand(args.edit_examples, -1, -1), masks2=m2, m_out=m_out), y_ed)
        opt_ft.zero_grad(); l.backward(); opt_ft.step()
    acc_ft = eval_acc(net_ft, new_rules, base_codes, m2, m_out)

    # 3. LoRA rank 2
    r = 2
    lora = {
        "A1": (torch.randn(D_IN, r, device=DEV) * 0.1).requires_grad_(True),
        "B1": torch.zeros(r, HID1, device=DEV, requires_grad=True),
        "A2": (torch.randn(HID1, r, device=DEV) * 0.1).requires_grad_(True),
        "B2": torch.zeros(r, HID2, device=DEV, requires_grad=True),
        "A3": (torch.randn(HID2, r, device=DEV) * 0.1).requires_grad_(True),
        "B3": torch.zeros(r, D_OUT, device=DEV, requires_grad=True),
    }
    opt_l = torch.optim.Adam(lora.values(), lr=1e-2)
    for _ in range(args.edit_steps):
        l = ed_loss(net2(x_ed, codes=base_codes[None].expand(args.edit_examples, -1, -1), masks2=m2, m_out=m_out, lora=lora), y_ed)
        opt_l.zero_grad(); l.backward(); opt_l.step()
    acc_lora = eval_acc(net2, new_rules, base_codes, m2, m_out, lora=lora)

    # 4. Activation steering
    st1 = torch.zeros(1, HID1, device=DEV, requires_grad=True)
    st2 = torch.zeros(1, HID2, device=DEV, requires_grad=True)
    opt_s = torch.optim.Adam([st1, st2], lr=3e-2)
    for _ in range(args.edit_steps):
        l = ed_loss(net2(x_ed, codes=base_codes[None].expand(args.edit_examples, -1, -1), masks2=m2, m_out=m_out, steer1=st1, steer2=st2), y_ed)
        opt_s.zero_grad(); l.backward(); opt_s.step()
    acc_steer = eval_acc(net2, new_rules, base_codes, m2, m_out, steer1=st1, steer2=st2)

    return K_mod, base_acc, acc_ours, acc_ft, acc_lora, acc_steer


t0 = time.time()
rows = [run_seed(s) for s in range(args.seeds)]
Ks = [r[0] for r in rows]
base = np.array([r[1] for r in rows])
ours = np.array([r[2] for r in rows])
ft   = np.array([r[3] for r in rows])
lora = np.array([r[4] for r in rows])
st   = np.array([r[5] for r in rows])

print(f"S-2 Overlapping-Skills MLP ({args.seeds} seeds, {DEV}, {time.time()-t0:.1f}s)")
print(f"Discovered h2 modules per seed: {Ks} (true skills: {N_SKILLS})")
print(f"Base accuracy (all 4 skills): {100*base.mean():.1f}% (untouched 3: {100*base[:,1:].mean():.1f}%)")
print(f"{'Method':24s} | {'New skill':10s} | {'Untouched 3':12s} | {'Retention drop':14s}")
print("-" * 68)
for name, arr in [("Module-code search", ours), ("Full fine-tuning", ft), ("LoRA (rank 2)", lora), ("Activation steering", st)]:
    new_s = 100 * arr[:, 0].mean()
    unt = 100 * arr[:, 1:].mean()
    drop = 100 * (base[:, 1:].mean() - arr[:, 1:].mean())
    print(f"{name:24s} | {new_s:9.1f}% | {unt:11.1f}% | {drop:+13.2f} pp")
