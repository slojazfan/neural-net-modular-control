"""
S-2 Hard (T-14): Overlapping shared-input skills with a SINGLE SHARED OUTPUT HEAD (D_OUT = 1, like an LLM).

- All 4 skills share:
  1) the exact same densely rotated 16-dim input x = z @ Q (no input coordinate belongs to any skill),
  2) a 4-way prompt/query token q specifying which skill is queried,
  3) a shared feature trunk fc1 (20 -> 128) and fc2 (128 -> 64), AND
  4) a SINGLE SHARED OUTPUT HEAD fc3 (64 -> 1).
- Unsupervised module discovery on h2 uses per-example causal attribution |h2 * d(y_hat)/d(h2)| across
  256 unlabeled examples (no skill labels, no separate output heads, no fixed K).
- Phase 2 attaches one 4-way goal code per discovered h2 module (no fc3 output mask — fc3 is 1 scalar head!).
- Strict no-replay surgical edit: switch Skill 0 from z0*z1 to z2*z3 using ONLY 16 examples of Skill 0
  (zero examples of Skills 1-3), vs. Full fine-tuning, LoRA (rank 2), and Activation steering.

Pre-registered criteria (PLAN.md, T-14):
  New skill >= 90%, untouched skills drop <= 2.0 pp (beating fine-tuning, LoRA, and activation steering).
"""
import argparse, copy, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=8)
ap.add_argument("--steps1", type=int, default=1500)
ap.add_argument("--steps2", type=int, default=3000)
ap.add_argument("--h2-l1", type=float, default=0.05, help="activation L1 sparsity on h2 so neurons specialize per skill")
ap.add_argument("--leak-cost", type=float, default=2.0, help="H-1-style leakage penalty: perturbing module m must not change output on examples where m is not active")
ap.add_argument("--edit-examples", type=int, default=16)
ap.add_argument("--edit-steps", type=int, default=200)
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
if args.quick:
    args.seeds, args.steps1, args.steps2, args.edit_steps = 2, 200, 300, 40

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_SKILLS, BITS, N_RULES = 4, 4, 4
D_X, D_IN, HID1, HID2 = N_SKILLS * BITS, N_SKILLS * BITS + N_SKILLS, 128, 128


def make_orthogonal(dim, seed=123):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((dim, dim)).astype(np.float32))
    return torch.from_numpy(Q).to(DEV)


Q_MIX = make_orthogonal(D_X, seed=123)


def apply_rule(zb, rule_id):
    b0, b1, b2, b3 = zb[..., 0], zb[..., 1], zb[..., 2], zb[..., 3]
    if rule_id == 0: return b0 * b1
    if rule_id == 1: return -(b0 * b1)
    if rule_id == 2: return b2 * b3
    if rule_id == 3: return -(b2 * b3)
    raise ValueError(rule_id)


def make_batch(B, rules, rng, skill_id=None):
    """Sample B examples; if skill_id is None, sample uniformly over all 4 skills."""
    z = torch.from_numpy(rng.choice([-1.0, 1.0], size=(B, D_X)).astype(np.float32)).to(DEV)
    x = z @ Q_MIX
    s = np.full(B, skill_id, dtype=int) if skill_id is not None else rng.integers(0, N_SKILLS, size=B)
    q = F.one_hot(torch.as_tensor(s, device=DEV, dtype=torch.long), N_SKILLS).float()
    xq = torch.cat([x, q], dim=1)  # (B, 20)
    y = torch.zeros(B, 1, device=DEV)
    for k in range(N_SKILLS):
        m = (s == k)
        if m.any():
            y[m, 0] = apply_rule(z[m, k * BITS:(k + 1) * BITS], int(rules[k]))
    return xq, y, z, s


class SharedHeadMLP(nn.Module):
    def __init__(self, n_modules=0):
        super().__init__()
        self.fc1 = nn.Linear(D_IN, HID1)
        self.fc2 = nn.Linear(HID1, HID2)
        self.fc3 = nn.Linear(HID2, 1)  # SINGLE SHARED OUTPUT HEAD
        self.n_modules = n_modules
        if n_modules > 0:
            self.mod_proj2 = nn.Linear(N_RULES, HID2, bias=False)

    def forward(self, xq, codes=None, masks2=None, steer1=None, steer2=None, lora=None, return_h2=False):
        h1 = self.fc1(xq)
        if lora is not None: h1 = h1 + (xq @ lora["A1"]) @ lora["B1"]
        if steer1 is not None: h1 = h1 + steer1
        h1 = F.silu(h1)

        h2_pre = self.fc2(h1)
        if lora is not None: h2_pre = h2_pre + (h1 @ lora["A2"]) @ lora["B2"]
        if codes is not None and masks2 is not None:
            # Multiplicative + additive gating so a module's code only modulates active neurons in that module!
            c_proj = torch.einsum("bmr,hr->bmh", codes, self.mod_proj2.weight)
            h2_pre = h2_pre + (c_proj * masks2[None, :, :]).sum(1)
        if steer2 is not None: h2_pre = h2_pre + steer2
        h2 = F.relu(h2_pre)  # ReLU sparsity isolates skills on a single shared head

        out = self.fc3(h2)
        if lora is not None: out = out + (h2 @ lora["A3"]) @ lora["B3"]
        return (out, h2) if return_h2 else out


def discover_h2_per_example(net, rng, kmax=8):
    """Unsupervised discovery on h2 using ONLY per-example causal attribution |h2 * d(out)/d(h2)| (single output head!)."""
    xq, _, _, _ = make_batch(256, np.array([0, 0, 0, 0]), rng)
    h1 = F.silu(net.fc1(xq)).detach()
    h2 = F.relu(net.fc2(h1)).detach().requires_grad_(True)
    out = net.fc3(h2)
    out.sum().backward()
    # Per-example causal contribution of each h2 neuron: shape (HID2, B)
    G = (h2.detach() * h2.grad.detach()).abs().T.cpu().numpy().astype(np.float64)
    norms = np.linalg.norm(G, axis=1, keepdims=True)
    active = norms[:, 0] > 1e-4 * max(norms.max(), 1e-8)
    idx = np.nonzero(active)[0]
    V_norm = G[idx] / np.maximum(norms[idx], 1e-12)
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
    return K_est, m2


@torch.no_grad()
def eval_acc(net, rules, codes_vec=None, m2=None, steer1=None, steer2=None, lora=None, seed=999):
    rng = np.random.default_rng(seed)
    accs = np.zeros(N_SKILLS)
    for k in range(N_SKILLS):
        xq, y, _, _ = make_batch(256, rules, rng, skill_id=k)
        codes = codes_vec[None].expand(256, -1, -1) if codes_vec is not None else None
        pred = net(xq, codes=codes, masks2=m2, steer1=steer1, steer2=steer2, lora=lora)
        accs[k] = (pred.sign() == y).float().mean().item()
    return accs


def run_seed(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)

    # Phase 1: train plain shared-head MLP with sparse ReLU h2
    net1 = SharedHeadMLP(n_modules=0).to(DEV)
    opt1 = torch.optim.Adam(net1.parameters(), lr=3e-3)
    for step in range(args.steps1):
        xq, _, z, s = make_batch(128, np.array([0, 0, 0, 0]), rng)
        y = torch.zeros(128, 1, device=DEV)
        for k in range(N_SKILLS):
            m = (s == k)
            if m.any():
                y[m, 0] = (z[m, k*4]*z[m, k*4+1] + z[m, k*4+2]*z[m, k*4+3]) * 0.5
        out, h2 = net1(xq, return_h2=True)
        ramp = min(1.0, max(0.0, (step / args.steps1 - 0.25) / 0.4))
        loss = F.mse_loss(out, y) + args.h2_l1 * ramp * h2.abs().mean()
        opt1.zero_grad(); loss.backward(); opt1.step()

    K_mod, m2 = discover_h2_per_example(net1, rng)

    # Phase 2: attach 4-way goal codes per discovered h2 module (SINGLE shared fc3 head!)
    net2 = SharedHeadMLP(n_modules=K_mod).to(DEV)
    with torch.no_grad():
        net2.fc1.weight.copy_(net1.fc1.weight); net2.fc1.bias.copy_(net1.fc1.bias)
        net2.fc2.weight.copy_(net1.fc2.weight); net2.fc2.bias.copy_(net1.fc2.bias)
        net2.fc3.weight.copy_(net1.fc3.weight); net2.fc3.bias.copy_(net1.fc3.bias)

    tri_i, tri_j = torch.triu_indices(D_X, D_X, offset=1, device=DEV)
    enc = nn.Sequential(nn.Linear(len(tri_i) * N_SKILLS, 128), nn.ReLU(), nn.Linear(128, K_mod * N_RULES)).to(DEV)

    def batch_sig(xq, y):
        # Rotation-invariant pairwise statistics conditioned on prompt q (zero knowledge of Q_MIX)
        x, q = xq[:, :D_X], xq[:, D_X:]
        xx = x[:, tri_i] * x[:, tri_j]  # (B, 120)
        qy = q * y                       # (B, 4)
        return (xx[:, :, None] * qy[:, None, :]).mean(0).flatten()

    opt2 = torch.optim.Adam(list(net2.parameters()) + list(enc.parameters()), lr=4e-3)
    sched2 = torch.optim.lr_scheduler.MultiStepLR(opt2, [int(args.steps2 * 0.6), int(args.steps2 * 0.85)], 0.3)
    for step in range(args.steps2):
        loss = 0.0; pbar_acc = 0.0; h2_sp = 0.0; leak_acc = 0.0
        tau = max(0.5, 1.0 - step / args.steps2)
        for _ in range(4):
            r_tuple = rng.integers(0, N_RULES, size=N_SKILLS)
            xq, y, _, _ = make_batch(128, r_tuple, rng)
            sig = batch_sig(xq, y)
            logits = enc(sig).reshape(K_mod, N_RULES)
            gumbel = -torch.log(-torch.log(torch.rand_like(logits).clamp(1e-9, 1.0)))
            soft = F.softmax((logits + gumbel) / tau, dim=-1)
            hard = soft + (F.one_hot(soft.argmax(-1), N_RULES).float() - soft).detach()
            pbar_acc = pbar_acc + soft / 4.0
            pred, h2 = net2(xq, codes=hard[None].expand(128, -1, -1), masks2=m2, return_h2=True)
            loss = loss + F.mse_loss(pred, y) / 4.0
            h2_sp = h2_sp + h2.abs().mean() / 4.0
            if args.leak_cost > 0:
                # Unsupervised: find each example's active modules (top-2 by h2 energy, since ReLU has +/- polarity)
                mod_e = h2.detach() @ m2.T  # (B, K_mod)
                m_pert = int(rng.integers(0, K_mod))
                is_other = (mod_e[:, m_pert] < 0.25 * mod_e.max(dim=1).values.clamp(min=1e-6))
                if is_other.any():
                    cand = hard.detach().clone()
                    cur_c = int(cand[m_pert].argmax().item())
                    new_c = (cur_c + int(rng.integers(1, N_RULES))) % N_RULES
                    cand[m_pert] = F.one_hot(torch.tensor(new_c, device=DEV), N_RULES).float()
                    pred_p = net2(xq, codes=cand[None].expand(128, -1, -1), masks2=m2)
                    leak_acc = leak_acc + ((pred_p[is_other] - pred.detach()[is_other]) ** 2).mean() / 4.0
        bal = 0.05 * (pbar_acc * (pbar_acc.clamp(min=1e-8) * N_RULES).log()).sum(-1).mean()
        tot = loss + bal + 0.02 * h2_sp + args.leak_cost * leak_acc
        opt2.zero_grad(); tot.backward(); opt2.step(); sched2.step()

    base_rules = np.array([0, 0, 0, 0])
    xq_ref, y_ref, _, _ = make_batch(256, base_rules, rng)
    with torch.no_grad():
        base_codes = F.one_hot(enc(batch_sig(xq_ref, y_ref)).reshape(K_mod, N_RULES).argmax(-1), N_RULES).float()
    base_acc = eval_acc(net2, base_rules, base_codes, m2)

    # Strict no-replay surgical edit: ONLY 16 examples of Skill 0 (q=[1,0,0,0]) with rule 2 (z2*z3)!
    new_rules = np.array([2, 0, 0, 0])
    xq_ed, y_ed, _, _ = make_batch(args.edit_examples, new_rules, rng, skill_id=0)

    # 1. Ours: attribution-gated per-module coordinate search (2 sweeps, weights frozen).
    # Probe which discovered module(s) actually drive the output on the 16 edit examples (1 backward pass, no labels).
    h1_ed = F.silu(net2.fc1(xq_ed)).detach()
    c_base = base_codes[None].expand(args.edit_examples, -1, -1)
    h2_pre = net2.fc2(h1_ed) + (torch.einsum("bmr,hr->bmh", c_base, net2.mod_proj2.weight) * m2[None, :, :]).sum(1)
    h2_ed = F.relu(h2_pre).detach().requires_grad_(True)
    net2.fc3(h2_ed).sum().backward()
    attr_neuron = (h2_ed.detach() * h2_ed.grad.detach()).abs().mean(0)  # (HID2,)
    attr_mod = (m2 * attr_neuron[None, :]).sum(1).cpu().numpy()         # (K_mod,)
    active_mods = [m for m in range(K_mod) if attr_mod[m] >= 0.25 * max(attr_mod.max(), 1e-12)]
    if not active_mods: active_mods = [int(np.argmax(attr_mod))]

    best_codes = base_codes.clone()
    with torch.no_grad():
        best_l = F.mse_loss(net2(xq_ed, codes=best_codes[None].expand(args.edit_examples, -1, -1), masks2=m2), y_ed).item()
        for _sweep in range(2):
            improved = False
            for m in active_mods:
                cur_best_c = best_codes[m].clone()
                for c_id in range(N_RULES):
                    cand = best_codes.clone()
                    cand[m] = F.one_hot(torch.tensor(c_id, device=DEV), N_RULES).float()
                    l = F.mse_loss(net2(xq_ed, codes=cand[None].expand(args.edit_examples, -1, -1), masks2=m2), y_ed).item()
                    if l < best_l - 1e-6:
                        best_l, cur_best_c, improved = l, cand[m].clone(), True
                best_codes[m] = cur_best_c
            if not improved: break
    acc_ours = eval_acc(net2, new_rules, best_codes, m2)

    # 2. Full fine-tuning
    net_ft = copy.deepcopy(net2)
    opt_ft = torch.optim.Adam(net_ft.parameters(), lr=3e-3)
    for _ in range(args.edit_steps):
        l = F.mse_loss(net_ft(xq_ed, codes=base_codes[None].expand(args.edit_examples, -1, -1), masks2=m2), y_ed)
        opt_ft.zero_grad(); l.backward(); opt_ft.step()
    acc_ft = eval_acc(net_ft, new_rules, base_codes, m2)

    # 3. LoRA rank 2
    r = 2
    lora = {
        "A1": (torch.randn(D_IN, r, device=DEV) * 0.1).requires_grad_(True),
        "B1": torch.zeros(r, HID1, device=DEV, requires_grad=True),
        "A2": (torch.randn(HID1, r, device=DEV) * 0.1).requires_grad_(True),
        "B2": torch.zeros(r, HID2, device=DEV, requires_grad=True),
        "A3": (torch.randn(HID2, r, device=DEV) * 0.1).requires_grad_(True),
        "B3": torch.zeros(r, 1, device=DEV, requires_grad=True),
    }
    opt_l = torch.optim.Adam(lora.values(), lr=1e-2)
    for _ in range(args.edit_steps):
        l = F.mse_loss(net2(xq_ed, codes=base_codes[None].expand(args.edit_examples, -1, -1), masks2=m2, lora=lora), y_ed)
        opt_l.zero_grad(); l.backward(); opt_l.step()
    acc_lora = eval_acc(net2, new_rules, base_codes, m2, lora=lora)

    # 4. Activation steering
    st1 = torch.zeros(1, HID1, device=DEV, requires_grad=True)
    st2 = torch.zeros(1, HID2, device=DEV, requires_grad=True)
    opt_s = torch.optim.Adam([st1, st2], lr=3e-2)
    for _ in range(args.edit_steps):
        l = F.mse_loss(net2(xq_ed, codes=base_codes[None].expand(args.edit_examples, -1, -1), masks2=m2, steer1=st1, steer2=st2), y_ed)
        opt_s.zero_grad(); l.backward(); opt_s.step()
    acc_steer = eval_acc(net2, new_rules, base_codes, m2, steer1=st1, steer2=st2)

    return K_mod, base_acc, acc_ours, acc_ft, acc_lora, acc_steer


t0 = time.time()
rows = [run_seed(s) for s in range(args.seeds)]
Ks = [r[0] for r in rows]
base = np.array([r[1] for r in rows])
ours = np.array([r[2] for r in rows])
ft   = np.array([r[3] for r in rows])
lora = np.array([r[4] for r in rows])
st   = np.array([r[5] for r in rows])

print(f"S-2 Single-Shared-Head MLP ({args.seeds} seeds, {DEV}, {time.time()-t0:.1f}s)")
print(f"Discovered h2 modules per seed: {Ks} (true skills: {N_SKILLS})")
print(f"Base accuracy (all 4 skills): {100*base.mean():.1f}% (untouched 3: {100*base[:,1:].mean():.1f}%)")
print(f"{'Method':24s} | {'New skill':10s} | {'Untouched 3':12s} | {'Retention drop':14s}")
print("-" * 68)
for name, arr in [("Module-code search", ours), ("Full fine-tuning", ft), ("LoRA (rank 2)", lora), ("Activation steering", st)]:
    new_s = 100 * arr[:, 0].mean()
    unt = 100 * arr[:, 1:].mean()
    drop = 100 * (base[:, 1:].mean() - arr[:, 1:].mean())
    print(f"{name:24s} | {new_s:9.1f}% | {unt:11.1f}% | {drop:+13.2f} pp")
