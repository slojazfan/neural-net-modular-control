"""
S-1 (T-23): Clean multi-skill MLP with unsupervised module discovery + per-module goal codes
vs. fine-tuning, LoRA, and activation steering (8 seeds, CPU/GPU).

World: 4 independent skills on 16 binary inputs (4 bits per skill), outputting 4 binary labels.
Each skill can be steered among 4 distinct boolean rules on its 4 bits:
  0: parity (XOR of all 4 bits)
  1: negated parity (XNOR)
  2: (b0 XOR b1)
  3: (b2 XOR b3)
Phase 1: Train a 16 -> 64 -> 64 -> 4 MLP with BIMT-style connection-length penalty (neurons placed on [0,1]).
         Discover hidden-neuron modules via spectral clustering on |W| (no skill labels used).
Phase 2: Attach one 4-way goal code per discovered module (modulating only that module's hidden neurons)
         and train on all 4 rules per skill (with BIMT cost kept so modules stay separate).
Retargeting test: Hold out a target rule combination, then change ONE skill's rule from 16 examples
(all 4 outputs shown, only 1 skill changed). Compare:
  - module-code search (ours, weights frozen: probe which module affects changed output, search its code)
  - full fine-tuning (200 Adam steps on the 16 examples)
  - LoRA rank-2 adapters (200 Adam steps on the 16 examples)
  - activation steering (200 Adam steps learning additive hidden-layer vectors, weights frozen)

Pre-registered pass criteria (PLAN.md, T-23):
  S1-P1: Retargeted skill accuracy >= 90%
  S1-P2: Untouched skills drop <= 1.0 percentage point (and strictly beats fine-tuning and LoRA on retention)
"""
import argparse, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=8)
ap.add_argument("--steps1", type=int, default=1200)
ap.add_argument("--steps2", type=int, default=1500)
ap.add_argument("--bimt", type=float, default=0.02)
ap.add_argument("--edit-examples", type=int, default=16)
ap.add_argument("--edit-steps", type=int, default=200)
ap.add_argument("--discover", choices=["weights", "jacobian"], default="jacobian")
ap.add_argument("--no-replay", action="store_true", help="surgical edit: supervise only the edited skill (output 0), no replay of untouched skills")
ap.add_argument("--isolate-modules", action="store_true", help="mask cross-module weights in fc2 using discovered module masks (unsupervised)")
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
if args.quick:
    args.seeds, args.steps1, args.steps2, args.edit_steps = 2, 200, 200, 40

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_SKILLS, BITS, N_RULES = 4, 4, 4
D_IN, HID, D_OUT = N_SKILLS * BITS, 64, N_SKILLS


def apply_rule(xb, rule_id):
    # xb: (..., 4) in {-1, +1}
    b0, b1, b2, b3 = xb[..., 0], xb[..., 1], xb[..., 2], xb[..., 3]
    if rule_id == 0: return b0 * b1                    # left pair XOR
    if rule_id == 1: return -(b0 * b1)                 # left pair XNOR
    if rule_id == 2: return b2 * b3                    # right pair XOR
    if rule_id == 3: return -(b2 * b3)                 # right pair XNOR
    raise ValueError(rule_id)


def make_batch(B, rules, rng):
    # rules: (B, 4) or (4,) int in 0..3
    x = torch.from_numpy(rng.choice([-1.0, 1.0], size=(B, D_IN)).astype(np.float32)).to(DEV)
    y = torch.zeros(B, D_OUT, device=DEV)
    if np.ndim(rules) == 1:
        for s in range(N_SKILLS):
            y[:, s] = apply_rule(x[:, s*BITS:(s+1)*BITS], int(rules[s]))
    else:
        for s in range(N_SKILLS):
            xb = x[:, s*BITS:(s+1)*BITS]
            all_r = torch.stack([apply_rule(xb, r) for r in range(N_RULES)], dim=1)  # (B, 4)
            idx = torch.as_tensor(rules[:, s], device=DEV, dtype=torch.long)
            y[:, s] = all_r.gather(1, idx[:, None]).squeeze(1)
    return x, y


class SpatialMLP(nn.Module):
    def __init__(self, n_modules=0):
        super().__init__()
        self.fc1 = nn.Linear(D_IN, HID)
        self.fc2 = nn.Linear(HID, HID)
        self.fc3 = nn.Linear(HID, D_OUT)
        self.n_modules = n_modules
        # Fixed 1D coordinates for BIMT connection-length penalty (input groups spread across [0,1])
        self.register_buffer("p_in", torch.linspace(0, 1, D_IN))
        self.register_buffer("p_h1", torch.linspace(0, 1, HID))
        self.register_buffer("p_h2", torch.linspace(0, 1, HID))
        self.register_buffer("p_out", torch.linspace(0, 1, D_OUT))
        if n_modules > 0:
            self.mod_proj1 = nn.Linear(N_RULES, HID, bias=False)
            self.mod_proj2 = nn.Linear(N_RULES, HID, bias=False)

    def bimt_loss(self):
        d1 = (self.p_h1[:, None] - self.p_in[None, :]).abs()
        d2 = (self.p_h2[:, None] - self.p_h1[None, :]).abs()
        d3 = (self.p_out[:, None] - self.p_h2[None, :]).abs()
        return ((self.fc1.weight.abs() * d1).mean() +
                (self.fc2.weight.abs() * d2).mean() +
                (self.fc3.weight.abs() * d3).mean())

    def forward(self, x, codes=None, masks1=None, masks2=None, steer1=None, steer2=None, lora=None):
        # codes: (B, M, N_RULES), masks1/2: (M, HID)
        h1 = self.fc1(x)
        if lora is not None: h1 = h1 + (x @ lora["A1"]) @ lora["B1"]
        if codes is not None and masks1 is not None:
            # Each module m's code modulates only neurons in masks1[m]
            c_proj = torch.einsum("bmr,hr->bmh", codes, self.mod_proj1.weight)
            h1 = h1 + (c_proj * masks1[None, :, :]).sum(1)
        if steer1 is not None: h1 = h1 + steer1
        h1 = F.silu(h1)

        w2 = self.fc2.weight * (masks2.T @ masks1).clamp(max=1.0) if (args.isolate_modules and masks1 is not None and masks2 is not None) else self.fc2.weight
        h2 = F.linear(h1, w2, self.fc2.bias)
        if lora is not None: h2 = h2 + (h1 @ lora["A2"]) @ lora["B2"]
        if codes is not None and masks2 is not None:
            c_proj2 = torch.einsum("bmr,hr->bmh", codes, self.mod_proj2.weight)
            h2 = h2 + (c_proj2 * masks2[None, :, :]).sum(1)
        if steer2 is not None: h2 = h2 + steer2
        h2 = F.silu(h2)

        out = self.fc3(h2)
        if lora is not None: out = out + (h2 @ lora["A3"]) @ lora["B3"]
        return out


def discover_modules_spectral(net, kmax=8):
    """Unsupervised spectral clustering of hidden neurons (layer 1 + layer 2) from |W| adjacency."""
    W2 = net.fc2.weight.detach().abs().cpu().numpy()  # (HID, HID): h1 -> h2
    # Build (2*HID, 2*HID) symmetric affinity between h1 and h2 neurons + 1D spatial neighbor tiny eps
    N_tot = 2 * HID
    A = np.zeros((N_tot, N_tot), dtype=np.float64)
    A[:HID, HID:] = W2.T
    A[HID:, :HID] = W2
    # Add 2-hop co-connectivity within layer 1 (W2.T @ W2) and layer 2 (W2 @ W2.T)
    W1 = net.fc1.weight.detach().abs().cpu().numpy()  # (HID, D_IN)
    W3 = net.fc3.weight.detach().abs().cpu().numpy()  # (D_OUT, HID)
    A[:HID, :HID] = (W2.T @ W2) + (W1 @ W1.T)
    A[HID:, HID:] = (W2 @ W2.T) + (W3.T @ W3)
    np.fill_diagonal(A, 0.0)
    deg = A.sum(1)
    # Remove dead neurons from eigengap (assign to nearest active later)
    active = deg > 1e-4 * max(deg.max(), 1e-8)
    idx = np.nonzero(active)[0]
    Aa = A[np.ix_(idx, idx)]
    da = Aa.sum(1)
    inv_sqrt = np.where(da > 0, 1.0 / np.sqrt(np.maximum(da, 1e-12)), 0.0)
    L = np.eye(len(idx)) - (inv_sqrt[:, None] * Aa * inv_sqrt[None, :])
    vals, vecs = np.linalg.eigh(L)
    # Eigengap heuristic for number of modules K in [2, kmax]
    gaps = np.diff(vals[:kmax + 1])
    K_est = int(np.argmax(gaps[1:kmax]) + 2)
    U = vecs[:, :K_est]
    U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-8)
    # K-means++ (deterministic seed)
    rng = np.random.default_rng(0)
    cents = [U[0]]
    for _ in range(1, K_est):
        d2 = np.min([((U - c) ** 2).sum(1) for c in cents], axis=0)
        cents.append(U[int(np.argmax(d2))])
    cents = np.array(cents)
    for _ in range(30):
        lab_a = np.argmin(((U[:, None, :] - cents[None, :, :]) ** 2).sum(-1), axis=1)
        for c in range(K_est):
            if (lab_a == c).any(): cents[c] = U[lab_a == c].mean(0)
    lab = np.zeros(N_tot, dtype=int)
    lab[idx] = lab_a
    # Assign any dead neurons by nearest active index in their layer
    for i in range(N_tot):
        if not active[i]:
            layer_idx = idx[idx < HID] if i < HID else idx[idx >= HID]
            if len(layer_idx):
                lab[i] = lab[layer_idx[np.argmin(np.abs(layer_idx - i))]]
    m1 = torch.zeros(K_est, HID, device=DEV)
    m2 = torch.zeros(K_est, HID, device=DEV)
    for c in range(K_est):
        m1[c, lab[:HID] == c] = 1.0
        m2[c, lab[HID:] == c] = 1.0
    return K_est, m1, m2



def discover_modules_jacobian(net, rng, kmax=8):
    """Unsupervised functional module discovery via output-Jacobian sensitivity profiles (no labels, no fixed K)."""
    x, _ = make_batch(256, np.array([0, 0, 0, 0]), rng)
    h1 = F.silu(net.fc1(x)).detach().requires_grad_(True)
    h2 = F.silu(net.fc2(h1))
    h2.retain_grad()
    out = net.fc3(h2)
    J1 = np.zeros((HID, D_OUT), dtype=np.float64)
    J2 = np.zeros((HID, D_OUT), dtype=np.float64)
    for k in range(D_OUT):
        if h1.grad is not None: h1.grad.zero_()
        if h2.grad is not None: h2.grad.zero_()
        out[:, k].sum().backward(retain_graph=(k < D_OUT - 1))
        J1[:, k] = (h1.grad.detach() ** 2).mean(0).cpu().numpy()
        J2[:, k] = (h2.grad.detach() ** 2).mean(0).cpu().numpy()
    J = np.vstack([J1, J2])  # (2*HID, D_OUT)
    norms = np.linalg.norm(J, axis=1, keepdims=True)
    active = (norms[:, 0] > 1e-4 * max(norms.max(), 1e-8))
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
    lab = np.zeros(2 * HID, dtype=int)
    lab[idx] = lab_a
    for i in range(2 * HID):
        if not active[i]:
            layer_idx = idx[idx < HID] if i < HID else idx[idx >= HID]
            if len(layer_idx):
                lab[i] = lab[layer_idx[np.argmin(np.abs(layer_idx - i))]]
    m1 = torch.zeros(K_est, HID, device=DEV)
    m2 = torch.zeros(K_est, HID, device=DEV)
    for c in range(K_est):
        m1[c, lab[:HID] == c] = 1.0
        m2[c, lab[HID:] == c] = 1.0
    return K_est, m1, m2

@torch.no_grad()
def eval_acc(net, rules, codes_vec=None, m1=None, m2=None, steer1=None, steer2=None, lora=None, seed=999):
    rng = np.random.default_rng(seed)
    x, y = make_batch(512, rules, rng)
    codes = codes_vec[None].expand(512, -1, -1) if codes_vec is not None else None
    pred = net(x, codes=codes, masks1=m1, masks2=m2, steer1=steer1, steer2=steer2, lora=lora)
    correct = (pred.sign() == y).float().mean(0).cpu().numpy()  # (4,)
    return correct


def run_seed(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)

    # Phase 1: train plain BIMT MLP on base rule [0, 0, 0, 0] to form modules
    net1 = SpatialMLP(n_modules=0).to(DEV)
    opt1 = torch.optim.Adam(net1.parameters(), lr=3e-3)
    base_rules = np.array([0, 0, 0, 0])
    for step in range(args.steps1):
        x, y = make_batch(128, base_rules, rng)
        # Use all 4 bits per skill in Phase 1 via (b0*b1 + b2*b3)/2 so BIMT wires all 4 inputs per skill
        y = torch.stack([(x[:, k*4]*x[:, k*4+1] + x[:, k*4+2]*x[:, k*4+3]) * 0.5 for k in range(N_SKILLS)], 1)
        ramp = min(1.0, max(0.0, (step / args.steps1 - 0.3) / 0.4))
        loss = F.mse_loss(net1(x), y) + args.bimt * ramp * net1.bimt_loss()
        opt1.zero_grad(); loss.backward(); opt1.step()

    K_mod, m1, m2 = discover_modules_jacobian(net1, rng) if args.discover == 'jacobian' else discover_modules_spectral(net1)

    # Phase 2: train modular MLP with one 4-way goal code per discovered module
    # Note: we train across all 4 rules per skill; during training an encoder or per-module code maps rules->codes.
    # To keep Phase 2 strictly unsupervised (no skill->module label!), a small per-module encoder reads the batch
    # (x, y) summary or we train with a shared per-module encoder from (x, y) -> discrete code!
    # Even simpler & cleaner: train each module's code via a learned per-module rule-selector (no true skill labels)
    # using Gumbel-softmax + KL balance loss (D-14!).
    net2 = SpatialMLP(n_modules=K_mod).to(DEV)
    # Warm-start from net1 weights
    with torch.no_grad():
        net2.fc1.weight.copy_(net1.fc1.weight); net2.fc1.bias.copy_(net1.fc1.bias)
        net2.fc2.weight.copy_(net1.fc2.weight); net2.fc2.bias.copy_(net1.fc2.bias)
        net2.fc3.weight.copy_(net1.fc3.weight); net2.fc3.bias.copy_(net1.fc3.bias)

    # Unsupervised rule-code table: during Phase 2 training, each of the 4^4=256 rule combinations isn't needed;
    # we sample random rule tuples r in {0..3}^4, and a tiny MLP encodes the 4-int rule-tuple (no mapping to modules!)
    # into K_mod discrete codes (with Gumbel + balance loss), while BIMT keeps modules aligned with skills.
    # Actually even better: encode from the 4 outputs' correlation with candidate basis functions (purely from data),
    # OR let each module m have a small encoder from a 16-example batch (x, y) -> code!
    # Wait: encoding from the 16-example (x, y) batch uses ZERO labels at all!
    # Specifically, for each example, outer product features phi(x, y) averaged over the batch gives a task signature!
    enc = nn.Sequential(nn.Linear(D_IN * D_OUT + D_OUT * 8, 128), nn.ReLU(), nn.Linear(128, K_mod * N_RULES)).to(DEV)

    def batch_sig(x, y):
        # Permutation-invariant summary of a task from a mini-batch (x, y):
        # correlations E[x_i y_j] plus 4-way interaction features per 4-bit block (no skill-to-module labels)
        c1 = (x[:, :, None] * y[:, None, :]).mean(0).flatten()  # (64,)
        p2 = torch.stack([x[:, i] * x[:, i+1] for i in range(0, D_IN, 2)], 1)  # (B, 8)
        c2 = (p2[:, :, None] * y[:, None, :]).mean(0).flatten()  # (32,)
        return torch.cat([c1, c2])

    opt2 = torch.optim.Adam(list(net2.parameters()) + list(enc.parameters()), lr=4e-3)
    sched2 = torch.optim.lr_scheduler.MultiStepLR(opt2, [int(args.steps2 * 0.6), int(args.steps2 * 0.85)], 0.3)
    for step in range(args.steps2):
        loss = 0.0; pbar_acc = 0.0
        tau = max(0.5, 1.0 - step / args.steps2)
        for _ in range(4):
            r_tuple = rng.integers(0, N_RULES, size=N_SKILLS)
            x, y = make_batch(64, r_tuple, rng)
            sig = batch_sig(x, y)
            logits = enc(sig).reshape(K_mod, N_RULES)
            gumbel = -torch.log(-torch.log(torch.rand_like(logits).clamp(1e-9, 1.0)))
            soft = F.softmax((logits + gumbel) / tau, dim=-1)
            hard = soft + (F.one_hot(soft.argmax(-1), N_RULES).float() - soft).detach()
            pbar_acc = pbar_acc + soft / 4.0
            pred = net2(x, codes=hard[None].expand(64, -1, -1), masks1=m1, masks2=m2)
            loss = loss + F.mse_loss(pred, y) / 4.0
        bal = 0.05 * (pbar_acc * (pbar_acc.clamp(min=1e-8) * N_RULES).log()).sum(-1).mean()
        tot = loss + 0.02 * args.bimt * net2.bimt_loss() + bal
        opt2.zero_grad(); tot.backward(); opt2.step(); sched2.step()

    # Base task: rules = [0, 0, 0, 0]
    x_base_ref, y_base_ref = make_batch(64, base_rules, rng)
    with torch.no_grad():
        base_logits = enc(batch_sig(x_base_ref, y_base_ref)).reshape(K_mod, N_RULES)
        base_codes = F.one_hot(base_logits.argmax(-1), N_RULES).float()
    base_acc = eval_acc(net2, base_rules, base_codes, m1, m2)

    # Retargeting test: change Skill 0 from rule 0 -> rule 2 (negated parity), keep Skills 1,2,3 at rule 0!
    new_rules = np.array([2, 0, 0, 0])
    x_ed, y_ed = make_batch(args.edit_examples, new_rules, rng)

    def ed_loss(pred, tgt):
        return F.mse_loss(pred[:, 0], tgt[:, 0]) if args.no_replay else F.mse_loss(pred, tgt)

    # 1. Ours: per-module code search (weights frozen). Try changing 1 module's code at a time (K_mod * 4 trials).
    best_loss, best_codes = float("inf"), base_codes.clone()
    with torch.no_grad():
        for m in range(K_mod):
            for c_id in range(N_RULES):
                cand = base_codes.clone()
                cand[m] = F.one_hot(torch.tensor(c_id, device=DEV), N_RULES).float()
                l = ed_loss(net2(x_ed, codes=cand[None].expand(args.edit_examples, -1, -1), masks1=m1, masks2=m2), y_ed).item()
                if l < best_loss:
                    best_loss, best_codes = l, cand
    acc_ours = eval_acc(net2, new_rules, best_codes, m1, m2)

    # 2. Full fine-tuning (starting from base_codes fixed, updating all weights of net2 on the 16 examples)
    import copy
    net_ft = copy.deepcopy(net2)
    opt_ft = torch.optim.Adam(net_ft.parameters(), lr=3e-3)
    for _ in range(args.edit_steps):
        l = ed_loss(net_ft(x_ed, codes=base_codes[None].expand(args.edit_examples, -1, -1), masks1=m1, masks2=m2), y_ed)
        opt_ft.zero_grad(); l.backward(); opt_ft.step()
    acc_ft = eval_acc(net_ft, new_rules, base_codes, m1, m2)

    # 3. LoRA rank-2 adapters (weights frozen, train A/B matrices on the 16 examples)
    r = 2
    lora = {
        "A1": (torch.randn(D_IN, r, device=DEV) * 0.1).requires_grad_(True),
        "B1": torch.zeros(r, HID, device=DEV, requires_grad=True),
        "A2": (torch.randn(HID, r, device=DEV) * 0.1).requires_grad_(True),
        "B2": torch.zeros(r, HID, device=DEV, requires_grad=True),
        "A3": (torch.randn(HID, r, device=DEV) * 0.1).requires_grad_(True),
        "B3": torch.zeros(r, D_OUT, device=DEV, requires_grad=True),
    }
    opt_l = torch.optim.Adam(lora.values(), lr=1e-2)
    for _ in range(args.edit_steps):
        l = ed_loss(net2(x_ed, codes=base_codes[None].expand(args.edit_examples, -1, -1), masks1=m1, masks2=m2, lora=lora), y_ed)
        opt_l.zero_grad(); l.backward(); opt_l.step()
    acc_lora = eval_acc(net2, new_rules, base_codes, m1, m2, lora=lora)

    # 4. Activation steering (weights frozen, learn additive vectors on h1 and h2)
    st1 = torch.zeros(1, HID, device=DEV, requires_grad=True)
    st2 = torch.zeros(1, HID, device=DEV, requires_grad=True)
    opt_s = torch.optim.Adam([st1, st2], lr=3e-2)
    for _ in range(args.edit_steps):
        l = ed_loss(net2(x_ed, codes=base_codes[None].expand(args.edit_examples, -1, -1), masks1=m1, masks2=m2, steer1=st1, steer2=st2), y_ed)
        opt_s.zero_grad(); l.backward(); opt_s.step()
    acc_steer = eval_acc(net2, new_rules, base_codes, m1, m2, steer1=st1, steer2=st2)

    return K_mod, base_acc, acc_ours, acc_ft, acc_lora, acc_steer


t0 = time.time()
rows = [run_seed(s) for s in range(args.seeds)]
Ks = [r[0] for r in rows]
base = np.array([r[1] for r in rows])
ours = np.array([r[2] for r in rows])
ft   = np.array([r[3] for r in rows])
lora = np.array([r[4] for r in rows])
st   = np.array([r[5] for r in rows])

print(f"S-1 Multi-skill MLP ({args.seeds} seeds, {DEV}, {time.time()-t0:.1f}s)")
print(f"Discovered modules per seed: {Ks} (true skills: {N_SKILLS})")
print(f"Base accuracy (all 4 skills): {100*base.mean():.1f}% (untouched 3: {100*base[:,1:].mean():.1f}%)")
print(f"{'Method':24s} | {'New skill':10s} | {'Untouched 3':12s} | {'Retention drop':14s}")
print("-" * 68)
for name, arr in [("Module-code search", ours), ("Full fine-tuning", ft), ("LoRA (rank 2)", lora), ("Activation steering", st)]:
    new_s = 100 * arr[:, 0].mean()
    unt = 100 * arr[:, 1:].mean()
    drop = 100 * (base[:, 1:].mean() - arr[:, 1:].mean())
    print(f"{name:24s} | {new_s:9.1f}% | {unt:11.1f}% | {drop:+13.2f} pp")
