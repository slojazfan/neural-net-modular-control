"""
T-2: Label-free part-quality check and automatic self-repair (covers R-3).

Checks any candidate partition P using ONLY unlabeled training targets (zero true tissue labels):
  1. For each part p, check whether its cell patterns across N=512 unlabeled targets can be represented
     by <= V discrete codes (reconstruction MSE <= tol).
  2. If a part p fails (MSE > tol):
     - Split test: cluster part p's active cells by 4-neighbour CMI / spatial connected components
       (re-using cmi_parts logic restricted to part p; silent cells assigned to nearest active sub-part centroid).
       Keep the split if it lowers reconstruction MSE.
     - Boundary repair: for any high-error active cell adjacent to another part q, move it to q if that
       reduces its residual error under part q's discrete codes.
  3. Repeat until all parts pass MSE <= tol or no repair improves total error.
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCALE_PATH = os.path.join(HERE, "../6_scale_up/levin_scale.py")


def load_world(world_args):
    ns = {}
    orig_argv = sys.argv
    sys.argv = ["levin_scale.py", "--quick"] + world_args
    try:
        src = open(SCALE_PATH).read().split('if __name__ == "__main__":')[0]
        exec(src, ns)
    finally:
        sys.argv = orig_argv
    return ns


def part_code_mse(Y_flat, cells, V):
    """Fit <= V discrete codes to Y_flat[:, cells] and return (mean_mse, per_cell_mse, code_ids)."""
    X = Y_flat[:, cells]
    if X.shape[1] == 0:
        return 0.0, np.zeros(0), np.zeros(len(Y_flat), dtype=int)
    uniq, inv_u = np.unique(np.round(X, 3), axis=0, return_inverse=True)
    if len(uniq) <= V:
        return 0.0, np.zeros(X.shape[1]), inv_u
    cents = [uniq[0]]
    for _ in range(1, V):
        d2 = np.min([((uniq - c) ** 2).mean(1) for c in cents], axis=0)
        cents.append(uniq[int(np.argmax(d2))])
    cents = np.array(cents)
    for _ in range(15):
        d2 = ((X[:, None, :] - cents[None, :, :]) ** 2).mean(2)
        lab = np.argmin(d2, axis=1)
        for v in range(V):
            if (lab == v).any():
                cents[v] = X[lab == v].mean(0)
    resid = (X - cents[lab]) ** 2
    return float(resid.mean()), resid.mean(0), lab


def split_part_cmi(Y, cells, H, W, cmi_fn):
    """Split a merged part using label-free CMI restricted to part p's cells."""
    mask = np.zeros(H * W, dtype=bool)
    mask[cells] = True
    # Zero out outside cells so CMI only sees active cells inside part p
    Y_sub = Y.copy()
    Y_sub[:, ~mask.reshape(H, W)] = 0.0
    sub_lab, k_sub = cmi_fn(Y_sub, thr=0.15)
    sub_lab = sub_lab.flatten()
    in_labs = np.unique(sub_lab[cells])
    if len(in_labs) < 2:
        return None
    return [cells[sub_lab[cells] == lid] for lid in in_labs if (sub_lab[cells] == lid).any()]


def quality_check_and_repair(lab_init, Y, H, W, V, cmi_fn, tol=0.005, max_rounds=10):
    """Label-free self-check & repair of a candidate partition P (zero true tissue labels)."""
    Y_flat = Y.reshape(len(Y), H * W)
    lab = lab_init.copy()
    _, lab = np.unique(lab, return_inverse=True)
    splits_done, moves_done = 0, 0

    for _ in range(max_rounds):
        changed = False
        parts = np.unique(lab)
        part_errs, part_codes, part_cell_errs = {}, {}, {}
        for p in parts:
            cells = np.nonzero(lab == p)[0]
            mse, cerr, cid = part_code_mse(Y_flat, cells, V)
            part_errs[p] = mse
            part_codes[p] = cid
            part_cell_errs[p] = (cells, cerr)

        # 1. Try boundary cell reassignment first (moves stolen active cells back to their true neighbour)
        L2 = lab.reshape(H, W)
        moved_any = False
        for p in parts:
            cells, cerr = part_cell_errs[p]
            if part_errs[p] <= tol:
                continue
            for bi in np.nonzero(cerr > tol)[0]:
                cell = cells[bi]
                y, x = cell // W, cell % W
                nbr_parts = {int(L2[y + dy, x + dx]) for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]
                             if 0 <= y + dy < H and 0 <= x + dx < W and L2[y + dy, x + dx] != p}
                if not nbr_parts:
                    continue
                best_q, best_err = p, float(cerr[bi])
                xc = Y_flat[:, cell]
                for q in nbr_parts:
                    cid_q = part_codes[q]
                    pred = np.zeros_like(xc)
                    for v in range(V):
                        m = (cid_q == v)
                        if m.any(): pred[m] = xc[m].mean()
                    err_q = float(((xc - pred) ** 2).mean())
                    if err_q < 0.25 * best_err:
                        best_q, best_err = q, err_q
                if best_q != p:
                    lab[cell] = best_q
                    L2[y, x] = best_q
                    moves_done += 1
                    moved_any = True
                    changed = True
        if moved_any:
            continue

        # 2. If a part still has MSE > tol, split it using local CMI
        worst_p = max(parts, key=lambda p: part_errs[p])
        if part_errs[worst_p] > tol:
            cells = np.nonzero(lab == worst_p)[0]
            groups = split_part_cmi(Y, cells, H, W, cmi_fn)
            if groups is not None and len(groups) >= 2:
                new_mse = sum(len(g) * part_code_mse(Y_flat, g, V)[0] for g in groups) / len(cells)
                if new_mse < 0.5 * part_errs[worst_p]:
                    for gi, g in enumerate(groups[1:], start=1):
                        lab[g] = int(lab.max()) + 1
                    splits_done += len(groups) - 1
                    changed = True
        if not changed:
            break

    _, lab = np.unique(lab, return_inverse=True)
    final_errs = [part_code_mse(Y_flat, np.nonzero(lab == p)[0], V)[0] for p in np.unique(lab)]
    return lab, splits_done, moves_done, float(np.mean(final_errs))


def corrupt_merge(true_lab, H, W, n_merges=2, seed=0):
    rng = np.random.default_rng(seed)
    lab = true_lab.copy()
    for _ in range(n_merges):
        L2 = lab.reshape(H, W)
        pairs = set()
        for y in range(H):
            for x in range(W):
                for dy, dx in [(0, 1), (1, 0)]:
                    ny, nx = y + dy, x + dx
                    if ny < H and nx < W and L2[y, x] != L2[ny, nx]:
                        a, b = int(L2[y, x]), int(L2[ny, nx])
                        pairs.add((min(a, b), max(a, b)))
        a, b = sorted(pairs)[int(rng.integers(0, len(pairs)))]
        lab[lab == b] = a
    _, lab = np.unique(lab, return_inverse=True)
    return lab


def corrupt_shift(true_lab, H, W, shift=1):
    """Shift the entire partition by `shift` cells (misaligned boundaries crossing active motifs)."""
    L2 = true_lab.reshape(H, W)
    shifted = np.roll(L2, shift=shift, axis=1)
    return shifted.flatten()


worlds = [
    ("square 3x3 (9 parts)", []),
    ("square 5x5 (25 parts)", ["--tissues", "25", "--side", "25"]),
    ("irregular seed 0", ["--irregular", "--world-seed", "0"]),
    ("irregular seed 1", ["--irregular", "--world-seed", "1"]),
]

t0 = time.time()
print(f"{'World':22s} | {'Condition':16s} | {'Before ARI (K)':16s} | {'After ARI (K)':16s} | {'Splits/Moves':12s} | {'Final MSE':9s}")
print("-" * 105)
for wname, wargs in worlds:
    ns = load_world(wargs)
    H, W, V, TIS, ari_fn = ns["H"], ns["W"], int(ns["MOT3"].shape[0]), ns["TIS"], ns["ari"]
    true_lab = TIS.flatten()
    rng = np.random.default_rng(42)
    G = ns["torch"].as_tensor(rng.integers(0, V, size=(512, int(TIS.max()) + 1)), dtype=ns["torch"].long)
    Y = ns["target"](G).cpu().numpy()

    # 1. Merged parts (-2)
    m_lab = corrupt_merge(true_lab, H, W, n_merges=2, seed=0)
    r_m, sp, mv, mse = quality_check_and_repair(m_lab, Y, H, W, V, ns["cmi_parts"])
    print(f"{wname:22s} | {'merged (-2)':16s} | {ari_fn(m_lab, true_lab):.3f} (K={len(np.unique(m_lab)):2d})   | {ari_fn(r_m, true_lab):.3f} (K={len(np.unique(r_m)):2d})   | {sp:2d} / {mv:3d}     | {mse:.5f}")

    # 2. Shifted / misaligned boundaries (+1 col)
    s_lab = corrupt_shift(true_lab, H, W, shift=1)
    r_s, sp, mv, mse = quality_check_and_repair(s_lab, Y, H, W, V, ns["cmi_parts"])
    print(f"{wname:22s} | {'shifted (+1col)':16s} | {ari_fn(s_lab, true_lab):.3f} (K={len(np.unique(s_lab)):2d})   | {ari_fn(r_s, true_lab):.3f} (K={len(np.unique(r_s)):2d})   | {sp:2d} / {mv:3d}     | {mse:.5f}")

    # 3. Raw target-cmi discovered parts
    cmi_lab, _ = ns["cmi_parts"](Y, thr=0.15)
    cmi_lab = cmi_lab.flatten()
    r_c, sp, mv, mse = quality_check_and_repair(cmi_lab, Y, H, W, V, ns["cmi_parts"])
    print(f"{wname:22s} | {'target-cmi raw':16s} | {ari_fn(cmi_lab, true_lab):.3f} (K={len(np.unique(cmi_lab)):2d})   | {ari_fn(r_c, true_lab):.3f} (K={len(np.unique(r_c)):2d})   | {sp:2d} / {mv:3d}     | {mse:.5f}")

print(f"\nTotal time: {time.time()-t0:.1f}s")
