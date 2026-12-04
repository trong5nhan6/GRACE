"""Candidate improvements of GRACE (explored in scripts/run_explore.py). All label-free and training-free.

1. Measured allocation (GRACE-MA). First-order costs are accurate for small removals (Spearman 0.7-0.8) but the
   global knapsack, which adds per-unit costs, misses the NON-linear growth of the drift when many units of the same
   site are removed (the ridge fill of a unit is computed with all other units of its site still present). Real runs
   show the failure: at 60% the knapsack empties the MLPs of the first layers and R@1 collapses.
   GRACE-MA keeps the first-order costs only to ORDER the units inside a site and MEASURES, for every site s and every
   prefix length n, the margin-weighted embedding drift when the first n remaining units of s are removed (all other
   sites at the current model, ridge fill, current statistics). The allocation across sites is then a
   multiple-choice knapsack over these measured curves (exact within a site, additive across sites).

2. Output re-fitting (RF). After pruning, the projections that write into the residual stream (attn.proj, mlp.fc2)
   of every block are re-fitted in closed form, block by block, so that the block output of the PRUNED network
   matches the block output of the FULL network on the unlabelled calibration images:
        min_W || H W + R - T ||^2 + lam ||W - W0||^2
   H: input of the projection in the pruned model, R: residual stream entering it, T: full-model target.
   Upstream errors are absorbed downstream instead of compounding (SparseGPT/OBC-style solvers reconstruct each
   layer's OWN output; here the target is the full model's residual stream).

3. Embedding alignment (EA). A closed-form linear map M on the final embedding,
        min_M || E_pruned M - E_full ||^2 + lam ||M - I||^2   (split A), then L2-normalise;
   adds D^2 parameters (~0.7% of a ViT-B), which are charged to the method.
"""
import numpy as np
import torch
import torch.nn.functional as F
from .units import embed
from .solve import allocate_prefixes


# ---------------------------------------------------------------------------------------------- 1. measured allocation
def _set_site(sp, key, z):
    """Re-define the removed/kept channels (and the ridge map) of ONE site for mask z, leaving the others untouched."""
    dev = next(sp.model.parameters()).device
    C = dict(((l, k), m) for l, k, m in sp.sites)[key].in_features
    R = sorted(c for u in sp.site_units[key] if z[u] > 0.5 for c in range(sp.units[u].start, sp.units[u].end))
    Rt = torch.tensor(R, dtype=torch.long, device=dev)
    Kt = torch.tensor(sorted(set(range(C)) - set(R)), dtype=torch.long, device=dev)
    sp._R[key], sp._K[key] = Rt, Kt
    if len(Rt) and len(Kt):
        sp._Th[key] = sp._theta(key, Kt, Rt)
    else:
        sp._Th.pop(key, None)


@torch.no_grad()
def measured_step(sp, z, W, P, budget, xsub, E_ref, w_sub, w_all, amp, groups=None, cap=None):
    """One stage of GRACE-MA: remove >= budget params in total (z: already removed units, kept removed).
    W: (N_A, U) first-order costs at the current model (ordering inside sites only).
    xsub: list of image batches (on device), E_ref: their full-model embeddings (device), w_sub: their margin weights.
    cap: trust region (max fraction of a site's params removed, + one unit), None = unconstrained."""
    z = np.asarray(z, dtype=np.float64).copy()
    need = budget - float(P @ z)
    if need <= 0:
        return z, dict(evals=0)
    score = (w_all[:, None] * W ** 2).sum(0) / w_all.sum() / P            # first-order cost per parameter
    wt = torch.as_tensor(w_sub, dtype=torch.float32, device=E_ref.device)

    def drift():
        with amp():
            E = torch.cat([embed(sp.model, x) for x in xsub]).float()
        return float((wt * ((E - E_ref) ** 2).sum(1)).sum() / wt.sum())

    sp.set_mask(z, 'ridge')
    d0, evals = drift(), 1
    curves = []
    for key, uis in sp.site_units.items():
        rem = sorted([u for u in uis if z[u] < 0.5], key=lambda u: score[u])
        e, p, zz = [0.0], [0.0], z.copy()
        for u in rem:
            zz[u] = 1
            _set_site(sp, key, zz)
            e.append(max(drift() - d0, 0.0)); p.append(p[-1] + P[u]); evals += 1
        _set_site(sp, key, z)
        tot, done = P[uis].sum(), P[uis] @ z[uis]
        curves.append((rem, np.array(e), np.array(p), tot, done, P[uis].max()))
    sp.clear_mask()

    def truncated(c):
        out = []
        for rem, e, p, tot, done, umax in curves:
            n = len(p) if c is None or c >= 1 else int(np.searchsorted(p, max(c * tot + umax, done) - done + 1e-6, 'right'))
            out.append((rem, e[:max(n, 1)], p[:max(n, 1)]))
        return out
    while True:
        tr = truncated(cap)
        if sum(p[-1] for _, _, p in tr) >= need or cap is None or cap >= 1:
            break
        cap = min(1.0, cap + 0.05)                                         # infeasible: widen the trust region
    ns = allocate_prefixes([e for _, e, _ in tr], [p for _, _, p in tr], need)
    for (rem, _, _), n in zip(tr, ns):
        z[rem[:n]] = 1
    return z, dict(evals=evals, cap=cap)


# ---------------------------------------------------------------------------------------------- 2. output re-fitting
class _Stop(Exception):
    pass


def _gamma(ls):
    g = getattr(ls, 'gamma', None)
    return None if g is None else g.detach().float()


@torch.no_grad()
def refit_outputs(pm, full, batches, amp, lam=1e-3, parts=('attn', 'mlp'), log=None):
    """Closed-form, block-by-block re-fitting of attn.proj / mlp.fc2 of the exported pruned model pm (timm ViT blocks)
    so that its residual stream matches the FULL model's after every block. batches: list of image batches (device)."""
    dev = next(pm.parameters()).device
    n_fit = 0
    for l in range(len(pm.blocks)):
        bp, bf = pm.blocks[l], full.blocks[l]
        for part in parts:
            lin = getattr(getattr(bp, 'attn' if part == 'attn' else 'mlp'), 'proj' if part == 'attn' else 'fc2', None)
            if lin is None or not hasattr(bp, 'norm2') or lin.weight.shape[1] == 0:
                continue                                                   # whole sublayer removed / unknown block
            g = _gamma(bp.ls1 if part == 'attn' else bp.ls2) if hasattr(bp, 'ls1') else None
            cap = {}
            hs = [lin.register_forward_pre_hook(lambda m, a: cap.__setitem__('H', a[0]))]
            if part == 'attn':
                hs.append(bp.norm1.register_forward_pre_hook(lambda m, a: cap.__setitem__('R', a[0])))
                hs.append(lin.register_forward_hook(lambda m, a, o: (_ for _ in ()).throw(_Stop())))
                hs.append(bf.norm2.register_forward_pre_hook(lambda m, a: (cap.__setitem__('T', a[0]), (_ for _ in ()).throw(_Stop()))[1]))
            else:
                hs.append(bp.norm2.register_forward_pre_hook(lambda m, a: cap.__setitem__('R', a[0])))
                hs.append(lin.register_forward_hook(lambda m, a, o: (_ for _ in ()).throw(_Stop())))
                hs.append(bf.register_forward_hook(lambda m, a, o: (cap.__setitem__('T', o), (_ for _ in ()).throw(_Stop()))[1]))
            HtH, HtY = 0, 0
            try:
                for x in batches:
                    for mdl in (pm, full):
                        try:
                            with amp():
                                mdl.forward_features(x)
                        except _Stop:
                            pass
                    H, R, T = cap['H'].float(), cap['R'].float(), cap['T'].float()
                    Y = T - R
                    if g is not None:
                        Y = Y / g
                    if hasattr(lin, 'pos_bias'):
                        Y = Y - lin.pos(H.shape[1]).float()
                    Ha = torch.cat([H, torch.ones_like(H[..., :1])], -1).reshape(-1, H.shape[-1] + 1)
                    Y = Y.reshape(-1, Y.shape[-1])
                    tf32 = torch.backends.cuda.matmul.allow_tf32
                    torch.backends.cuda.matmul.allow_tf32 = False
                    with torch.autocast(dev.type, enabled=False):
                        HtH = HtH + (Ha.T @ Ha).double(); HtY = HtY + (Ha.T @ Y).double()
                    torch.backends.cuda.matmul.allow_tf32 = tf32
            finally:
                for h in hs:
                    h.remove()
            W0 = torch.cat([lin.weight.data.T.double(),
                            (lin.bias.data if lin.bias is not None else torch.zeros(lin.weight.shape[0], device=dev)).double()[None]])
            reg = lam * HtH.diagonal()[:-1].mean()
            A = HtH + reg * torch.eye(HtH.shape[0], device=dev, dtype=torch.float64)
            Wn = torch.linalg.solve(A, HtY + reg * W0)
            lin.weight.data.copy_(Wn[:-1].T.to(lin.weight.dtype))
            if lin.bias is None:
                lin.bias = torch.nn.Parameter(Wn[-1].to(lin.weight.dtype))
            else:
                lin.bias.data.copy_(Wn[-1].to(lin.bias.dtype))
            n_fit += 1
    if log:
        log(f'    re-fitted {n_fit} projections')
    return pm


# ---------------------------------------------------------------------------------------------- 3. embedding alignment
def fit_alignment(E_p, E_f, lam=1e-2):
    """closed-form M with E_p M ~ E_f, shrunk towards the identity."""
    E_p, E_f = E_p.double(), E_f.double()
    D = E_p.shape[1]
    G = E_p.T @ E_p
    reg = lam * G.diagonal().mean()
    I = torch.eye(D, dtype=torch.float64)
    return torch.linalg.solve(G + reg * I, E_p.T @ E_f + reg * I).float()


def apply_alignment(E, M):
    return F.normalize(E @ M, dim=-1)
