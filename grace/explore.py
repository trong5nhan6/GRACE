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
def measured_step(sp, z, W, P, budget, xsub, E_ref, w_sub, w_all, amp, groups=None, cap=None, stride=1):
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
        e, p, zz, meas = [0.0], [0.0], z.copy(), [0]
        for j, u in enumerate(rem):
            zz[u] = 1
            p.append(p[-1] + P[u])
            if (j + 1) % stride == 0 or j == len(rem) - 1:      # stride > 1: measure every stride-th prefix only
                _set_site(sp, key, zz)
                e.append(max(drift() - d0, 0.0)); meas.append(j + 1); evals += 1
        if stride > 1 and len(meas) > 1:                         # linear interpolation in between
            e = np.interp(np.arange(len(p)), meas, e).tolist()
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


# ---------------------------------------------------------------------------------------------- 2b. RF on the MASKED model
#  (in place, so that it can be interleaved with the selection: select -> re-fit -> re-calibrate -> select ...)
_LIN = ('attn.proj.weight', 'attn.proj.bias', 'mlp.fc2.weight', 'mlp.fc2.bias')


class Snapshot:
    """original weights of every projection RF may change (restored before each method)."""
    def __init__(self, model):
        self.model = model
        self.s = {n: p.detach().clone() for n, p in model.named_parameters() if n.endswith(_LIN)}
        self.nobias = [lin for b in model.blocks for lin in (b.attn.proj, b.mlp.fc2) if lin.bias is None]

    @torch.no_grad()
    def restore(self):
        for lin in self.nobias:                              # biases RF had to create
            lin.bias = None
        for n, p in self.model.named_parameters():
            if n in self.s:
                p.data.copy_(self.s[n])


def clean_copy(model):
    """frozen copy of the full model without the UnitSpace hooks (RF targets)."""
    import copy
    m = copy.deepcopy(model)
    for mod in m.modules():
        mod._forward_pre_hooks.clear(); mod._forward_hooks.clear()
    return m.eval()


def _raise(*a):
    raise _Stop()


@torch.no_grad()
def refit_masked(sp, full, batches, amp, lam=1e-3, target='full', parts=('attn', 'mlp'), tok_w=None, img_w=None, beta=0.0):
    """Re-fit attn.proj / mlp.fc2 of sp.model IN PLACE for the mask currently set on sp (sp.set_mask(z, 'ridge')).
    Only the KEPT input channels get weights (removed ones are set to 0, so their fill no longer matters and the
    export is exact). target='full': the residual stream after the projection must match the FULL model's
    (student input, teacher target: errors of upstream blocks are absorbed); target='self': the projection must
    reproduce its ORIGINAL output on the pruned network's own activations (layer-wise reconstruction, as in
    SparseGPT / OBC / FLAP-style compensation). tok_w / img_w / beta: decision-aware row weights (DRF)."""
    m = sp.model
    dev = next(m.parameters()).device
    n_fit = 0
    for l in range(len(m.blocks)):
        bp, bf = m.blocks[l], full.blocks[l]
        for part in parts:
            key = (l, 'head' if part == 'attn' else 'mlp')
            lin = bp.attn.proj if part == 'attn' else bp.mlp.fc2
            K = sp._K.get(key) if (sp.keep is not None and key in sp._K) else torch.arange(lin.in_features, device=dev)
            if len(K) == 0:
                continue                                   # whole sublayer removed: its constant fill stays
            HtH, HtY = _accumulate(lin, bp, bf, part, m, full, batches, amp, K=K, target=target,
                                   tok_w=tok_w, img_w=img_w, beta=beta, key=key)
            b0 = lin.bias.data if lin.bias is not None else torch.zeros(lin.out_features, device=dev)
            W0 = torch.cat([lin.weight.data[:, K].T.double(), b0.double()[None]])
            reg = lam * HtH.diagonal()[:-1].mean()
            Wn = torch.linalg.solve(HtH + reg * torch.eye(HtH.shape[0], device=dev, dtype=torch.float64), HtY + reg * W0)
            Wfull = torch.zeros_like(lin.weight.data)
            Wfull[:, K] = Wn[:-1].T.to(Wfull.dtype)
            lin.weight.data.copy_(Wfull)
            if lin.bias is None:
                lin.bias = torch.nn.Parameter(Wn[-1].to(lin.weight.dtype))
            else:
                lin.bias.data.copy_(Wn[-1].to(lin.bias.dtype))
            n_fit += 1
    return n_fit


# ---------------------------------------------------------------------------------------------- 4. decision-aware weights
def decision_token_weights(full, batches, amp, k=4, seed=0, raw=False):
    """Sensitivity of the final embedding to every token position of the residual stream, per block:
         s_l[t] = E_x E_v || d(v . f(x)) / d x_l[t] ||^2      (v ~ N(0, I): JL estimate, k projections)
    for x_l = the stream after attention (key (l, 'head')) and after the MLP (key (l, 'mlp')) of block l.
    Late blocks of a CLS-pooled encoder are read almost only through the CLS token; matching the patch tokens there
    wastes the capacity of the closed-form compensation. Returns {key: (N_tok,) tensor, mean 1}."""
    g = torch.Generator().manual_seed(seed)
    acc = {}
    for x in batches:
        acts = {}
        hs = []
        for l, b in enumerate(full.blocks):
            hs.append(b.norm2.register_forward_pre_hook(lambda m, a, l=l: acts.__setitem__((l, 'head'), a[0])))
            hs.append(b.register_forward_hook(lambda m, a, o, l=l: acts.__setitem__((l, 'mlp'), o)))
        try:
            with torch.enable_grad(), amp():
                f = embed(full, x)
                keys = list(acts)
                for j in range(k):
                    v = torch.randn(f.shape, generator=g).to(f.device)
                    gr = torch.autograd.grad((v * f).sum(), [acts[q] for q in keys], retain_graph=j < k - 1)
                    for q, gq in zip(keys, gr):
                        acc[q] = acc.get(q, 0) + (gq.float() ** 2).sum(-1).sum(0).detach() / k
        finally:
            for h in hs:
                h.remove()
    if raw:                                    # un-normalised: comparable ACROSS blocks (sum over images)
        return {q: a.float() for q, a in acc.items()}
    return {q: (a / a.mean()).float() for q, a in acc.items()}


def _row_weights(cap_shape, key, tok_w, img_w, i0, beta):
    """(B, N) weights of the least-squares rows: (1-beta) + beta * token sensitivity, times image weights."""
    B, N = cap_shape
    w = torch.ones(B, N)
    if tok_w is not None and key in tok_w and beta > 0:
        t = tok_w[key].cpu()
        if len(t) == N:
            w = w * ((1 - beta) + beta * t)[None]
    if img_w is not None:
        w = w * torch.as_tensor(img_w[i0:i0 + B], dtype=torch.float32)[:, None]
    return w


def _accumulate(lin, bp, bf, part, m, full, batches, amp, K=None, target='full', tok_w=None, img_w=None, beta=0.0, key=None):
    """Gram matrices of the least-squares problem of one projection: inputs H (pruned stream, after the fill; columns K),
    targets Y (full model's residual stream minus the pruned residual entering the projection, / LayerScale)."""
    dev = next(m.parameters()).device
    g = _gamma(bp.ls1 if part == 'attn' else bp.ls2) if hasattr(bp, 'ls1') else None
    cap = {}
    hs = [lin.register_forward_pre_hook(lambda mod, a: cap.__setitem__('H', a[0])), lin.register_forward_hook(_raise)]
    lin_f = bf.attn.proj if part == 'attn' else bf.mlp.fc2
    if target == 'self':
        hs.append(lin.register_forward_pre_hook(lambda mod, a: cap.__setitem__('A', a[0]), prepend=True))
    elif part == 'attn':
        hs.append(bp.norm1.register_forward_pre_hook(lambda mod, a: cap.__setitem__('R', a[0])))
        hs.append(bf.norm2.register_forward_pre_hook(lambda mod, a: (cap.__setitem__('T', a[0]), _raise())))
    else:
        hs.append(bp.norm2.register_forward_pre_hook(lambda mod, a: cap.__setitem__('R', a[0])))
        hs.append(bf.register_forward_hook(lambda mod, a, o: (cap.__setitem__('T', o), _raise())))
    HtH, HtY, i0 = 0, 0, 0
    try:
        for x in batches:
            for mdl in ((m, full) if target == 'full' else (m,)):
                try:
                    with amp():
                        mdl.forward_features(x)
                except _Stop:
                    pass
            H = cap['H'].float()
            if K is not None:
                H = H[..., K]
            if target == 'full':
                Y = cap['T'].float() - cap['R'].float()
                if g is not None:
                    Y = Y / g
            else:
                Y = F.linear(cap['A'].float(), lin_f.weight.float(), None if lin_f.bias is None else lin_f.bias.float())
            w = _row_weights(H.shape[:2], key, tok_w, img_w, i0, beta).to(dev).sqrt()[..., None]
            i0 += H.shape[0]
            Ha = (torch.cat([H, torch.ones_like(H[..., :1])], -1) * w).reshape(-1, H.shape[-1] + 1)
            Y = (Y * w).reshape(-1, Y.shape[-1])
            tf32 = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            with torch.autocast(dev.type, enabled=False):
                HtH = HtH + (Ha.T @ Ha).double(); HtY = HtY + (Ha.T @ Y).double()
            torch.backends.cuda.matmul.allow_tf32 = tf32
    finally:
        for h in hs:
            h.remove()
    return HtH, HtY


# ---------------------------------------------------------------------------------------------- 5. TOBS
@torch.no_grad()
def tobs_prune(work, full, site_units, units, counts, batches, amp, lam=1e-3, tok_w=None, img_w=None, beta=0.0, target='full',
               swap=0, anchor=False):
    """Target-aware structured OBS ("student input, teacher target"), block by block, front to back.
    For each projection (attn.proj: heads, mlp.fc2: neuron groups) of the WORKING model (already pruned + compensated
    upstream), solve   min_W  sum_rows w_r || H_r W - Y_r ||^2 + lam ||W||^2   with H = the pruned network's own
    activations and Y = the FULL network's residual stream. Remove counts[site] unit groups greedily, each time the group
    whose removal increases the optimum least (exact structured OBS:  dE_g = tr(W_g^T [(G^-1)_gg]^-1 W_g)), with the
    exact optimal update of the remaining weights. Selection is therefore aware of what compensation can recover.
    `work`: clean copy of the model, modified in place (removed input channels get zero weights). Returns z (0/1 per unit).
    target='self': ablation (ZipLM / OBC-style objective): reproduce each projection's OWN original output on the pruned
    network's input instead of the full network's residual stream (same solver, same counts).
    swap > 0: after the greedy removal, exact swap local search (OSSCAR-style) on the same objective, at most `swap`
    improving exchanges (removed group <-> kept group) per site.
    anchor=True: the ridge shrinks the compensated weights towards the PRETRAINED weights instead of towards zero,
        min ||H W - Y||^2 + reg ||W - W0||^2   ->  same solver with B + reg W0 (MAP with a Gaussian prior centred at W0)."""
    dev = next(work.parameters()).device
    z = np.zeros(len(units))
    for l in range(len(work.blocks)):
        bp, bf = work.blocks[l], full.blocks[l]
        for part, kind in (('attn', 'head'), ('mlp', 'mlp')):
            key = (l, kind)
            lin = bp.attn.proj if part == 'attn' else bp.mlp.fc2
            G, B = _accumulate(lin, bp, bf, part, work, full, batches, amp, target=target, tok_w=tok_w, img_w=img_w, beta=beta, key=key)
            uis = site_units[key]
            idx = torch.stack([torch.arange(units[u].start, units[u].end) for u in uis])   # (n_g, d)
            n_rm = min(int(counts.get(key, 0)), len(uis))
            G, B = G.cpu(), B.cpu()
            if anchor:
                lin_f = bf.attn.proj if part == 'attn' else bf.mlp.fc2
                W0 = torch.cat([lin_f.weight.detach().double().T.cpu(),
                                (lin_f.bias.detach().double() if lin_f.bias is not None else torch.zeros(lin_f.out_features, dtype=torch.float64))[None].cpu()])
                B = B + lam * G.diagonal()[:-1].mean() * W0
            # the greedy OBS runs on the CPU: batched fp64 solvers are missing from some CUDA builds
            order, _, Ws = _greedy_obs(G, B, idx, n_rm, lam)
            if swap and 0 < n_rm < len(uis):
                order, Ws = _swap_refine(G, B, idx, order, lam, swap)
            for gi in order:
                z[uis[gi]] = 1
            if n_rm == len(uis):                                     # whole sublayer removed: optimal constant output
                Ws[:-1] = 0
            Ws = Ws.to(dev)
            lin.weight.data.copy_(Ws[:-1].T.to(lin.weight.dtype))
            if lin.bias is None:
                lin.bias = torch.nn.Parameter(Ws[-1].to(lin.weight.dtype))
            else:
                lin.bias.data.copy_(Ws[-1].to(lin.bias.dtype))
    return z


def _swap_refine(G, B, idx, removed, lam, max_swaps):
    """Exact swap local search for the structured least-squares selection (CPU, float64). Objective = increase of the
    ridge optimum when the channels of the removed groups are dropped:
        dE(R) = tr(B^T W) - tr(B_K^T A_KK^-1 B_K)      (K = kept channels incl. bias, A = G + reg I, W = A^-1 B)
              = tr(W_R^T [(A^-1)_RR]^-1 W_R)           (same value; the smaller of |K|, |R| is solved)
    Best-improvement exchanges of one removed and one kept group until none improves or max_swaps.
    Returns (removed groups, compensated weights Ws)."""
    C1 = G.shape[0]
    reg = lam * G.diagonal()[:-1].mean()
    A = G + reg * torch.eye(C1, dtype=torch.float64)
    M = torch.linalg.inv(A); W = M @ B; base = float((B * W).sum())
    allg = list(range(len(idx)))
    def chans(gs):
        return torch.cat([idx[g] for g in gs]) if gs else torch.zeros(0, dtype=torch.long)
    def cost(R):
        r = chans(R)
        if 2 * len(r) <= C1:
            L = torch.linalg.cholesky(M[r][:, r])
            return float((W[r] * torch.cholesky_solve(W[r], L)).sum())
        keep = torch.ones(C1, dtype=torch.bool); keep[r] = False; k = keep.nonzero().squeeze(1)
        L = torch.linalg.cholesky(A[k][:, k])
        return base - float((B[k] * torch.cholesky_solve(B[k], L)).sum())
    R = list(removed); cur = cost(R)
    for _ in range(max_swaps):
        K = [g for g in allg if g not in R]
        best = (cur * (1 - 1e-9), None)
        for i, r in enumerate(R):
            for a in K:
                c = cost(R[:i] + [a] + R[i + 1:])
                if c < best[0]:
                    best = (c, (i, a))
        if best[1] is None:
            break
        i, a = best[1]; R[i] = a; cur = best[0]
    keep = torch.ones(C1, dtype=torch.bool); keep[chans(R)] = False; k = keep.nonzero().squeeze(1)
    Ws = torch.zeros_like(B)
    Ws[k] = torch.linalg.solve(A[k][:, k], B[k])
    return R, Ws


def _greedy_obs(G, B, idx, n_rm, lam, on_step=None):
    """greedy structured OBS on one projection (CPU, float64). G, B: Gram matrices with the bias row last;
    idx: (n_g, d) input channels of each unit group. Returns (order of removed groups, error increase after each
    removal, compensated weights Ws (C+1, D)). on_step(Ws), if given, is called before the first removal and after each."""
    C = G.shape[0] - 1
    reg = lam * G.diagonal()[:-1].mean()
    Ginv = torch.linalg.inv(G + reg * torch.eye(C + 1, dtype=torch.float64))
    Ws = Ginv @ B
    alive, order, inc = list(range(len(idx))), [], []
    if on_step is not None:
        on_step(Ws)
    for _ in range(n_rm):
        I = idx[alive]
        S = Ginv[I[:, :, None], I[:, None, :]]
        Wg = Ws[I]
        dE = (Wg * torch.linalg.solve(S, Wg)).sum((1, 2))
        j = int(torch.argmin(dE)); gi = alive[j]; c = idx[gi]
        Sinv = torch.linalg.inv(Ginv[c][:, c])
        Ws = Ws - Ginv[:, c] @ (Sinv @ Ws[c])
        Ginv = Ginv - Ginv[:, c] @ Sinv @ Ginv[c]
        Ws[c] = 0
        order.append(gi); inc.append(float(dE[j])); alive.pop(j)
        if on_step is not None:
            on_step(Ws)
    return order, inc, Ws


@torch.no_grad()
def tobs_curves(full, site_units, units, batches, amp, lam=1e-3, tok_w=None, scale=None, fit='weighted', score_batches=None):
    """Pass 1 of TOBS-global: for every site of the UNPRUNED model, the compensated error curve
         E_s(n) = increase of the least-squares optimum when n unit groups are removed greedily (structured OBS)
    measured in the residual stream (rows weighted by tok_w[key] if given) and multiplied by scale[key] if given.
    With tok_w = the embedding's per-token sensitivity and scale = its mean, E_s(n) is a first-order estimate of
    the damage to the final embedding AFTER compensation -> comparable across sites (allocation by a knapsack).
    fit='weighted' (round 3, 'g'): the OBS fit itself uses the weighted rows. At late blocks the embedding reads ~only the
        CLS token -> ~1 row per image for thousands of weights: the fit interpolates the calibration rows and the
        in-sample curve is ~0 (whole late sublayers look free to remove).
    fit='plain' ('gc', 'gho'): order + compensated weights from the UNWEIGHTED fit (exactly what the pruning pass does),
        the error of those weights scored with the weighted rows, on `score_batches` (held-out images) if given, else on
        the fitting images. Score = e(W_n) - e(W_0), e(W) = tr(W^T G_s W) - 2 tr(W^T B_s) (the constant cancels).
    Returns {key: (order, curve)} with curve[0] = 0, length n_g + 1."""
    work = clean_copy(full)
    out = {}
    for l in range(len(work.blocks)):
        bp, bf = work.blocks[l], full.blocks[l]
        for part, kind in (('attn', 'head'), ('mlp', 'mlp')):
            key = (l, kind)
            lin = bp.attn.proj if part == 'attn' else bp.mlp.fc2
            tw = {key: tok_w[key]} if tok_w is not None else None
            uis = site_units[key]
            idx = torch.stack([torch.arange(units[u].start, units[u].end) for u in uis])
            if fit == 'weighted':
                G, B = _accumulate(lin, bp, bf, part, work, full, batches, amp, target='full', tok_w=tw, beta=1.0 if tw else 0.0, key=key)
                order, inc, _ = _greedy_obs(G.cpu(), B.cpu(), idx, len(uis), lam)
                c = np.concatenate([[0.0], np.cumsum(np.maximum(inc, 0.0))])
            else:
                G, B = _accumulate(lin, bp, bf, part, work, full, batches, amp, target='full', key=key)
                Gs, Bs = _accumulate(lin, bp, bf, part, work, full, score_batches or batches, amp, target='full',
                                     tok_w=tw, beta=1.0 if tw else 0.0, key=key)
                Gs, Bs = Gs.cpu(), Bs.cpu()
                e = []
                score = lambda W: e.append(float((W * (Gs @ W)).sum() - 2 * (W * Bs).sum()))
                order, _, _ = _greedy_obs(G.cpu(), B.cpu(), idx, len(uis), lam, on_step=score)
                c = np.array(e) - e[0]
            out[key] = ([uis[i] for i in order], c * (float(scale[key]) if scale is not None else 1.0))
    del work
    return out
