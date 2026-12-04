"""Budgeted unit selection.

Cost model (used consistently everywhere, see the tightness check in run_grace.py):
   the first-order drift of the normalised embedding of image i when the set z is removed is
        d_i(z)^2  ~=  sum_u z_u w[i,u]^2                      (sum-of-squares / independent effects)
   which is linear in z, so selection is a 0-1 knapsack.
   (The triangle-inequality model d_i <= sum_u z_u w[i,u] is a looser upper bound; run_grace.py
    reports the rank correlation of both against the true drift.)

Margin weights: a decision of image i is provably unchanged if its drift stays below
   tau_proto_i = (s1 - s2) / 2          nearest fixed prototype (|s' - s| <= d_i for unit vectors)
   tau_retr_i  = (s1 - s2) / 4          nearest gallery item, gallery also compressed
                                         (needs 2 d_q + d_g1 + d_g < s1 - s2; all drifts <= tau)
               = (s1 - s2) / 2          gallery kept at the full model
so we minimise  sum_i d_i(z)^2 / tau_i^2  (the squared drift in units of each image's own slack).
"""
import numpy as np
import torch
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csr_matrix, hstack, identity


def top2_margin(Eq, Ek):
    """margin between best and second-best similarity of each query (rows of Eq) against keys Ek."""
    t = (Eq @ Ek.T).topk(2, dim=1).values
    return (t[:, 0] - t[:, 1]).double()


def decision_slack(E_A, protos, E_gal, gallery_compressed=True, objective='both'):
    """Per-image drift slack tau_i (see module docstring) for the label-free decisions."""
    tau_p = top2_margin(E_A, protos) / 2
    tau_r = top2_margin(E_A, E_gal) / (4 if gallery_compressed else 2)
    if objective == 'proto':
        return tau_p.numpy()
    if objective == 'retrieval':
        return tau_r.numpy()
    return torch.minimum(tau_p, tau_r).numpy()


def margin_weights(tau, floor_q=0.1):
    """1 / tau^2, with tau floored at its floor_q quantile (images on the boundary do not dominate)."""
    tau = np.asarray(tau, dtype=np.float64)
    return 1.0 / np.maximum(tau, np.quantile(tau, floor_q)) ** 2


def site_caps(groups, params, cap, fixed=None):
    """Trust region around the uniform allocation: in every site (group of units, e.g. the heads of one layer or
    the MLP of one layer) at most a fraction `cap` of its parameters may be removed (never below what `fixed`
    already removes there). Returns a LinearConstraint for milp, in the space of the first U variables."""
    g = np.asarray(groups); c = np.asarray(params, dtype=np.float64)
    sites = np.unique(g)
    rows, his = [], []
    for s in sites:
        m = g == s
        tot = c[m].sum()
        done = 0.0 if fixed is None else c[m & (np.asarray(fixed) > 0.5)].sum()
        rows.append(np.where(m, c / tot, 0.0))
        his.append(max(cap + c[m].max() / tot, done / tot) + 1e-9)     # + one unit: units are discrete
    return csr_matrix(np.array(rows)), np.array(his)


def solve_budget(L, params, budget, weights=None, cvar_alpha=None, fixed=None, time_limit=60, groups=None, cap=None, _caps=None):
    """Remove >= budget params while minimising risk.
    L: (N,U) per-image load of each unit (squared first-order drift).
    cvar_alpha=None -> minimise the weighted mean load (exact 0-1 knapsack, HiGHS);
    cvar_alpha in (0,1] -> minimise CVaR_alpha of the per-image load (Rockafellar-Uryasev).
    fixed: units already removed (forced to 1).
    groups + cap: remove at most a fraction cap of the parameters of every group (site) -> trust region around the
    uniform allocation, where the first-order costs stay valid (cap = budget fraction: uniform per site)."""
    L = np.asarray(L, dtype=np.float64); c = np.asarray(params, dtype=np.float64)
    N, U = L.shape
    w = np.ones(N) if weights is None else np.asarray(weights, dtype=np.float64)
    lb_z = np.zeros(U) if fixed is None else (np.asarray(fixed) > 0.5).astype(float)
    Cb = csr_matrix(c[None] / c.sum())
    lo, hi = budget / c.sum(), (budget + c.max()) / c.sum()
    if groups is not None and cap is not None and cap < 1:
        z, info = solve_budget(L, params, budget, weights, cvar_alpha, fixed, time_limit, _caps=site_caps(groups, c, cap, fixed))
        while z is None and cap < 1:                  # infeasible (very coarse sites): widen the trust region
            cap = min(1.0, cap + 0.05)
            z, info = solve_budget(L, params, budget, weights, cvar_alpha, fixed, time_limit, _caps=site_caps(groups, c, cap, fixed))
        if z is None:
            return solve_budget(L, params, budget, weights, cvar_alpha, fixed, time_limit)
        info['cap'] = cap
        return z, info
    extra = [_caps] if _caps is not None else []
    if not cvar_alpha:
        obj = (w[:, None] * L).sum(0) / w.sum()
        res = milp(obj, constraints=[LinearConstraint(Cb, lo, hi)] + [LinearConstraint(G, -np.inf, gh) for G, gh in extra],
                   bounds=Bounds(lb_z, np.ones(U)), integrality=np.ones(U),
                   options=dict(time_limit=time_limit, mip_rel_gap=1e-4))
        if res.x is None:
            return None, dict(status=res.message)
        return np.round(res.x), dict(obj=res.fun, gap=getattr(res, 'mip_gap', None))
    Lw = L * w[:, None] / w.mean()
    obj = np.concatenate([np.zeros(U), np.full(N, 1.0 / (cvar_alpha * N)), [1.0]])
    C1 = hstack([csr_matrix(Lw), -identity(N, format='csr'), csr_matrix(-np.ones((N, 1)))])
    C2 = hstack([Cb, csr_matrix((1, N + 1))])
    res = milp(obj, constraints=[LinearConstraint(C1, -np.inf, 0), LinearConstraint(C2, lo, hi)]
               + [LinearConstraint(hstack([G, csr_matrix((G.shape[0], N + 1))]), -np.inf, gh) for G, gh in extra],
               bounds=Bounds(np.concatenate([lb_z, np.zeros(N), [-np.inf]]), np.concatenate([np.ones(U), np.full(N, np.inf), [np.inf]])),
               integrality=np.concatenate([np.ones(U), np.zeros(N + 1)]),
               options=dict(time_limit=time_limit, mip_rel_gap=1e-3))
    if res.x is None:
        return None, dict(status=res.message)
    return np.round(res.x[:U]), dict(obj=res.fun, gap=getattr(res, 'mip_gap', None))


def greedy_by_score(score, params, budget):
    """Remove units in increasing order of score (e.g. importance per parameter) until >= budget."""
    c = np.asarray(params, dtype=np.float64)
    z, tot = np.zeros(len(c)), 0.0
    for u in np.argsort(np.asarray(score), kind='stable'):
        if tot >= budget:
            break
        z[u], tot = 1, tot + c[u]
    return z


def random_units(params, budget, seed=0):
    return greedy_by_score(np.random.default_rng(seed).random(len(params)), params, budget)


def allocate_prefixes(errs, pars, budget, time_limit=60):
    """Choose, for every site s, how many units n_s of its (pre-ordered) removal sequence to drop,
    minimising sum_s errs[s][n_s] subject to sum_s pars[s][n_s] >= budget  (multiple-choice knapsack).
    errs[s], pars[s]: arrays of length n_units(s)+1 (index 0 = nothing removed). Returns [n_s]."""
    sizes = [len(e) for e in errs]
    obj = np.concatenate(errs).astype(np.float64)
    pv = np.concatenate(pars).astype(np.float64)
    V = len(obj)
    rows, cols = [], []
    o = 0
    for s, n in enumerate(sizes):
        rows += [s] * n; cols += list(range(o, o + n)); o += n
    one = csr_matrix((np.ones(V), (rows, cols)), shape=(len(sizes), V))
    res = milp(obj / max(obj.max(), 1e-30),
               constraints=[LinearConstraint(one, 1, 1), LinearConstraint(csr_matrix(pv[None] / pv.max()), budget / pv.max(), np.inf)],
               bounds=Bounds(0, 1), integrality=np.ones(V), options=dict(time_limit=time_limit, mip_rel_gap=1e-4))
    x = np.round(res.x)
    out, o = [], 0
    for n in sizes:
        out.append(int(np.argmax(x[o:o + n]))); o += n
    return out
