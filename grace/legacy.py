"""LEGACY (round 1, used only by the CPU proof-of-concept scripts in poc/).
The main pipeline uses grace/solve.py. Kept so that the logged PoC results stay reproducible.

Unit selection as a risk-constrained knapsack MILP (CVaR inner approximation).

Margin lemma (retrieval, query and gallery both compressed, unit-norm embeddings):
   top-1 of query q is unchanged if  2 d_q + d_g1 + d_g2 < m_q,   m_q = s(q,g1) - s(q,g2)
   (competitor restricted to the runner-up g2).
Predicted drift  d_i(z) = kappa * sum_u w[i,u] z_u   (triangle inequality on first-order effects),
so the load of query q is linear in z:   L_q(z) = kappa * a_q . z,   a_q = 2 w_q + w_g1 + w_g2.

We want  P_i[ L_i(z) > m_i ] <= alpha  and maximal removed parameters. The exact chance
constraint needs one binary per image; we use its CVaR inner approximation (Rockafellar-Uryasev):
   t + 1/(alpha N) sum_i s_i <= 0,   s_i >= L_i(z) - m_i - t,  s_i >= 0
Any feasible z satisfies the empirical chance constraint. Only z is integer -> HiGHS solves it fast.
"""
import numpy as np
import torch
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csr_matrix, hstack, vstack, identity


def neighbours(E):
    """top-2 neighbours (leave-one-out) and margins for unit-norm embeddings E (N, D)."""
    S = E @ E.T
    S.fill_diagonal_(-2)
    top = S.topk(2, dim=1)
    return top.indices, (top.values[:, 0] - top.values[:, 1])


def retrieval_loads(W, nn_idx):
    """a_q = 2 w_q + w_g1 + w_g2   (N, U)"""
    return 2 * W + W[nn_idx[:, 0]] + W[nn_idx[:, 1]]


def image_thresholds(nn_idx, margins, rho=4.0):
    """Per-image drift budget tau_i = min over queries q with i in {q, g1(q), g2(q)} of m_q / rho.
    If every image satisfies d_i <= tau_i then 2 d_q + d_g1 + d_g2 <= m_q for all q (rho=4)."""
    N = len(margins)
    tau = torch.full((N,), float('inf'), dtype=torch.float64)
    m = margins.double() / rho
    for col in [torch.arange(N), nn_idx[:, 0], nn_idx[:, 1]]:
        tau.scatter_reduce_(0, col, m, reduce='amin')
    return tau


def solve_cvar(A, margins, params, alpha, kappa=1.0, time_limit=60, max_frac=None):
    """A: (N,U) loads, margins: (N,), params: (U,). Returns (z in {0,1}^U, info)."""
    A = np.asarray(A, dtype=np.float64) * kappa
    m = np.asarray(margins, dtype=np.float64)
    c = np.asarray(params, dtype=np.float64)
    # drop images that stay certified even if every unit is removed (constraint never binds)
    active = A.sum(1) > m
    A, m = A[active], m[active]
    N_all, N, U = len(margins), A.shape[0], A.shape[1]
    if N == 0:
        return np.ones(U), dict(status='trivial', removed=c.sum(), gap=0.0, dual_bound=None)
    # variables: [z (U) | s (N) | t (1)]
    obj = np.concatenate([-c / c.sum(), np.zeros(N), [0.0]])
    # A z - s - t <= m
    C1 = hstack([csr_matrix(A), -identity(N, format='csr'), csr_matrix(-np.ones((N, 1)))])
    # t + 1/(alpha N_all) sum s <= 0   (inactive images have s = 0)
    C2 = csr_matrix(np.concatenate([np.zeros(U), np.full(N, 1.0 / (alpha * N_all)), [1.0]])[None])
    cons = [LinearConstraint(C1, -np.inf, m), LinearConstraint(C2, -np.inf, 0.0)]
    if max_frac is not None:   # optional parameter budget cap (for building a ladder)
        C3 = csr_matrix(np.concatenate([c, np.zeros(N + 1)])[None])
        cons.append(LinearConstraint(C3, -np.inf, max_frac * c.sum()))
    lb = np.concatenate([np.zeros(U), np.zeros(N), [-np.inf]])
    ub = np.concatenate([np.ones(U), np.full(N, np.inf), [np.inf]])
    integ = np.concatenate([np.ones(U), np.zeros(N + 1)])
    res = milp(obj, constraints=cons, bounds=Bounds(lb, ub), integrality=integ,
               options=dict(time_limit=time_limit, mip_rel_gap=1e-3))
    z = np.round(res.x[:U]) if res.x is not None else np.zeros(U)
    info = dict(status=res.message, removed=float(c @ z),
                gap=getattr(res, 'mip_gap', None), dual_bound=getattr(res, 'mip_dual_bound', None))
    return z, info


def greedy_by_mean_cost(W, params, budget):
    """Margin-agnostic baseline: remove units with the lowest average cost per parameter
    (global importance ranking, as in most training-free pruning) until `budget` params are removed."""
    W = np.asarray(W); c = np.asarray(params, dtype=np.float64)
    order = np.argsort(W.mean(0) / c)
    z, tot = np.zeros(len(c)), 0.0
    for u in order:
        if tot >= budget:
            break
        z[u], tot = 1, tot + c[u]
    return z


def random_units(params, budget, seed=0):
    c = np.asarray(params, dtype=np.float64)
    order = np.random.default_rng(seed).permutation(len(c))
    z, tot = np.zeros(len(c)), 0.0
    for u in order:
        if tot >= budget:
            break
        z[u], tot = 1, tot + c[u]
    return z


# ---------------------------------------------------------------- round-1 leave-one-out metrics
def top1(E_q, E_g, same_set=True):
    S = E_q @ E_g.T
    if same_set:
        S.fill_diagonal_(-2)
    return S.argmax(1)


def agreement(E_full, E_comp):
    """fraction of queries whose (leave-one-out) top-1 neighbour is unchanged."""
    return (top1(E_full, E_full) == top1(E_comp, E_comp)).float().mean().item()


def margin_certified(E_full, d_true):
    """Deterministic check of the margin lemma with the TRUE per-image drift d_true."""
    S = E_full @ E_full.T
    S.fill_diagonal_(-2)
    s1, g1 = S.max(1)
    cert = torch.zeros(len(S), dtype=torch.bool)
    for q in range(len(S)):
        gap = s1[q] - S[q]
        need = 2 * d_true[q] + d_true[g1[q]] + d_true
        need[g1[q]] = -1; need[q] = -1
        cert[q] = bool((gap > need).all())
    return cert
