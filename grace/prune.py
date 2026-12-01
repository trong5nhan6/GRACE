"""Round 2: ridge compensation (CORP/GRAIL-style fill), compensation-aware first-order costs,
budgeted selection (exact knapsack / margin-weighted / CVaR) and multi-stage re-linearisation.

Fill of a removed channel set R at a site, from the kept set K (per-position means mu, pooled
centred covariance Sigma, all from unlabelled calibration data):
     a_R  <-  mu_R + (a_K - mu_K) Theta,     Theta = (Sigma_KK + lam I)^-1 Sigma_KR
This is affine in a_K, so it folds into the next linear layer's weights/bias (no runtime cost).
"""
import numpy as np
import torch
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csr_matrix, hstack, identity
from .units import UnitSpace, embed


class UnitSpace2(UnitSpace):
    fill = 'mean'
    lam = 1e-2

    def _hook(self, l, k):
        def fn(module, args):
            x = args[0]
            key = (l, k)
            if self.mode == 'record':
                s, n = self._acc.get(key, (0, 0))
                xd = x.detach().double()
                self._acc[key] = (s + xd.sum(0), n + x.shape[0])
                s2 = self._acc2.get(key, 0)
                self._acc2[key] = s2 + torch.einsum('bnc,bnd->cd', xd, xd)
                return None
            if self.keep is not None:
                x = self._apply_fill(key, x)
            if self.mode == 'grad':
                self.acts[key] = x
            return (x,)
        return fn

    def _apply_fill(self, key, x):
        R = self._R.get(key)
        if R is None or len(R) == 0:
            return x
        mu = self.means[key].to(x.dtype)
        out = x.clone()
        K, Th = self._K[key], self._Th.get(key)
        if Th is None or len(K) == 0:
            out[..., R] = mu[..., R].expand_as(out[..., R])
        else:
            out[..., R] = mu[..., R] + (x[..., K] - mu[..., K]) @ Th.to(x.dtype)
        return out

    @torch.no_grad()
    def record_stats(self, loader, device):
        self.mode, self._acc, self._acc2 = 'record', {}, {}
        for x in loader:
            self.model(x.to(device))
        self.means, self.cov = {}, {}
        for key, (s, n) in self._acc.items():
            mu = s / n                                    # (N_tok, C)
            ntok = mu.shape[0]
            second = self._acc2[key] / (n * ntok)
            self.cov[key] = (second - mu.T @ mu / ntok).float().to(device)
            self.means[key] = mu.float().to(device)
        self.mode = 'off'
        del self._acc, self._acc2

    def _theta(self, key, K, R):
        S = self.cov[key]
        SKK = S[K][:, K]
        reg = self.lam * SKK.diagonal().mean() + 1e-8
        return torch.linalg.solve(SKK + reg * torch.eye(len(K), device=S.device), S[K][:, R])

    def set_mask(self, z, fill=None):
        fill = fill or self.fill
        dev = next(self.model.parameters()).device
        removed = {}
        for zu, u in zip(z, self.units):
            if zu > 0.5:
                removed.setdefault((u.layer, u.kind), []).extend(range(u.start, u.end))
        self._R, self._K, self._Th = {}, {}, {}
        self.keep = {}
        for l, k, m in self.sites:
            key = (l, k)
            R = torch.tensor(sorted(removed.get(key, [])), dtype=torch.long, device=dev)
            Kc = torch.tensor(sorted(set(range(m.in_features)) - set(R.tolist())), dtype=torch.long, device=dev)
            self._R[key], self._K[key] = R, Kc
            if len(R) and len(Kc) and fill == 'ridge':
                self._Th[key] = self._theta(key, Kc, R)
            self.keep[key] = True
        self.mode = 'mask'

    def clear_mask(self):
        self.keep, self.mode = None, 'off'
        self._R, self._K, self._Th = {}, {}, {}

    @torch.no_grad()
    def embed_all(self, loader, device, z=None, fill=None):
        if z is None:
            self.clear_mask()
        else:
            self.set_mask(z, fill)
        out = torch.cat([embed(self.model, x.to(device)).cpu() for x in loader])
        self.clear_mask()
        return out


def unit_costs2(space, loader, device, k=32, fill='ridge', z_fixed=None, seed=0, amp=None):
    """First-order total effect on the normalised embedding of removing each (still kept) unit,
    with mean or ridge fill (leave-unit-out prediction from the currently kept channels of its site).
    If z_fixed is given, the costs are linearised at the already-pruned (and compensated) model;
    already-removed units get cost 0."""
    U = len(space.units)
    zf = np.zeros(U) if z_fixed is None else np.asarray(z_fixed)
    dev = next(space.model.parameters()).device
    # per site: kept channels, and for every still-kept unit its leave-unit-out ridge predictor
    preds = {}
    for (l, kd), uis in space.site_units.items():
        key = (l, kd)
        C = space.means[key].shape[1]
        kept = torch.ones(C, dtype=torch.bool, device=dev)
        for ui in uis:
            if zf[ui] > 0.5:
                u = space.units[ui]; kept[u.start:u.end] = False
        lst = []
        for ui in uis:
            if zf[ui] > 0.5:
                continue
            u = space.units[ui]
            Km = kept.clone(); Km[u.start:u.end] = False
            Kt = Km.nonzero().squeeze(1)
            own = torch.arange(u.start, u.end, device=dev)
            Th = space._theta(key, Kt, own) if (fill == 'ridge' and len(Kt)) else None
            lst.append((u.start, u.end, Kt, Th))
        preds[key] = lst

    def delta_fn(sp):
        out = {}
        for key, a in sp.acts.items():
            a = a.detach().float(); mu = sp.means[key]
            d = torch.zeros_like(a)
            for s0, s1, Kt, Th in preds.get(key, []):
                hat = mu[..., s0:s1] if Th is None else mu[..., s0:s1] + (a[..., Kt] - mu[..., Kt]) @ Th
                d[..., s0:s1] = hat - a[..., s0:s1]
            out[key] = d
        return out

    if z_fixed is not None and zf.sum() > 0:
        space.set_mask(zf, 'ridge' if fill == 'ridge' else 'mean')     # Theta computed once
    else:
        space.clear_mask()
    from .costs import jl_costs
    W = jl_costs(space, loader, device, delta_fn, k=k, seed=seed, amp=amp)
    space.clear_mask()
    W[:, torch.as_tensor(zf > 0.5)] = 0
    return W


def solve_budget(L, params, budget, weights=None, alpha=None, fixed=None, time_limit=60):
    """Remove >= budget params while minimising risk.
    L: (N,U) per-image load of each unit (e.g. squared first-order drift, optionally / tau_i^2).
    alpha=None -> minimise weighted mean load (exact 0-1 knapsack, LP-tight in practice);
    alpha in (0,1] -> minimise CVaR_alpha of the per-image load (Rockafellar-Uryasev).
    fixed: units already removed (forced to 1)."""
    L = np.asarray(L, dtype=np.float64); c = np.asarray(params, dtype=np.float64)
    N, U = L.shape
    w = np.ones(N) if weights is None else np.asarray(weights, dtype=np.float64)
    lb_z = np.zeros(U) if fixed is None else (np.asarray(fixed) > 0.5).astype(float)
    Cb = csr_matrix(c[None] / c.sum())
    if alpha is None:
        obj = (w[:, None] * L).sum(0) / w.sum()
        res = milp(obj, constraints=[LinearConstraint(Cb, budget / c.sum(), (budget + c.max()) / c.sum())],
                   bounds=Bounds(lb_z, np.ones(U)), integrality=np.ones(U),
                   options=dict(time_limit=time_limit, mip_rel_gap=1e-4))
        return np.round(res.x), dict(obj=res.fun, gap=getattr(res, 'mip_gap', None))
    Lw = L * w[:, None]
    obj = np.concatenate([np.zeros(U), np.full(N, 1.0 / (alpha * N)), [1.0]])
    C1 = hstack([csr_matrix(Lw), -identity(N, format='csr'), csr_matrix(-np.ones((N, 1)))])
    C2 = hstack([Cb, csr_matrix((1, N + 1))])
    res = milp(obj, constraints=[LinearConstraint(C1, -np.inf, 0), LinearConstraint(C2, budget / c.sum(), (budget + c.max()) / c.sum())],
               bounds=Bounds(np.concatenate([lb_z, np.zeros(N), [-np.inf]]), np.concatenate([np.ones(U), np.full(N, np.inf), [np.inf]])),
               integrality=np.concatenate([np.ones(U), np.zeros(N + 1)]),
               options=dict(time_limit=time_limit, mip_rel_gap=1e-3))
    return np.round(res.x[:U]), dict(obj=res.fun, gap=getattr(res, 'mip_gap', None))


def corp_like(space, params, budget):
    """Baseline in the spirit of CORP: UNIFORM per-site sparsity, units ranked LOCALLY by their
    ridge reconstruction residual energy (from kept channels) times output-weight norm."""
    c = np.asarray(params, dtype=np.float64)
    frac = budget / c.sum()
    z = np.zeros(len(c))
    by_site = {}
    for ui, u in enumerate(space.units):
        by_site.setdefault((u.layer, u.kind), []).append(ui)
    mods = {(l, k): m for l, k, m in space.sites}
    for key, uis in by_site.items():
        S = space.cov[key]; Wout = mods[key].weight
        scores = []
        for ui in uis:
            u = space.units[ui]
            own = torch.arange(u.start, u.end, device=S.device)
            Kc = torch.tensor([i for i in range(S.shape[0]) if not (u.start <= i < u.end)], device=S.device)
            Th = space._theta(key, Kc, own)
            resid = S[own][:, own] - S[own][:, Kc] @ Th            # conditional covariance
            Wo = Wout[:, u.start:u.end].detach().float()
            scores.append(torch.trace(Wo @ resid @ Wo.T).item())
        n_rm = int(round(frac * len(uis)))
        for j in np.argsort(scores)[:n_rm]:
            z[uis[j]] = 1
    return z
