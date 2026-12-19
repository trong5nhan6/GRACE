"""Compensated unit removal, calibration statistics (re-recordable at a pruned model), and the
training-free baselines.

Fill of a removed channel set R at a site, from the kept set K (per-position means mu, pooled
centred covariance Sigma, all from unlabelled calibration data):
     a_R  <-  mu_R + (a_K - mu_K) Theta,     Theta = (Sigma_KK + lam I)^-1 Sigma_KR
This is affine in a_K, so it folds into the next linear layer's weights/bias (no runtime cost).

Statistics are recorded on the input of every site BEFORE the fill of that site, but AFTER the
fills of all upstream sites. Recording them again at a pruned model z ("re-calibration") makes
mu, Sigma and Theta describe the activations the pruned network actually produces, instead of
those of the full model.
"""
import numpy as np
import torch
from .units import UnitSpace
from .solve import greedy_by_score, allocate_prefixes, solve_budget  # noqa: F401 (re-export for poc/)
from .costs import unit_costs


class UnitSpace2(UnitSpace):
    fill = 'mean'
    lam = 1e-2
    stat_dtype = torch.float64    # per-batch precision of the statistics (float32: much faster on GPUs without FP64)

    def __init__(self, model, n_mlp_groups=8):
        super().__init__(model, n_mlp_groups)
        self.recording = False
        self._R, self._K, self._Th, self._scale, self._fill = {}, {}, {}, {}, None

    def _hook(self, l, k):
        def fn(module, args):
            x = args[0]
            key = (l, k)
            if self.recording:
                s, n = self._acc.get(key, (0, 0))
                if self.stat_dtype == torch.float64:
                    xd = x.detach().double()
                    s_, xx = xd.sum(0), torch.einsum('bnc,bnd->cd', xd, xd)
                else:      # fp32 per batch (FP64 is ~32x slower on T4/consumer GPUs), accumulated in fp64
                    tf32 = torch.backends.cuda.matmul.allow_tf32
                    torch.backends.cuda.matmul.allow_tf32 = False
                    try:
                        with torch.autocast(x.device.type, enabled=False):
                            xf = x.detach().float()
                            s_, xx = xf.sum(0).double(), torch.einsum('bnc,bnd->cd', xf, xf).double()
                    finally:
                        torch.backends.cuda.matmul.allow_tf32 = tf32
                self._acc[key] = (s + s_, n + x.shape[0])
                self._acc2[key] = self._acc2.get(key, 0) + xx
            if self.keep is not None:
                x = self._apply_fill(key, x)
            if self.mode == 'grad':
                self.acts[key] = x
            return (x,)
        return fn

    def _apply_fill(self, key, x):
        if self._fill == 'scale':
            return x * self._scale[key].to(x.dtype)
        R = self._R.get(key)
        if R is None or len(R) == 0:
            return x
        out = x.clone()
        if self._fill == 'zero':
            out[..., R] = 0
            return out
        mu = self.means[key].to(x.dtype)
        K, Th = self._K[key], self._Th.get(key)
        if Th is None or len(K) == 0:
            out[..., R] = mu[..., R].expand_as(out[..., R])
        else:
            out[..., R] = mu[..., R] + (x[..., K] - mu[..., K]) @ Th.to(x.dtype)
        return out

    # ------------------------------------------------------------------ statistics
    @torch.no_grad()
    def record_stats(self, loader, device):
        """Record per-position means and pooled covariance at every site. If a mask is set, the
        statistics are those of the masked (pruned + compensated) model."""
        self._acc, self._acc2, self.recording = {}, {}, True
        try:
            for x in loader:
                self.model(x.to(device))
        finally:
            self.recording = False
        means, cov = {}, {}
        for key, (s, n) in self._acc.items():
            mu = s / n                                    # (N_tok, C)
            ntok = mu.shape[0]
            second = self._acc2[key] / (n * ntok)
            cov[key] = (second - mu.T @ mu / ntok).float().to(device)
            means[key] = mu.float().to(device)
        self.means, self.cov = means, cov
        del self._acc, self._acc2

    def get_stats(self):
        return dict(self.means), dict(self.cov)

    def set_stats(self, stats):
        self.means, self.cov = dict(stats[0]), dict(stats[1])

    @torch.no_grad()
    def recalibrate(self, z, loader, device, iters=1):
        """Fixed-point re-calibration at the pruned model z: record statistics with the current
        fill active, recompute Theta from them, repeat `iters` times."""
        for _ in range(iters):
            self.set_mask(z, 'ridge')
            self.record_stats(loader, device)
        self.clear_mask()

    # ------------------------------------------------------------------ masks
    def _theta(self, key, K, R):
        S = self.cov[key]
        SKK = S[K][:, K]
        reg = self.lam * SKK.diagonal().mean() + 1e-8
        return torch.linalg.solve(SKK + reg * torch.eye(len(K), device=S.device), S[K][:, R])

    def removed_channels(self, z):
        removed = {}
        for zu, u in zip(z, self.units):
            if zu > 0.5:
                removed.setdefault((u.layer, u.kind), []).extend(range(u.start, u.end))
        return removed

    def set_mask(self, z, fill=None, scales=None):
        """z: 0/1 per unit, 1 = REMOVE. fill in {'zero','mean','ridge','scale'};
        'scale' multiplies every channel by scales[site] (removed channels must have scale 0)."""
        fill = fill or self.fill
        dev = next(self.model.parameters()).device
        removed = self.removed_channels(z)
        self._R, self._K, self._Th, self._scale, self._fill = {}, {}, {}, {}, fill
        self.keep = {}
        for l, k, m in self.sites:
            key = (l, k)
            R = torch.tensor(sorted(removed.get(key, [])), dtype=torch.long, device=dev)
            Kc = torch.tensor(sorted(set(range(m.in_features)) - set(R.tolist())), dtype=torch.long, device=dev)
            self._R[key], self._K[key] = R, Kc
            if len(R) and len(Kc) and fill == 'ridge':
                self._Th[key] = self._theta(key, Kc, R)
            if fill == 'scale':
                self._scale[key] = scales[key]
            self.keep[key] = True
        self.mode = 'mask'

    def clear_mask(self):
        self.keep, self.mode = None, 'off'
        self._R, self._K, self._Th, self._scale, self._fill = {}, {}, {}, {}, None

    @torch.no_grad()
    def embed_all(self, loader, device, z=None, fill=None, scales=None):
        from .units import embed
        if z is None:
            self.clear_mask()
        else:
            self.set_mask(z, fill, scales)
        out = torch.cat([embed(self.model, x.to(device)).cpu() for x in loader])
        self.clear_mask()
        return out


def unit_costs2(space, loader, device, k=32, fill='ridge', z_fixed=None, seed=0, amp=None):
    """Backward-compatible alias (ridge fill by default)."""
    return unit_costs(space, loader, device, k=k, seed=seed, amp=amp, fill=fill, z_fixed=z_fixed)


# ====================================================================== baselines
# All are label-free, training-free re-implementations "in the spirit of" the cited methods,
# adapted to the same unit space (heads + MLP neuron groups) and the same parameter budget.

def _site_modules(space):
    return {(l, k): m for l, k, m in space.sites}


def uniform_counts(space, params, budget):
    """Per-site numbers of removed units, as uniform as possible, whose removed parameters match `budget` to within half
    a unit: every site gets floor(f * n_s) with f = budget / sum(params); the leftover is given, one unit at a time, to the
    sites with the largest fractional parts while that brings the total closer to the budget. All uniform methods
    (CORP*, TOBS-u, TOBS-self) use these counts -> identical architectures at every budget (fair comparison)."""
    c = np.asarray(params, dtype=np.float64)
    f = min(1.0, budget / c.sum())
    keys = list(space.site_units)
    n = {k: len(space.site_units[k]) for k in keys}
    pu = {k: float(c[space.site_units[k]].mean()) for k in keys}
    cnt = {k: int(np.floor(f * n[k])) for k in keys}
    left = budget - sum(cnt[k] * pu[k] for k in keys)
    for k in sorted(keys, key=lambda k: -(f * n[k] - cnt[k])):
        if cnt[k] < n[k] and left > pu[k] / 2:
            cnt[k] += 1; left -= pu[k]
    for k in sorted(keys, key=lambda k: pu[k]):                  # still short (all fractional parts used): smallest units
        while cnt[k] < n[k] and left > pu[k] / 2:
            cnt[k] += 1; left -= pu[k]
    return cnt


def corp_like(space, params, budget, counts=None):
    """CORP-like: UNIFORM per-site sparsity, units ranked LOCALLY by their ridge reconstruction
    residual energy (from kept channels) times output-weight norm. Fill: ridge.
    counts: per-site numbers of removed units (uniform_counts); default: round(f * n_s) (rounds 1-3)."""
    c = np.asarray(params, dtype=np.float64)
    frac = budget / c.sum()
    z = np.zeros(len(c))
    mods = _site_modules(space)
    for key, uis in space.site_units.items():
        S = space.cov[key]; Wout = mods[key].weight
        scores = []
        for ui in uis:
            u = space.units[ui]
            own = torch.arange(u.start, u.end, device=S.device)
            keep = torch.ones(S.shape[0], dtype=torch.bool, device=S.device); keep[u.start:u.end] = False
            Kc = keep.nonzero().squeeze(1)
            Th = space._theta(key, Kc, own)
            resid = S[own][:, own] - S[own][:, Kc] @ Th            # conditional covariance
            Wo = Wout[:, u.start:u.end].detach().float()
            scores.append(torch.trace(Wo @ resid @ Wo.T).item())
        n_rm = int(counts[key]) if counts is not None else int(round(frac * len(uis)))
        for j in np.argsort(scores)[:n_rm]:
            z[uis[j]] = 1
    return z


def flap_like(space, params, budget):
    """FLAP-like (An et al., AAAI 2024): fluctuation score  Var(a_c) * ||W[:, c]||^2  summed over the
    unit's channels, standardised per structure type (heads vs MLP groups), removed globally in
    increasing order. Fill: mean (FLAP's bias compensation)."""
    mods = _site_modules(space)
    raw = np.zeros(len(space.units))
    for key, uis in space.site_units.items():
        var = space.cov[key].diagonal().clamp_min(0)
        wn = (mods[key].weight.detach().float() ** 2).sum(0)
        ch = (var * wn).cpu().numpy()
        for ui in uis:
            u = space.units[ui]; raw[ui] = ch[u.start:u.end].sum()
    score = raw.copy()
    for kind in ('head', 'mlp'):
        idx = np.array([i for i, u in enumerate(space.units) if u.kind == kind])
        score[idx] = (raw[idx] - raw[idx].mean()) / (raw[idx].std() + 1e-12)
    return greedy_by_score(score, params, budget)


def flap_almm(space, params, budget):
    """FLAP (An et al., AAAI 2024), the paper's default 'AL-MM' setting, following its official code (prune_flap):
    per input channel c of attn.proj / mlp.fc2 the fluctuation metric  Var(a_c) * ||W[:, c]||^2  with Var taken around the
    channel's mean over ALL tokens and images (WIFV); the metric is standardised PER LAYER within each structure type
    (heads / MLP), a unit's score is the mean over its channels (heads: as in FLAP; MLP: our unit is a group of neurons,
    the same granularity every method here uses), and units are removed globally in increasing score, each charged its
    parameters (FLAP's compression weights), until the budget is met (within half a unit). Compensation: FLAP's bias term,
    i.e. removed channels replaced by their mean over all tokens -> evaluate with fill='mean' and flap_stats()."""
    mods = _site_modules(space)
    per = {}
    for key, uis in space.site_units.items():
        mu = space.means[key]                                        # (N_tok, C), per-position means
        var = space.cov[key].diagonal() + ((mu - mu.mean(0, keepdim=True)) ** 2).mean(0)
        ch = (var.clamp_min(0) * (mods[key].weight.detach().float() ** 2).sum(0)).double().cpu()
        ch = (ch - ch.mean()) / (ch.std() + 1e-12)                   # per layer, per structure type
        per[key] = np.array([float(ch[space.units[u].start:space.units[u].end].mean()) for u in uis])
    score = np.zeros(len(space.units))
    for key, uis in space.site_units.items():
        score[np.asarray(uis)] = per[key]
    c = np.asarray(params, dtype=np.float64)
    z, tot = np.zeros(len(c)), 0.0
    for u in np.argsort(score, kind='stable'):
        if tot + c[u] / 2 > budget:
            break
        z[u], tot = 1, tot + c[u]
    return z


def flap_stats(stats):
    """statistics for FLAP's bias compensation: every position gets the channel mean over all tokens."""
    means, cov = stats
    return {k: v.mean(0, keepdim=True).expand_as(v).contiguous() for k, v in means.items()}, dict(cov)


@torch.no_grad()
def mask_tuning_scales(space, z, eps=1e-6):
    """Least-squares mask tuning (Kwon et al. 2022, label-free form): for each site, rescale the
    KEPT units so that the site output  sum_u m_u W_u a_u  best reconstructs the full output
    (uncentred, calibration second moments). Returns per-site channel scale vectors."""
    mods = _site_modules(space)
    dev = next(space.model.parameters()).device
    scales = {}
    for key, uis in space.site_units.items():
        C = space.means[key].shape[1]
        zs = np.array([z[ui] for ui in uis]) > 0.5
        sc = torch.ones(C, device=dev)
        if zs.any():
            n = len(uis); g = C // n
            mu = space.means[key]
            M = space.cov[key] + mu.T @ mu / mu.shape[0]               # uncentred second moment
            W = mods[key].weight.detach().float()
            G = (M * (W.T @ W)).view(n, g, n, g).sum((1, 3)).double()  # G_uv = tr(W_u M_uv W_v^T)
            K = torch.as_tensor(~zs, device=dev).nonzero().squeeze(1)
            m = torch.zeros(n, dtype=torch.float64, device=dev)
            if len(K):
                GKK = G[K][:, K]
                m[K] = torch.linalg.solve(GKK + eps * GKK.diagonal().mean() * torch.eye(len(K), device=dev, dtype=G.dtype),
                                          G[K].sum(1))
            sc = m.float().repeat_interleave(g)
        scales[key] = sc
    return scales


def kwon_like(space, W_zero, params, budget):
    """Kwon et al. (NeurIPS 2022)-like: diagonal (label-free) Fisher importance of each unit's mask,
    E_i[(v^T J a_u)^2] = mean_i W_zero[i,u]^2, greedy global removal by importance per parameter,
    then least-squares mask tuning of the kept units. Fill: 'scale'."""
    imp = (np.asarray(W_zero) ** 2).mean(0) / np.asarray(params, dtype=np.float64)
    z = greedy_by_score(imp, params, budget)
    return z, mask_tuning_scales(space, z)


@torch.no_grad()
def ziplm_orders(space, params):
    """ZipLM-like (Kurtic et al., NeurIPS 2023): per site, greedy OBS removal order with the exact
    structured OBS error  tr(W_R [(Sigma^-1)_RR]^-1 W_R^T)  (= output error after the optimal
    least-squares update of the kept weights, i.e. ridge compensation), then a GLOBAL allocation
    of how many units each site drops (multiple-choice knapsack on the summed LOCAL errors).
    Fill: ridge. Differs from GRACE in that errors are local (site output), not end-to-end."""
    mods = _site_modules(space)
    c = np.asarray(params, dtype=np.float64)
    keys = list(space.site_units.keys())
    orders, errs, pars = [], [], []
    for key in keys:
        uis = space.site_units[key]
        S = space.cov[key]
        reg = space.lam * S.diagonal().mean() + 1e-8
        Sinv = torch.linalg.inv(S + reg * torch.eye(S.shape[0], device=S.device))
        W = mods[key].weight.detach().float()
        R, order, e_seq, p_seq = [], [], [0.0], [0.0]
        rem = list(uis)
        while rem:
            best = None
            for ui in rem:
                u = space.units[ui]
                Rc = torch.tensor(R + list(range(u.start, u.end)), device=S.device)
                WR = W[:, Rc]
                X = torch.linalg.solve(Sinv[Rc][:, Rc], WR.T)
                e = (WR.T * X).sum().item()
                if best is None or e < best[0]:
                    best = (e, ui)
            e, ui = best
            u = space.units[ui]
            R += list(range(u.start, u.end)); rem.remove(ui); order.append(ui)
            e_seq.append(e); p_seq.append(p_seq[-1] + c[ui])
        orders.append(order); errs.append(np.array(e_seq)); pars.append(np.array(p_seq))
    return orders, errs, pars


def ziplm_like(space, params, budget, orders=None):
    """See ziplm_orders. `orders` (its output) can be reused across budgets."""
    orders, errs, pars = orders or ziplm_orders(space, params)
    ns = allocate_prefixes(errs, pars, budget)
    z = np.zeros(len(params))
    for order, n in zip(orders, ns):
        z[order[:n]] = 1
    return z
