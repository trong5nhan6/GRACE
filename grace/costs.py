"""Per-image removal cost of every unit: first-order TOTAL effect of removing it on the
normalised embedding,  w[i,u] = || J_u(x_i) (fill_u(x_i) - a_u(x_i)) ||_2,
estimated for all units at once with k random projections (Hutchinson / JL):
   E_v[(v^T J Δ)^2] = ||J Δ||^2,  v ~ N(0, I).
Cost: 1 forward + k backward per batch, independent of the number of units.
Vectorised per site: all units of a site are equal-size contiguous channel slices.

fill_u:  'zero'  -> 0                                   (plain masking; = label-free Fisher of the mask)
         'mean'  -> calibration mean mu_u               (mean ablation / bias compensation)
         'ridge' -> mu_u + (a_K - mu_K) Theta_u          (leave-unit-out ridge prediction from the
                                                          channels of its site that are still kept)
"""
import numpy as np
import torch
from .units import embed


def project_sites(space, deltas, G, U):
    """deltas/G: dict site -> (B,N,C). Returns (B,U) of <G_u, delta_u> summed over tokens/channels."""
    B = next(iter(G.values())).shape[0]
    out = torch.zeros(B, U, device=next(iter(G.values())).device, dtype=torch.float32)
    for key, uis in space.site_units.items():
        if key not in deltas:
            continue
        prod = (G[key].float() * deltas[key].float()).sum(1)          # (B, C)
        out[:, uis] = prod.view(B, len(uis), -1).sum(-1)
    return out


def jl_costs(space, loader, device, delta_fn, k=16, seed=0, amp=None, U=None):
    """Generic estimator. delta_fn(space) -> dict site -> (B,N,C) delta, computed from space.acts."""
    model = space.model
    U = U or len(space.units)
    g = torch.Generator().manual_seed(seed)
    out = []
    for x in loader:
        x = x.to(device, non_blocking=True)
        space.mode, space.acts = 'grad', {}
        if amp is not None:
            with amp():
                f = embed(model, x)
        else:
            f = embed(model, x)
        keys = list(space.acts.keys())
        acts = [space.acts[k_] for k_ in keys]
        with torch.no_grad():
            deltas = delta_fn(space)
        sq = torch.zeros(x.shape[0], U, device=f.device)
        for j in range(k):
            v = torch.randn(f.shape, generator=g).to(f.device)
            grads = torch.autograd.grad((v * f).sum(), acts, retain_graph=j < k - 1)
            sq += project_sites(space, deltas, dict(zip(keys, grads)), U) ** 2
        out.append((sq / k).sqrt().double().cpu())
        space.mode, space.acts = ('mask' if space.keep is not None else 'off'), None
    return torch.cat(out)


def unit_costs(space, loader, device, k=32, seed=0, amp=None, fill='mean', z_fixed=None):
    """(N,U) first-order removal cost of every unit under the given fill.
    If z_fixed is given, costs are linearised at the already-pruned (and compensated, current
    statistics) model; already-removed units get cost 0."""
    U = len(space.units)
    zf = np.zeros(U) if z_fixed is None else np.asarray(z_fixed)
    dev = next(space.model.parameters()).device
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
            Th, Kt = None, None
            if fill == 'ridge':
                Km = kept.clone(); Km[u.start:u.end] = False
                Kt = Km.nonzero().squeeze(1)
                if len(Kt):
                    Th = space._theta(key, Kt, torch.arange(u.start, u.end, device=dev))
            lst.append((u.start, u.end, Kt, Th))
        preds[key] = lst

    def delta_fn(sp):
        out = {}
        for key, a in sp.acts.items():
            a = a.detach().float(); mu = sp.means[key]
            d = torch.zeros_like(a)
            for s0, s1, Kt, Th in preds.get(key, []):
                if fill == 'zero':
                    hat = torch.zeros_like(a[..., s0:s1])
                elif Th is None:
                    hat = mu[..., s0:s1]
                else:
                    hat = mu[..., s0:s1] + (a[..., Kt] - mu[..., Kt]) @ Th
                d[..., s0:s1] = hat - a[..., s0:s1]
            out[key] = d
        return out

    if zf.sum() > 0:
        space.set_mask(zf, 'ridge' if fill == 'ridge' else fill)
    else:
        space.clear_mask()
    W = jl_costs(space, loader, device, delta_fn, k=k, seed=seed, amp=amp)
    space.clear_mask()
    W[:, torch.as_tensor(zf > 0.5)] = 0
    return W
