"""Per-image removal cost of every unit: first-order TOTAL effect of removing it on the
normalised embedding,  w[i,u] = || J_u(x_i) (fill_u(x_i) - a_u(x_i)) ||_2,
estimated for all units at once with k random projections (Hutchinson / JL):
   E_v[(v^T J Δ)^2] = ||J Δ||^2,  v ~ N(0, I).
Cost: 1 forward + k backward per batch, independent of the number of units.
Vectorised per site: all units of a site are equal-size contiguous channel slices.
"""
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
        space.mode, space.acts = 'off', None
    return torch.cat(out)


def unit_costs(space, loader, device, k=32, seed=0, amp=None):
    """Mean-ablation fill (no compensation)."""
    def delta_fn(sp):
        return {key: sp.means[key].to(a.dtype) - a.detach() for key, a in sp.acts.items()}
    return jl_costs(space, loader, device, delta_fn, k=k, seed=seed, amp=amp)
