"""Removable units of a timm ViT / Eva (DINOv3) / CLIP encoder, and mean-ablation hooks.

A unit is a contiguous slice of channels at the INPUT of
  - blocks[l].attn.proj  -> one attention head  (kind='head')
  - blocks[l].mlp.fc2    -> one group of MLP neurons (kind='mlp')
Removing a unit = replacing its activations by their calibration mean (per token position).
The constant can later be folded into the bias, so the unit's weights can be physically deleted.
Removing all heads (or all groups) of a layer = removing the whole sublayer.
"""
from dataclasses import dataclass
import torch
import torch.nn.functional as F


@dataclass
class Unit:
    kind: str      # 'head' or 'mlp'
    layer: int
    idx: int
    start: int
    end: int
    params: int    # parameters deleted when the unit is removed


def embed(model, x):
    """L2-normalised global embedding (works for timm ViT, Eva/DINOv3, CLIP image towers)."""
    f = model.forward_head(model.forward_features(x), pre_logits=True)
    return F.normalize(f.float(), dim=-1)


class UnitSpace:
    def __init__(self, model, n_mlp_groups=8):
        self.model = model
        self.units, self.sites = [], []          # sites: (layer, kind, module)
        for l, b in enumerate(model.blocks):
            proj, fc2 = b.attn.proj, b.mlp.fc2
            D = proj.out_features
            H = b.attn.num_heads
            d = proj.in_features // H
            fc1_out = b.mlp.fc1.out_features     # = hidden, or 2*hidden for fused SwiGLU
            for h in range(H):                   # q,k,v rows + proj columns (+qkv bias)
                self.units.append(Unit('head', l, h, h * d, (h + 1) * d, 4 * d * D + 3 * d))
            hid = fc2.in_features
            g = hid // n_mlp_groups
            mult = fc1_out // hid                # 1 for GELU MLP, 2 for SwiGLU
            for j in range(n_mlp_groups):
                self.units.append(Unit('mlp', l, j, j * g, (j + 1) * g, (mult + 1) * g * D + mult * g))
            self.sites += [(l, 'head', proj), (l, 'mlp', fc2)]
        self.site_units = {}
        for ui, u in enumerate(self.units):
            self.site_units.setdefault((u.layer, u.kind), []).append(ui)
        self.params = torch.tensor([u.params for u in self.units], dtype=torch.float64)
        self.total_params = sum(p.numel() for p in model.parameters())
        self.means = {}          # (layer, kind) -> (N_tokens, C) mean activation
        self.keep = None         # (layer, kind) -> (C,) float mask, 1 = keep
        self.acts = None         # filled in 'grad' mode
        self.mode = 'off'
        self._handles = [m.register_forward_pre_hook(self._hook(l, k)) for l, k, m in self.sites]

    # ------------------------------------------------------------------ hooks
    def _hook(self, l, k):
        def fn(module, args):
            x = args[0]
            key = (l, k)
            if self.mode == 'record':
                s, n = self._acc.get(key, (0, 0))
                self._acc[key] = (s + x.detach().double().sum(0), n + x.shape[0])
            elif self.mode == 'grad':
                self.acts[key] = x
            elif self.mode == 'mask' and self.keep is not None:
                keep = self.keep[key].to(x.dtype)
                if keep.min() < 1:
                    mean = self.means[key].to(x.dtype)
                    return (x * keep + mean * (1 - keep),)
            return None
        return fn

    def remove_hooks(self):
        for h in self._handles:
            h.remove()

    # ------------------------------------------------------------------ helpers
    @torch.no_grad()
    def record_means(self, loader, device):
        self.mode, self._acc = 'record', {}
        for x in loader:
            self.model(x.to(device))
        self.means = {k: (s / n).float().to(device) for k, (s, n) in self._acc.items()}
        self.mode = 'off'

    def set_mask(self, z):
        """z: iterable of 0/1 per unit, 1 = REMOVE the unit."""
        keep = {}
        for l, k, m in self.sites:
            keep[(l, k)] = torch.ones(m.in_features, device=next(self.model.parameters()).device)
        for zu, u in zip(z, self.units):
            if zu > 0.5:
                keep[(u.layer, u.kind)][u.start:u.end] = 0
        self.keep, self.mode = keep, 'mask'

    def clear_mask(self):
        self.keep, self.mode = None, 'off'

    @torch.no_grad()
    def embed_all(self, loader, device, z=None):
        if z is None:
            self.clear_mask()
        else:
            self.set_mask(z)
        out = torch.cat([embed(self.model, x.to(device)).cpu() for x in loader])
        self.clear_mask()
        return out
