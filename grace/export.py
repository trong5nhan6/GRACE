"""Physically prune a timm VisionTransformer (Block/Attention/Mlp) according to z, folding the
ridge compensation into the consumer linear layer (proj / fc2):
   a_R = mu_R(pos) + (a_K - mu_K(pos)) Theta
   y   = a_K (W_K^T + Theta W_R^T) + [ (mu_R - mu_K Theta) W_R^T ](pos) + b
The position-dependent constant becomes a small (N_tok x D) bias buffer.

Other resolutions: the bias is calibrated per token position at the calibration resolution. When
the model sees a different number of tokens, the prefix-token rows (cls/registers) are kept and
the patch-grid rows are resized bicubically (like a positional embedding); if the grid is not
square, the patch rows are replaced by their average. The statistical certificate only covers
the calibration resolution."""
import copy, inspect, math, textwrap, types
import torch
import torch.nn as nn
import torch.nn.functional as F


class _PosBias(nn.Module):
    def __init__(self, pos_bias, n_prefix):
        super().__init__()
        self.register_buffer('pos_bias', pos_bias)
        self.n_prefix = int(n_prefix)
        self._cache = {}

    def pos(self, N):
        P = self.pos_bias
        if N == P.shape[0]:
            return P
        key = (N, P.device, P.dtype)
        if key not in self._cache:
            npf = self.n_prefix
            g0, g1 = math.isqrt(P.shape[0] - npf), math.isqrt(N - npf)
            pre, patch = P[:npf], P[npf:]
            if g0 * g0 == P.shape[0] - npf and g1 * g1 == N - npf:
                grid = patch.T.reshape(1, -1, g0, g0).float()
                patch = F.interpolate(grid, size=(g1, g1), mode='bicubic', align_corners=False)
                patch = patch.reshape(-1, g1 * g1).T.to(P.dtype)
            else:
                patch = patch.mean(0, keepdim=True).expand(N - npf, -1)
            self._cache[key] = torch.cat([pre, patch])
        return self._cache[key]


class PosBiasLinear(_PosBias):
    def __init__(self, weight, bias, pos_bias, n_prefix=1):
        super().__init__(pos_bias, n_prefix)
        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(bias) if bias is not None else None

    def forward(self, x):
        y = F.linear(x, self.weight, self.bias) if self.weight.shape[1] > 0 else 0
        return y + self.pos(x.shape[1])


class ConstOut(_PosBias):
    """A sublayer whose every unit was removed: outputs its (position-wise) mean contribution."""
    def forward(self, x, *a, **k):
        return self.pos(x.shape[1]).expand(x.shape[0], -1, -1)


@torch.no_grad()
def fold(space, key, linear, R, K):
    mu = space.means[key]                      # (N, C)
    W, b = linear.weight.data, linear.bias.data if linear.bias is not None else None
    if len(R) == 0:
        return None
    WR = W[:, R]
    if len(K) and key in space._Th_cache:
        Th = space._Th_cache[key]
        Wn = W[:, K] + WR @ Th.T
        pos = (mu[:, R] - mu[:, K] @ Th) @ WR.T
    else:
        Wn = W[:, K]
        pos = mu[:, R] @ WR.T
    return Wn, b, pos


_patched = {}
def _eva_forward_any_heads(att):
    """EvaAttention reshapes the head outputs back to the INPUT width C; make it width-agnostic."""
    cls = type(att)
    if cls not in _patched:
        mod = inspect.getmodule(cls)
        src = textwrap.dedent(inspect.getsource(cls.forward)).replace('reshape(B, N, C)', 'reshape(B, N, -1)')
        ns = {}
        exec(src, mod.__dict__, ns)
        _patched[cls] = ns['forward']
    att.forward = types.MethodType(_patched[cls], att)


def _slice_rows(lin, rows):
    new = nn.Linear(lin.in_features, len(rows), bias=lin.bias is not None).to(lin.weight.device, lin.weight.dtype)
    new.weight.data.copy_(lin.weight.data[rows])
    if lin.bias is not None:
        new.bias.data.copy_(lin.bias.data[rows])
    return new


@torch.no_grad()
def export_pruned(space, z):
    space.set_mask(z, 'ridge')
    space._Th_cache = dict(space._Th)
    R_, K_ = dict(space._R), dict(space._K)
    space.clear_mask()
    m = copy.deepcopy(space.model)
    npf = getattr(m, 'num_prefix_tokens', 1)
    for mod in m.modules():
        mod._forward_pre_hooks.clear()
    for l, blk in enumerate(m.blocks):
        # ---------------- attention
        key = (l, 'head'); R, K = R_[key], K_[key]
        att = blk.attn; H = att.num_heads; d = att.proj.in_features // H
        if len(R):
            Wn, b, pos = fold(space, key, att.proj, R, K)
            if len(K) == 0:
                blk.attn = ConstOut(pos + (b if b is not None else 0), npf)
            else:
                kept_heads = sorted({int(c) // d for c in K.tolist()})
                one = torch.cat([torch.arange(h * d, (h + 1) * d) for h in kept_heads])
                if getattr(att, 'qkv', None) is not None:
                    att.qkv = _slice_rows(att.qkv, torch.cat([one + s * H * d for s in range(3)]))
                else:
                    for nm in ['q_proj', 'k_proj', 'v_proj']:
                        setattr(att, nm, _slice_rows(getattr(att, nm), one))
                for nm in ['q_bias', 'k_bias', 'v_bias']:
                    if getattr(att, nm, None) is not None:
                        setattr(att, nm, nn.Parameter(getattr(att, nm).data[one].clone()))
                if type(att).__name__ == 'EvaAttention':
                    _eva_forward_any_heads(att)
                att.num_heads = len(kept_heads)
                if hasattr(att, 'attn_dim'): att.attn_dim = len(kept_heads) * d
                att.proj = PosBiasLinear(Wn.clone(), None if b is None else b.clone(), pos.clone(), npf)
        # ---------------- mlp
        key = (l, 'mlp'); R, K = R_[key], K_[key]
        if len(R):
            Wn, b, pos = fold(space, key, blk.mlp.fc2, R, K)
            if len(K) == 0:
                blk.mlp = ConstOut(pos + (b if b is not None else 0), npf)
            else:
                fc1 = blk.mlp.fc1; hid = blk.mlp.fc2.in_features
                rows = K if fc1.out_features == hid else torch.cat([K, K + hid])   # fused SwiGLU: both halves
                blk.mlp.fc1 = _slice_rows(fc1, rows)
                blk.mlp.fc2 = PosBiasLinear(Wn.clone(), None if b is None else b.clone(), pos.clone(), npf)
    return m.eval()
