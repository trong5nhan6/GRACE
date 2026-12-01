"""Physically prune a timm VisionTransformer (Block/Attention/Mlp) according to z, folding the
ridge compensation into the consumer linear layer (proj / fc2):
   a_R = mu_R(pos) + (a_K - mu_K(pos)) Theta
   y   = a_K (W_K^T + Theta W_R^T) + [ (mu_R - mu_K Theta) W_R^T ](pos) + b
The position-dependent constant becomes a small (N_tok x D) bias buffer."""
import copy, inspect, textwrap, types
import torch
import torch.nn as nn
import torch.nn.functional as F


class PosBiasLinear(nn.Module):
    def __init__(self, weight, bias, pos_bias):
        super().__init__()
        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(bias) if bias is not None else None
        self.register_buffer('pos_bias', pos_bias)

    def forward(self, x):
        y = F.linear(x, self.weight, self.bias) if self.weight.shape[1] > 0 else 0
        return y + self.pos_bias


class ConstOut(nn.Module):
    """A sublayer whose every unit was removed: outputs its (position-wise) mean contribution."""
    def __init__(self, pos_bias):
        super().__init__()
        self.register_buffer('pos_bias', pos_bias)

    def forward(self, x, *a, **k):
        return self.pos_bias.expand(x.shape[0], -1, -1)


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
    for h in getattr(space, '_handles', []):
        pass
    m._forward_pre_hooks.clear()
    for mod in m.modules():
        mod._forward_pre_hooks.clear()
    for l, blk in enumerate(m.blocks):
        # ---------------- attention
        key = (l, 'head'); R, K = R_[key], K_[key]
        att = blk.attn; H = att.num_heads; d = att.proj.in_features // H
        if len(R):
            Wn, b, pos = fold(space, key, att.proj, R, K)
            if len(K) == 0:
                blk.attn = ConstOut(pos + (b if b is not None else 0))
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
                att.proj = PosBiasLinear(Wn.clone(), None if b is None else b.clone(), pos.clone())
        # ---------------- mlp
        key = (l, 'mlp'); R, K = R_[key], K_[key]
        if len(R):
            Wn, b, pos = fold(space, key, blk.mlp.fc2, R, K)
            if len(K) == 0:
                blk.mlp = ConstOut(pos + (b if b is not None else 0))
            else:
                fc1 = blk.mlp.fc1; hid = blk.mlp.fc2.in_features
                rows = K if fc1.out_features == hid else torch.cat([K, K + hid])   # fused SwiGLU: both halves
                blk.mlp.fc1 = _slice_rows(fc1, rows)
                blk.mlp.fc2 = PosBiasLinear(Wn.clone(), None if b is None else b.clone(), pos.clone())
    return m.eval()
