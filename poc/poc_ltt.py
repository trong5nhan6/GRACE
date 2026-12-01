"""LTT coverage check on a ladder that actually compresses (prototype classification, toy ViT)."""
import sys, json, numpy as np, torch, torch.nn.functional as F, timm
from sklearn.datasets import load_digits
sys.path.insert(0, '..')
from grace import *
torch.set_num_threads(2); dev = 'cpu'
X, y = load_digits(return_X_y=True)
X = ((torch.tensor(X, dtype=torch.float32).view(-1, 1, 8, 8) / 16.0) - 0.3) / 0.35
ck = torch.load('toy_encoder.pt', weights_only=False); A, B = ck['A'], ck['B']
model = timm.models.VisionTransformer(img_size=8, patch_size=2, in_chans=1, num_classes=0, embed_dim=96, depth=6, num_heads=6, mlp_ratio=4.0)
model.load_state_dict(ck['model']); model.eval(); protos = F.normalize(ck['proxies'], dim=1)
loader = lambda ids, bs=100: [X[ids[i:i+bs]] for i in range(0, len(ids), bs)]
space = UnitSpace(model, n_mlp_groups=8); P = space.params.numpy(); TOT = space.total_params
E_A = space.embed_all(loader(A), dev); E_B = space.embed_all(loader(B), dev)
space.record_means(loader(A), dev); W = unit_costs(space, loader(A, 50), dev, k=32).numpy()
dec = lambda E: (E @ protos.T).argmax(1)
t2 = (E_A @ protos.T).topk(2, 1).values; tau = ((t2[:, 0] - t2[:, 1]) / 2).numpy()
lad = []
for s in [1.0, 0.5, 0.35, 0.25, 0.18, 0.12, 0.09, 0.06, 0.04, 0.03]:
    z, _ = solve_cvar(W**2, tau**2, P, alpha=0.1, kappa=(1.3*s)**2)
    if P @ z == 0 or (lad and abs(P @ z - lad[-1][0]) < 1): continue
    lad.append((P @ z, (dec(space.embed_all(loader(B), dev, z=z)) == dec(E_B)).numpy()))
print('ladder removed %:', [round(100*b/TOT, 1) for b, _ in lad])
print('ladder disagreement on all of B:', [round(1-a.mean(), 3) for _, a in lad])
out = {}
for ALPHA in [0.05, 0.1]:
    DELTA, viol, fr = 0.1, 0, []
    for rep in range(500):
        perm = np.random.default_rng(rep).permutation(len(B)); b1, b2 = perm[:len(B)//2], perm[len(B)//2:]
        k = ltt_fixed_sequence([1 - a[b1].mean() for _, a in lad], len(b1), ALPHA, DELTA)
        if k < 0: fr.append(0); continue
        fr.append(lad[k][0] / TOT); viol += (1 - lad[k][1][b2].mean()) > ALPHA
    out[ALPHA] = dict(violation_rate=viol/500, mean_removed=float(np.mean(fr)))
    print(f'alpha={ALPHA}, delta={DELTA}, n_cal={len(B)//2}: violation rate {viol/500:.3f} (<= {DELTA}), mean params removed {100*np.mean(fr):.1f}%')
json.dump(out, open('results_poc_ltt.json', 'w'), indent=1)
