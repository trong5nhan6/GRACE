"""Decisive test: at EQUAL removed params, does margin-aware MILP selection preserve decisions better
than margin-agnostic ranking (mean cost / param) and random?  kappa is used as an aggressiveness knob
to span 0-60% removal; the final level is chosen by LTT on true agreement (tight, label-free)."""
import sys, json, numpy as np, torch, torch.nn.functional as F, timm
from sklearn.datasets import load_digits
sys.path.insert(0, '..')
from grace import *
torch.manual_seed(0); torch.set_num_threads(2); dev = 'cpu'
X, y = load_digits(return_X_y=True)
X = ((torch.tensor(X, dtype=torch.float32).view(-1, 1, 8, 8) / 16.0) - 0.3) / 0.35; y = torch.tensor(y)
ck = torch.load('toy_encoder.pt', weights_only=False); A, B = ck['A'], ck['B']
model = timm.models.VisionTransformer(img_size=8, patch_size=2, in_chans=1, num_classes=0, embed_dim=96, depth=6, num_heads=6, mlp_ratio=4.0)
model.load_state_dict(ck['model']); model.eval()
protos = F.normalize(ck['proxies'], dim=1)
loader = lambda ids, bs=100: [X[ids[i:i+bs]] for i in range(0, len(ids), bs)]
space = UnitSpace(model, n_mlp_groups=8); P = space.params.numpy(); U = len(P); TOT = space.total_params
E_A = space.embed_all(loader(A), dev); E_B = space.embed_all(loader(B), dev)
space.record_means(loader(A), dev)
W = unit_costs(space, loader(A, 50), dev, k=32).numpy()
yA, yB = y[A], y[B]

def nn_label_dec(E):            # retrieval decision used for R@1: label-free identity of top-1 item
    S = E @ E.T; S.fill_diagonal_(-2); return S.argmax(1)
tasks = {
  'prototype-cls': dict(
      dec=lambda E: (E @ protos.T).argmax(1),
      acc=lambda E, yy: ((E @ protos.T).argmax(1) == yy).float().mean().item(),
      tau=lambda E: ((lambda t: (t[:, 0] - t[:, 1]) / 2)((E @ protos.T).topk(2, 1).values)).numpy()),
  'retrieval': dict(
      dec=nn_label_dec,
      acc=lambda E, yy: (yy[nn_label_dec(E)] == yy).float().mean().item(),
      tau=lambda E: (lambda nn, m: image_thresholds(nn, m).numpy())(*neighbours(E))),
}
OUT = {}
for tname, T in tasks.items():
    tau = T['tau'](E_A)
    print(f'\n===== {tname}: full acc(B) = {T["acc"](E_B, yB):.4f}')
    print('%-6s %8s | %-26s | %-26s' % ('scale', 'removed', 'agreement(B) MARC/mean/rand', 'acc(B) MARC/mean/rand'))
    rows = []
    for scale in [1.0, 0.5, 0.25, 0.12, 0.06, 0.03, 0.015]:
        z, info = solve_cvar(W**2, tau**2, P, alpha=0.1, kappa=(1.3*scale)**2)
        budget = P @ z
        if budget == 0: continue
        r = dict(scale=scale, removed=float(budget/TOT), gap=info['gap'])
        for meth, zz in [('MARC', z), ('mean', greedy_by_mean_cost(W, P, budget)),
                         ('rand', np.mean if False else None)]:
            if meth == 'rand':
                ag, ac = [], []
                for sd in range(5):
                    Ec = space.embed_all(loader(B), dev, z=random_units(P, budget, sd))
                    ag.append((T['dec'](Ec) == T['dec'](E_B)).float().mean().item()); ac.append(T['acc'](Ec, yB))
                r['rand_agree'], r['rand_acc'] = float(np.mean(ag)), float(np.mean(ac))
            else:
                Ec = space.embed_all(loader(B), dev, z=zz)
                r[meth+'_agree'] = (T['dec'](Ec) == T['dec'](E_B)).float().mean().item(); r[meth+'_acc'] = T['acc'](Ec, yB)
        rows.append(r)
        print('%-6.3f %7.1f%% | %.3f / %.3f / %.3f        | %.3f / %.3f / %.3f' % (scale, 100*r['removed'],
              r['MARC_agree'], r['mean_agree'], r['rand_agree'], r['MARC_acc'], r['mean_acc'], r['rand_acc']))
    OUT[tname] = rows
json.dump(OUT, open('results_poc_ladder.json', 'w'), indent=1)
