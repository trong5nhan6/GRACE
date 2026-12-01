"""Fix for tiny retrieval margins: change the DECISION being certified (all label-free).
 (a) retrieval, cluster-level: decision = k-means cluster of the top-1 neighbour (pseudo-labels from
     the full model); competitors = items of OTHER clusters only. Lemma unchanged (gallery compressed): rho=4.
 (b) prototype / zero-shot classification: class prototypes fixed (like CLIP text tower, not compressed):
     |Δs| <= d_q  ->  certified if d_q < m_q / 2.
Cost model: l2 (sqrt of sum of squared first-order effects), kappa calibrated on random sets."""
import sys, time, json, numpy as np, torch, torch.nn.functional as F, timm
from sklearn.datasets import load_digits
from sklearn.cluster import KMeans
sys.path.insert(0, '..')
from grace import *
torch.manual_seed(0); torch.set_num_threads(2); dev = 'cpu'
X, y = load_digits(return_X_y=True)
X = ((torch.tensor(X, dtype=torch.float32).view(-1, 1, 8, 8) / 16.0) - 0.3) / 0.35; y = torch.tensor(y)
ck = torch.load('toy_encoder.pt', weights_only=False)
A, B = ck['A'], ck['B']
model = timm.models.VisionTransformer(img_size=8, patch_size=2, in_chans=1, num_classes=0, embed_dim=96, depth=6, num_heads=6, mlp_ratio=4.0)
model.load_state_dict(ck['model']); model.eval()
protos = F.normalize(ck['proxies'], dim=1)
loader = lambda ids, bs=100: [X[ids[i:i+bs]] for i in range(0, len(ids), bs)]
space = UnitSpace(model, n_mlp_groups=8); P = space.params.numpy(); U = len(P)
E_A = space.embed_all(loader(A), dev); E_B = space.embed_all(loader(B), dev)
space.record_means(loader(A), dev)
W = unit_costs(space, loader(A, 50), dev, k=32).numpy()
OUT = {}

# diagnosis
S = E_A @ E_A.T; S.fill_diagonal_(-2); top = S.topk(2, 1)
m = (top.values[:, 0] - top.values[:, 1]).numpy()
same = (y[A][top.indices[:, 0]] == y[A][top.indices[:, 1]]).numpy()
small = m < np.quantile(m, 0.5)
OUT['diag_frac_top1_top2_same_class_among_small_margin'] = float(same[small].mean())
print(f'among queries with below-median margin, top-1 and top-2 share a class in {same[small].mean()*100:.0f}% of cases')

# kappa for l2 from random sets
rng = np.random.default_rng(0); R = []
for size in [4, 8, 16, 24, 32]:
    for r in range(3):
        z = np.zeros(U); z[rng.choice(U, size, replace=False)] = 1
        d = (space.embed_all(loader(A), dev, z=z) - E_A).norm(dim=1).numpy()
        R.append(d / np.maximum(np.sqrt(W**2 @ z), 1e-9))
kappa = float(np.quantile(np.concatenate(R), 0.9)); print(f'kappa_l2 = {kappa:.3f}')

def run(name, tau_A, decide, ALPHAS=(0.01, 0.02, 0.05, 0.1, 0.2)):
    """tau_A: per-image drift budget on A; decide(E, ids) -> decision vector."""
    print(f'\n== {name}:  tau quantiles (10/50%) {np.quantile(tau_A,[.1,.5]).round(4)}')
    dA, dB = decide(E_A, 'A'), decide(E_B, 'B')
    rows = []
    for a in ALPHAS:
        t0 = time.time(); z, info = solve_cvar(W**2, tau_A**2, P, alpha=a, kappa=kappa**2); dt = time.time()-t0
        budget = P @ z
        res = dict(alpha_pred=a, removed=float(budget/space.total_params), solve_s=round(dt, 2))
        for meth, zz in [('MARC', z), ('meancost', greedy_by_mean_cost(W, P, budget)), ('random', random_units(P, budget, 1))]:
            EA_c = space.embed_all(loader(A), dev, z=zz); EB_c = space.embed_all(loader(B), dev, z=zz)
            res[meth+'_agreeA'] = float((decide(EA_c, 'A') == dA).float().mean())
            res[meth+'_agreeB'] = float((decide(EB_c, 'B') == dB).float().mean())
            res[meth+'_accB'] = float(acc(EB_c, 'B')) if acc else None
        rows.append(res)
        print(f"  alpha {a:.2f}: removed {res['removed']*100:5.1f}% ({dt:.1f}s) | agree(B) MARC {res['MARC_agreeB']:.3f}  "
              f"meancost {res['meancost_agreeB']:.3f}  random {res['random_agreeB']:.3f} | acc(B) {res['MARC_accB']:.3f}/{res['meancost_accB']:.3f}/{res['random_accB']:.3f}")
    return rows

# (b) prototype classification (zero-shot-like): decision = argmax over fixed prototypes
cls = lambda E, s: (E @ protos.T).argmax(1)
acc = lambda E, s: (cls(E, s) == (y[A] if s == 'A' else y[B])).float().mean()
logit = E_A @ protos.T; t2 = logit.topk(2, 1).values
tau_cls = ((t2[:, 0] - t2[:, 1]) / 2).numpy()
print(f'full-model prototype accuracy on B: {acc(E_B, "B"):.4f}')
OUT['prototype_cls'] = run('prototype classification (rho=2, query side only)', tau_cls, cls)

# (a) cluster-level retrieval: pseudo-labels by k-means on full-model embeddings of each split
K = 10
km = {s: torch.tensor(KMeans(K, n_init=10, random_state=0).fit_predict(E.numpy())) for s, E in [('A', E_A), ('B', E_B)]}
def cl_decide(E, s):
    S = E @ E.T; S.fill_diagonal_(-2); return km[s][S.argmax(1)]
acc = lambda E, s: ((lambda S: (y[A if s=='A' else B][S.argmax(1)] == y[A if s=='A' else B]).float().mean())((E @ E.T).fill_diagonal_(-2)))
S = (E_A @ E_A.T).fill_diagonal_(-2); g1 = S.argmax(1)
other = km['A'][None, :] != km['A'][g1][:, None]
m_cl = (S[torch.arange(len(A)), g1] - torch.where(other, S, torch.full_like(S, -2)).max(1).values).double()
nn2 = torch.stack([g1, torch.where(other, S, torch.full_like(S, -2)).argmax(1)], 1)
tau_ret = image_thresholds(nn2, m_cl).numpy()
print(f'\nfull-model R@1 on B: {acc(E_B, "B"):.4f}; cluster purity A: {np.mean([(y[A][km["A"]==c].mode().values==y[A][km["A"]==c]).float().mean() for c in range(K)]):.3f}')
OUT['cluster_retrieval'] = run('cluster-level retrieval (rho=4, gallery compressed)', tau_ret, cl_decide)
json.dump(OUT, open('results_poc_margins.json', 'w'), indent=1)
