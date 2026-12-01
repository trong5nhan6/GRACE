"""Proof-of-concept of MARC on CPU, no downloads.
A small timm ViT is trained on sklearn's bundled 8x8 digits ONLY to obtain a 'pretrained' encoder;
everything after that is training-free and label-free (labels only used to REPORT R@1).

Steps: (1) train toy ViT  (2) mean + first-order costs on split A (unlabelled)
       (3) tightness of the cost model  (4) MILP ladder vs. margin-agnostic baselines
       (5) Learn-then-Test certificate on split B, coverage check over random splits.
"""
import json, time, math, sys
import numpy as np, torch, torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import timm
sys.path.insert(0, '..')
from grace import *

torch.manual_seed(0); np.random.seed(0)
torch.set_num_threads(2)
dev = 'cpu'
OUT = {}

# ---------------------------------------------------------------- data + toy encoder
X, y = load_digits(return_X_y=True)
X = torch.tensor(X, dtype=torch.float32).view(-1, 1, 8, 8) / 16.0
X = (X - 0.3) / 0.35
y = torch.tensor(y)
idx = np.arange(len(y))
tr, rest = train_test_split(idx, train_size=1000, stratify=y, random_state=0)
A, B = train_test_split(rest, train_size=400, stratify=y[rest], random_state=0)
print(f'train {len(tr)}  calib-A {len(A)}  eval-B {len(B)}')

model = timm.models.VisionTransformer(img_size=8, patch_size=2, in_chans=1, num_classes=0,
                                      embed_dim=96, depth=6, num_heads=6, mlp_ratio=4.0)
proxies = torch.nn.Parameter(torch.randn(10, 96) * 0.1)      # cosine (NormSoftmax) head, as in DML
opt = torch.optim.AdamW(list(model.parameters()) + [proxies], lr=1e-3, weight_decay=0.05)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 80)
t0 = time.time()
for ep in range(80):
    model.train()
    perm = torch.tensor(tr)[torch.randperm(len(tr))]
    for i in range(0, len(perm), 64):
        b = perm[i:i + 64]
        xb = X[b]
        sh = np.random.randint(-1, 2, size=2)
        xb = torch.roll(xb, shifts=tuple(sh), dims=(2, 3))
        logits = 16.0 * embed(model, xb) @ F.normalize(proxies, dim=1).T
        loss = F.cross_entropy(logits, y[b], label_smoothing=0.1)
        opt.zero_grad(); loss.backward(); opt.step()
    sched.step()
model.eval()
for p in model.parameters():
    p.requires_grad_(True)
print(f'trained in {time.time()-t0:.0f}s')
torch.save(dict(model=model.state_dict(), proxies=proxies.detach(), tr=tr, A=A, B=B), 'toy_encoder.pt')

def loader(ids, bs=100):
    return [X[ids[i:i + bs]] for i in range(0, len(ids), bs)]

space = UnitSpace(model, n_mlp_groups=8)
U = len(space.units)
P = space.params.numpy()
print(f'units: {U}  (heads {sum(u.kind=="head" for u in space.units)}, mlp groups {sum(u.kind=="mlp" for u in space.units)}); '
      f'removable params {P.sum()/1e3:.0f}k of {space.total_params/1e3:.0f}k')

E_A = space.embed_all(loader(A), dev); E_B = space.embed_all(loader(B), dev)
OUT['R1_full_B'] = recall_at_1(E_B, y[B])
print(f'full model R@1 on B: {OUT["R1_full_B"]:.4f}')

# ---------------------------------------------------------------- step 2: costs (label-free)
space.record_means(loader(A), dev)
t0 = time.time()
W_A = unit_costs(space, loader(A, 50), dev, k=32)
print(f'costs on A: {tuple(W_A.shape)} in {time.time()-t0:.1f}s')

def true_drift(z, ids, E_full):
    Ec = space.embed_all(loader(ids), dev, z=z)
    return (Ec - E_full).norm(dim=1), Ec

# ---------------------------------------------------------------- step 3: tightness of the cost model
# two predictors of the drift of a removal set S:
#   l1: d_i(S) <= sum_u w_iu        (triangle inequality: sound for the first-order model, loose)
#   l2: d_i(S) ~ sqrt(sum_u w_iu^2) (effects ~orthogonal: tighter, approximate)
rng = np.random.default_rng(0)
Wn = W_A.numpy()
single = []
for u in rng.choice(U, 20, replace=False):
    z = np.zeros(U); z[u] = 1
    d, _ = true_drift(z, A, E_A)
    single.append((Wn[:, u], d.numpy()))
pred1 = np.concatenate([s_[0] for s_ in single]); true1 = np.concatenate([s_[1] for s_ in single])
sets = []
for size in [4, 8, 16, 24, 32, 40]:
    for r in range(3):
        z = np.zeros(U); z[rng.choice(U, size, replace=False)] = 1
        d, _ = true_drift(z, A, E_A)
        sets.append((size, z, d.numpy()))
def pred(mode, z):
    return Wn @ z if mode == 'l1' else np.sqrt((Wn ** 2) @ z)
T = dict(single_unit_spearman=float(spearmanr(pred1, true1).correlation),
         single_unit_median_true_over_pred=float(np.median(true1 / np.maximum(pred1, 1e-9))))
print('tightness single-unit: spearman %.3f, median true/pred %.3f' % (T['single_unit_spearman'], T['single_unit_median_true_over_pred']))
kappa = {}
for mode in ['l1', 'l2']:
    T[mode] = []
    ratios = []
    for size, z, t in sets:
        p = pred(mode, z); r = t / np.maximum(p, 1e-9); ratios.append(r)
        T[mode].append(dict(size=size, spearman=float(spearmanr(p, t).correlation), median_true_over_pred=float(np.median(r)),
                            q90_true_over_pred=float(np.quantile(r, 0.9))))
    kappa[mode] = float(np.quantile(np.concatenate(ratios), 0.9))
    print(f'  [{mode}] kappa(90% q of true/pred over random sets) = {kappa[mode]:.3f}')
    for e in T[mode][::3]:
        print('     size %2d: spearman %.3f  median true/pred %.3f' % (e['size'], e['spearman'], e['median_true_over_pred']))
T['kappa_init'] = kappa
OUT['tightness'] = T

# ---------------------------------------------------------------- step 4: MILP ladder (predict -> verify on A)
nn_A, m_A = neighbours(E_A)
OUT['margin_quantiles_A'] = np.quantile(m_A.numpy(), [0.05, 0.1, 0.25, 0.5]).tolist()
print('margin quantiles A (5/10/25/50%):', np.round(OUT['margin_quantiles_A'], 4))
tau = image_thresholds(nn_A, m_A).numpy()
ALPHAS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4]
ladders = {}
for mode in ['l1', 'l2']:
    Amat = retrieval_loads(W_A, nn_A).numpy() if mode == 'l1' else Wn ** 2
    rhs = m_A.numpy() if mode == 'l1' else tau ** 2
    kap = kappa[mode] if mode == 'l1' else kappa[mode] ** 2
    # one predict-then-verify refinement of kappa at a middle alpha
    z, _ = solve_cvar(Amat, rhs, P, alpha=0.1, kappa=kap)
    if z.sum() > 0:
        d, _ = true_drift(z, A, E_A)
        r = d.numpy() / np.maximum(pred(mode, z), 1e-9)
        k_new = float(np.quantile(r, 0.9))
        kap = k_new if mode == 'l1' else k_new ** 2
        print(f'  [{mode}] kappa refined after verify: {k_new:.3f}')
    lad = []
    for a in ALPHAS:
        t0 = time.time()
        z, info = solve_cvar(Amat, rhs, P, alpha=a, kappa=kap)
        dt = time.time() - t0
        Ec = space.embed_all(loader(A), dev, z=z)
        lad.append(dict(alpha_pred=a, z=z, frac=float(P @ z / space.total_params), solve_s=dt, gap=info['gap'],
                        agreement_A=agreement(E_A, Ec)))
        print(f'  [{mode}] alpha_pred {a:.2f}: removes {lad[-1]["frac"]*100:5.1f}%, verify-agreement(A) {lad[-1]["agreement_A"]:.3f}, '
              f'solve {dt:.2f}s, gap {info["gap"]}')
    ladders[mode] = lad
ladder = ladders['l2']

# ---------------------------------------------------------------- evaluate on B vs baselines at equal params
rows = []
for L, L1 in zip(ladders['l2'], ladders['l1']):
    budget = P @ L['z']
    if budget == 0:
        continue
    for name, z in [('MARC-l2 (ours)', L['z']), ('MARC-l1 (ours)', L1['z']),
                    ('mean-cost ranking', greedy_by_mean_cost(W_A.numpy(), P, budget)),
                    ('random', random_units(P, budget, seed=1))]:
        Ec = space.embed_all(loader(B), dev, z=z)
        rows.append(dict(method=name, alpha_pred=L['alpha_pred'],
                         params_removed=float(P @ z / space.total_params),
                         agreement_B=agreement(E_B, Ec), R1_B=recall_at_1(Ec, y[B]),
                         heads_removed=int(sum(z[i] for i, u in enumerate(space.units) if u.kind == 'head')),
                         mlp_groups_removed=int(sum(z[i] for i, u in enumerate(space.units) if u.kind == 'mlp'))))
OUT['comparison'] = rows
print('\n%-18s %8s %9s %8s %6s %5s' % ('method', 'removed', 'agree(B)', 'R@1(B)', 'heads', 'mlpG'))
for r in rows:
    print('%-18s %7.1f%% %9.4f %8.4f %6d %5d' % (r['method'], 100 * r['params_removed'], r['agreement_B'],
                                                r['R1_B'], r['heads_removed'], r['mlp_groups_removed']))

# ---------------------------------------------------------------- step 5: LTT certificate + coverage check
ALPHA, DELTA = 0.05, 0.1
EB = {}
for i, L in enumerate(ladder):
    EB[i] = space.embed_all(loader(B), dev, z=L['z'])
viol, chosen_fracs, n_rep = 0, [], 200
for rep in range(n_rep):
    perm = np.random.default_rng(100 + rep).permutation(len(B))
    b1, b2 = perm[:len(B) // 2], perm[len(B) // 2:]
    risks = [1 - agreement(E_B[b1], EB[i][b1]) for i in range(len(ladder))]
    k = ltt_fixed_sequence(risks, len(b1), ALPHA, DELTA)
    if k < 0:
        chosen_fracs.append(0.0); continue
    chosen_fracs.append(ladder[k]['frac'])
    if 1 - agreement(E_B[b2], EB[k][b2]) > ALPHA:
        viol += 1
OUT['ltt'] = dict(alpha=ALPHA, delta=DELTA, n_cal=len(B) // 2, violation_rate=viol / n_rep,
                  mean_params_removed=float(np.mean(chosen_fracs)))
print(f'\nLTT (alpha={ALPHA}, delta={DELTA}, n={len(B)//2}): violation rate {viol/n_rep:.3f} '
      f'(must be <= {DELTA}), mean params removed {np.mean(chosen_fracs)*100:.1f}%')

for mode in ladders:
    for L in ladders[mode]:
        L['z'] = L['z'].astype(int).tolist()
OUT['ladders'] = ladders
json.dump(OUT, open('results_poc_digits.json', 'w'), indent=1)
print('saved results_poc_digits.json')
