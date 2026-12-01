"""One run = one (model, dataset). Label-free, training-free GRACE compression + baselines + certificate.

  python scripts/run_grace.py --model vit_small_patch16_dinov3.lvd1689m --dataset cub \
      --data_root /kaggle/working/data/cub --out_root /kaggle/working/outputs

Outputs in <out_root>/<dataset>/<model>/ :
  log.txt          human-readable log
  results.json     all numbers (tightness, baselines at each budget, path curve, LTT, export/speed)
  curve.csv        GRACE path: removed params vs agreement / R@1 / drift on split C (+ baselines)
  fig_tradeoff.png agreement & R@1 vs removed params, all methods
  path_masks.npy   nested removal masks of the GRACE path (one row per stage; 1 = unit removed)
  units.json       unit list (layer, kind, index, params) to read the masks
  W_ridge_A.npy    compensation-aware first-order costs on split A (N_A x U)
  splits.npz       image indices of splits A/B/C
"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F, timm
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from grace import (UnitSpace2, unit_costs, unit_costs2, solve_budget, corp_like, random_units,
                   ltt_fixed_sequence, export_pruned, embed)
from grace.data import load_cache, Batches

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--dataset', required=True)
ap.add_argument('--data_root', required=True)
ap.add_argument('--out_root', default='outputs')
ap.add_argument('--cache_dir', default='/tmp/cache')
ap.add_argument('--n_A', type=int, default=1000, help='unlabelled calibration images for selection')
ap.add_argument('--groups', type=int, default=16, help='MLP neuron groups per layer')
ap.add_argument('--k', type=int, default=16, help='random Jacobian projections')
ap.add_argument('--bs', type=int, default=256, help='eval batch size')
ap.add_argument('--cost_bs', type=int, default=32, help='batch size for the backward passes')
ap.add_argument('--step', type=float, default=0.05, help='fraction of params removed per re-linearisation stage')
ap.add_argument('--budgets', default='0.3,0.45,0.6,0.7')
ap.add_argument('--alphas', default='0.05,0.1')
ap.add_argument('--delta', type=float, default=0.1)
ap.add_argument('--workers', type=int, default=2)
ap.add_argument('--save_model', type=int, default=0, help='save the exported pruned model of each budget (.pt)')
ap.add_argument('--pretrained', type=int, default=1)
ap.add_argument('--img_size', type=int, default=0, help='debug only')
ap.add_argument('--max_imgs', type=int, default=0, help='debug only')
args = ap.parse_args()

tag = args.model.replace('/', '_')
OUT = os.path.join(args.out_root, args.dataset, tag)
os.makedirs(OUT, exist_ok=True)
if os.path.exists(os.path.join(OUT, 'results.json')):
    print('already done:', OUT); sys.exit(0)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(0); np.random.seed(0)
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.benchmark = True
BUDGETS = [float(b) for b in args.budgets.split(',')]
ALPHAS = [float(a) for a in args.alphas.split(',')]
logf = open(os.path.join(OUT, 'log.txt'), 'a')
T0 = time.time()
def say(*a):
    s = ' '.join(str(x) for x in a)
    s = f'[{time.time()-T0:6.0f}s] ' + s
    print(s, flush=True); logf.write(s + '\n'); logf.flush()

amp = (lambda: torch.autocast('cuda', dtype=torch.float16)) if dev == 'cuda' else (lambda: torch.autocast('cpu', enabled=False))

# ------------------------------------------------------------------ model + cached data
kw = dict(img_size=args.img_size) if args.img_size else {}
model = timm.create_model(args.model, pretrained=bool(args.pretrained), num_classes=0, **kw).to(dev).eval()
cache, cfg = load_cache(args.data_root, model, args.cache_dir, workers=args.workers, log=say)
X8, LAB = cache['x'], cache['y']
N = len(LAB)
perm = np.random.default_rng(0).permutation(N)
if args.max_imgs:
    perm = perm[:args.max_imgs]
nA = min(args.n_A, len(perm) // 3)
SPL = dict(A=perm[:nA], B=perm[nA:][:(len(perm) - nA) // 2], C=perm[nA:][(len(perm) - nA) // 2:])
np.savez(os.path.join(OUT, 'splits.npz'), **SPL)
Y = {s: LAB[torch.as_tensor(i)] for s, i in SPL.items()}
say(f'{args.model} on {args.dataset}: eval classes {len(cache["classes"]) - len(cache["classes"])//2}, '
    f'images A {len(SPL["A"])} (calibration, unlabelled) B {len(SPL["B"])} (certificate) C {len(SPL["C"])} (report) | gpu {dev}')
xl = lambda s, bs=args.bs: Batches(X8, SPL[s], bs, cfg, dev)

sp = UnitSpace2(model, n_mlp_groups=args.groups)
P = sp.params.numpy(); U = len(P); TOT = sp.total_params
json.dump([dict(layer=u.layer, kind=u.kind, idx=u.idx, params=u.params) for u in sp.units], open(os.path.join(OUT, 'units.json'), 'w'))
say(f'units {U} (heads {sum(u.kind=="head" for u in sp.units)}, mlp groups {sum(u.kind=="mlp" for u in sp.units)}), '
    f'params {TOT/1e6:.2f}M, removable {P.sum()/1e6:.2f}M')
with torch.no_grad(), amp():
    sp.record_stats(xl('A'), dev)
say('calibration statistics done')

def emb(s, z=None, fill='ridge'):
    with amp():
        return sp.embed_all(xl(s), dev, z=z, fill=fill).float()
E = {s: emb(s) for s in 'ABC'}

# label-free decisions: retrieval top-1 identity, nearest k-means prototype (pseudo-classes)
K = max(2, len(cache['classes']) - len(cache['classes']) // 2)
protos = F.normalize(torch.tensor(KMeans(K, n_init=4, random_state=0).fit(E['A'].numpy()).cluster_centers_,
                                  dtype=torch.float32), dim=1)
dec_p = lambda Ex: (Ex @ protos.T).argmax(1)
def dec_r(Ex):
    S = Ex @ Ex.T; S.fill_diagonal_(-2); return S.argmax(1)
def metrics(s, Ec):
    return dict(r_agree=(dec_r(Ec) == dec_r(E[s])).float().mean().item(),
                p_agree=(dec_p(Ec) == dec_p(E[s])).float().mean().item(),
                R1=(Y[s][dec_r(Ec)] == Y[s]).float().mean().item(),
                drift=(Ec - E[s]).norm(dim=1).mean().item())
FULL = {s: metrics(s, E[s]) for s in 'BC'}
say(f'full model R@1: B {FULL["B"]["R1"]:.4f}  C {FULL["C"]["R1"]:.4f}')
t2 = (E['A'] @ protos.T).topk(2, 1).values
tau = ((t2[:, 0] - t2[:, 1]) / 2).numpy()
wmargin = 1 / np.maximum(tau, np.quantile(tau, 0.1)) ** 2

# ------------------------------------------------------------------ costs
xa = lambda: Batches(X8, SPL['A'], args.cost_bs, cfg, dev)
t0 = time.time(); W_mean = unit_costs(sp, xa(), dev, k=args.k, amp=amp).numpy(); say(f'costs, mean fill: {time.time()-t0:.0f}s')
t0 = time.time(); W_rdg = unit_costs2(sp, xa(), dev, k=args.k, fill='ridge', amp=amp).numpy(); say(f'costs, ridge fill: {time.time()-t0:.0f}s')
np.save(os.path.join(OUT, 'W_ridge_A.npy'), W_rdg.astype(np.float32))

rng = np.random.default_rng(1); tight = []
for size in [max(1, U // 16), U // 8, U // 4]:
    z = np.zeros(U); z[rng.choice(U, size, replace=False)] = 1
    d = (emb('A', z) - E['A']).norm(dim=1).numpy(); p = np.sqrt((W_rdg ** 2) @ z)
    tight.append(dict(units=int(size), spearman=float(spearmanr(p, d).correlation),
                      median_true_over_pred=float(np.median(d / np.maximum(p, 1e-9)))))
    say(f'  cost-model tightness, {size} random units: spearman {tight[-1]["spearman"]:.3f}, '
        f'median true/pred drift {tight[-1]["median_true_over_pred"]:.3f}')

# ------------------------------------------------------------------ GRACE: iterative path
t0 = time.time(); path, z, W_s, done = [], np.zeros(U), W_rdg, 0.0
while done < max(BUDGETS) * TOT - 1:
    target = min(max(BUDGETS), done / TOT + args.step) * TOT
    if done > 0:
        W_s = unit_costs2(sp, xa(), dev, k=args.k, fill='ridge', z_fixed=z, amp=amp).numpy()
    z, info = solve_budget(W_s ** 2, P, target, weights=wmargin, fixed=z)
    done = P @ z; path.append(z.copy())
    say(f'  GRACE stage {len(path)}: removed {100*done/TOT:.1f}% params')
T_GRACE = time.time() - t0
np.save(os.path.join(OUT, 'path_masks.npy'), np.array(path, dtype=np.int8))
say(f'GRACE path: {len(path)} stages in {T_GRACE:.0f}s')

R = dict(args=vars(args), model=args.model, dataset=args.dataset, total_params=TOT, full=FULL,
         tightness=tight, time_grace_s=T_GRACE, budgets={}, curve=[], ltt={}, export=[])

# curve of the nested path on C (and B for LTT)
EB_path = []
for z_ in path:
    EB_path.append(emb('B', z_))
    m = metrics('C', emb('C', z_)); m['removed'] = float(P @ z_ / TOT); R['curve'].append(m)

# ------------------------------------------------------------------ baselines at equal budgets
for b in BUDGETS:
    budget = b * TOT
    z_it = next(zz for zz in path if P @ zz >= budget - 1)
    t0 = time.time()
    cands = {'random (mean fill)': (random_units(P, budget, 1), 'mean'),
             'global first-order (mean fill)': (solve_budget(W_mean ** 2, P, budget)[0], 'mean'),
             'CORP-like (local, uniform, ridge)': (corp_like(sp, P, budget), 'ridge'),
             'GRACE one-shot': (solve_budget(W_rdg ** 2, P, budget, weights=wmargin)[0], 'ridge'),
             'GRACE': (z_it, 'ridge')}
    say(f'=== remove {100*b:.0f}% params (selection {time.time()-t0:.0f}s) | full R@1(C) {FULL["C"]["R1"]:.4f}')
    say('%-34s %8s %8s %8s %8s %7s' % ('method', 'removed', 'r_agree', 'p_agree', 'R@1', 'drift'))
    R['budgets'][str(b)] = {}
    for name, (zz, fill) in cands.items():
        m = metrics('C', emb('C', zz, fill)); m['removed'] = float(P @ zz / TOT); R['budgets'][str(b)][name] = m
        say('%-34s %7.1f%% %8.3f %8.3f %8.4f %7.3f' % (name, 100 * m['removed'], m['r_agree'], m['p_agree'], m['R1'], m['drift']))

# ------------------------------------------------------------------ Learn-then-Test certificate
for task, dec in [('retrieval', dec_r), ('prototype', dec_p)]:
    risks = [1 - (dec(EB) == dec(E['B'])).float().mean().item() for EB in EB_path]
    for a in ALPHAS:
        k = ltt_fixed_sequence(risks, len(SPL['B']), a, args.delta)
        entry = dict(risks_B=risks, index=k)
        if k >= 0:
            mC = R['curve'][k]
            entry.update(removed=mC['removed'], disagreement_C=1 - (mC['r_agree'] if task == 'retrieval' else mC['p_agree']),
                         R1_C=mC['R1'])
            say(f'LTT[{task}, alpha={a}, delta={args.delta}]: certified {100*mC["removed"]:.1f}% removed; '
                f'held-out C disagreement {entry["disagreement_C"]:.3f} (<= {a}?), R@1 {mC["R1"]:.4f}')
        else:
            say(f'LTT[{task}, alpha={a}]: no level certified')
        R['ltt'][f'{task}@{a}'] = entry

# ------------------------------------------------------------------ physical export + speed
@torch.no_grad()
def speed(m, x, reps=20):
    with amp():
        for _ in range(3): embed(m, x)
        if dev == 'cuda': torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(reps): embed(m, x)
        if dev == 'cuda': torch.cuda.synchronize()
    return x.shape[0] * reps / (time.time() - t0)
x = next(iter(xl('C', 128)))
sp.clear_mask(); ips_full = speed(model, x)
for b in BUDGETS:
    zz = next(z_ for z_ in path if P @ z_ >= b * TOT - 1)
    pm = export_pruned(sp, zz)
    with torch.no_grad():
        diff = (sp.embed_all([x[:32]], dev, z=zz, fill='ridge').float() - embed(pm, x[:32]).float().cpu()).abs().max().item()
    e = dict(budget=b, params=int(sum(p.numel() for p in pm.parameters())), img_per_s=speed(pm, x),
             img_per_s_full=ips_full, max_abs_diff=diff)
    e['speedup'] = e['img_per_s'] / ips_full
    R['export'].append(e)
    say(f'export {100*b:.0f}%: {e["params"]/1e6:.2f}M params, {e["img_per_s"]:.0f} img/s vs {ips_full:.0f} '
        f'(x{e["speedup"]:.2f}), max |diff| vs masked model {diff:.1e}')
    if args.save_model:
        torch.save(pm.cpu(), os.path.join(OUT, f'pruned_{int(100*b)}.pt'))
    del pm
if dev == 'cuda':
    torch.cuda.empty_cache()

# ------------------------------------------------------------------ files
with open(os.path.join(OUT, 'curve.csv'), 'w') as f:
    f.write('method,removed,r_agree,p_agree,R1,drift\n')
    for m in R['curve']:
        f.write(f'GRACE path,{m["removed"]:.4f},{m["r_agree"]:.4f},{m["p_agree"]:.4f},{m["R1"]:.4f},{m["drift"]:.4f}\n')
    for b, d in R['budgets'].items():
        for name, m in d.items():
            f.write(f'{name},{m["removed"]:.4f},{m["r_agree"]:.4f},{m["p_agree"]:.4f},{m["R1"]:.4f},{m["drift"]:.4f}\n')
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for i, (key, lab) in enumerate([('r_agree', 'retrieval top-1 agreement'), ('p_agree', 'prototype agreement'), ('R1', 'R@1 (labels, report only)')]):
        xs = [100 * m['removed'] for m in R['curve']]
        ax[i].plot(xs, [m[key] for m in R['curve']], 'o-', label='GRACE (path)', lw=2)
        for name in ['random (mean fill)', 'global first-order (mean fill)', 'CORP-like (local, uniform, ridge)', 'GRACE one-shot']:
            pts = [(100 * R['budgets'][b][name]['removed'], R['budgets'][b][name][key]) for b in R['budgets']]
            ax[i].plot(*zip(*pts), 's--', label=name, alpha=.8)
        if key == 'R1':
            ax[i].axhline(FULL['C']['R1'], color='k', ls=':', label='full model')
        ax[i].set_xlabel('% parameters removed'); ax[i].set_title(lab); ax[i].grid(alpha=.3)
    ax[0].legend(fontsize=8)
    fig.suptitle(f'{args.model} on {args.dataset}'); fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_tradeoff.png'), dpi=130)
except Exception as ex:
    say('plot failed:', ex)
R['time_total_s'] = time.time() - T0
json.dump(R, open(os.path.join(OUT, 'results.json'), 'w'), indent=1)
say(f'DONE in {R["time_total_s"]/60:.1f} min -> {OUT}')
