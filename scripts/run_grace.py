"""One run = one (model, dataset). Label-free, training-free GRACE compression + baselines + certificate.

  python scripts/run_grace.py --model vit_small_patch16_dinov3.lvd1689m --dataset cub \
      --data_root /kaggle/working/data/cub --out_root /kaggle/working/outputs

Splits of the evaluation images (disjoint, random):
  A  calibration (unlabelled): statistics, costs, selection, k-means prototypes
  G  retrieval gallery, fixed before the certificate (decisions = nearest gallery item)
  B  certification queries (Learn-then-Test)
  C  report queries (held-out numbers; labels used ONLY for R@1)

Outputs in <out_root>/<dataset>/<model>/ :
  log.txt          human-readable log
  results.json     all numbers (tightness, baselines at each budget, path curve, LTT, coverage, export)
  curve.csv        GRACE path: removed params vs agreement / R@1 / drift on split C (+ every method)
  fig_tradeoff.png agreement & R@1 vs removed params, all methods
  path_masks.npy   nested removal masks of the GRACE path (one row per stage; 1 = unit removed)
  units.json       unit list (layer, kind, index, params) to read the masks
  W_ridge_A.npy    compensation-aware first-order costs on split A (N_A x U)
  splits.npz       image indices of splits A/G/B/C
"""
import argparse, json, os, sys, time
import numpy as np, torch, timm
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from grace import (UnitSpace2, unit_costs, solve_budget, random_units, decision_slack, margin_weights,
                   corp_like, flap_like, kwon_like, ziplm_like, ziplm_orders,
                   ltt_fixed_sequence, coverage_experiment, export_pruned, embed)
from grace.data import load_cache, Batches
from grace.evalkit import make_splits, Reference

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--dataset', required=True)
ap.add_argument('--data_root', required=True)
ap.add_argument('--out_root', default='outputs')
ap.add_argument('--cache_dir', default='/tmp/cache')
ap.add_argument('--n_A', type=int, default=1000, help='unlabelled calibration images for selection')
ap.add_argument('--n_G', type=int, default=1000, help='retrieval gallery images')
ap.add_argument('--gallery', default='compressed', choices=['compressed', 'full'],
                help='gallery indexed with the compressed model (symmetric) or kept at the full model')
ap.add_argument('--objective', default='both', choices=['both', 'proto', 'retrieval'],
                help='which decision margins weight the selection objective')
ap.add_argument('--cvar_alpha', type=float, default=0.0, help='>0: minimise CVaR of the per-image load instead of the mean')
ap.add_argument('--groups', type=int, default=16, help='MLP neuron groups per layer')
ap.add_argument('--k', type=int, default=16, help='random Jacobian projections')
ap.add_argument('--bs', type=int, default=256, help='eval batch size')
ap.add_argument('--cost_bs', type=int, default=32, help='batch size for backward passes and statistics')
ap.add_argument('--step', type=float, default=0.05, help='fraction of params removed per re-linearisation stage')
ap.add_argument('--recal_iters', type=int, default=1, help='statistics re-calibration passes per stage (0 = off)')
ap.add_argument('--ablate_no_recal', type=int, default=1, help='also run the path without re-calibration (ablation)')
ap.add_argument('--budgets', default='0.3,0.45,0.6,0.7')
ap.add_argument('--alphas', default='0.05,0.1')
ap.add_argument('--delta', type=float, default=0.1)
ap.add_argument('--cov_trials', type=int, default=200, help='random re-splits for the empirical coverage check')
ap.add_argument('--workers', type=int, default=2)
ap.add_argument('--save_model', type=int, default=0, help='save the exported pruned model of each budget (.pt)')
ap.add_argument('--pretrained', type=int, default=1)
ap.add_argument('--img_size', type=int, default=0, help='input size override (e.g. 224 for DINOv2)')
ap.add_argument('--site_dev', type=float, default=0.1,
                help='trust region: every site (heads / MLP of a layer) loses at most (budget fraction + site_dev) of its '
                     'parameters; 0 = uniform per site, <0 = unconstrained (global allocation)')
ap.add_argument('--dev_sweep', default='', help="extra GRACE paths with other site_dev values, e.g. '0,0.2,-1' (ablation)")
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
BUDGETS = sorted(float(b) for b in args.budgets.split(','))
ALPHAS = [float(a) for a in args.alphas.split(',')]
GAL_C = args.gallery == 'compressed'
logf = open(os.path.join(OUT, 'log.txt'), 'a')
T0 = time.time()
def say(*a):
    s = ' '.join(str(x) for x in a)
    s = f'[{time.time()-T0:6.0f}s] ' + s
    print(s, flush=True); logf.write(s + '\n'); logf.flush()

amp = (lambda: torch.autocast('cuda', dtype=torch.float16)) if dev == 'cuda' else (lambda: torch.autocast('cpu', enabled=False))

# ------------------------------------------------------------------ model + cached data + splits
kw = dict(img_size=args.img_size) if args.img_size else {}
model = timm.create_model(args.model, pretrained=bool(args.pretrained), num_classes=0, **kw).to(dev).eval()
cache, cfg = load_cache(args.data_root, model, args.cache_dir, workers=args.workers, log=say)
X8, LAB = cache['x'], cache['y']
SPL = make_splits(len(LAB), args.n_A, args.n_G, args.max_imgs)
nA, nG = len(SPL['A']), len(SPL['G'])
np.savez(os.path.join(OUT, 'splits.npz'), **SPL)
Y = {s: LAB[torch.as_tensor(i)] for s, i in SPL.items()}
n_eval_cls = len(cache['classes']) - len(cache['classes']) // 2
say(f'{args.model} on {args.dataset}: eval classes {n_eval_cls}, images A {nA} (calibration) G {nG} (gallery, '
    f'{args.gallery}) B {len(SPL["B"])} (certificate) C {len(SPL["C"])} (report) | gpu {dev}')
xl = lambda s, bs=args.bs: Batches(X8, SPL[s], bs, cfg, dev)
xa = lambda: Batches(X8, SPL['A'], args.cost_bs, cfg, dev)

sp = UnitSpace2(model, n_mlp_groups=args.groups)
GROUPS = np.array([2 * u.layer + (u.kind == 'mlp') for u in sp.units])   # one site per (layer, heads|MLP)
capf = lambda frac, dev: None if dev < 0 else min(1.0, frac + dev)
P = sp.params.numpy(); U = len(P); TOT = sp.total_params
json.dump([dict(layer=u.layer, kind=u.kind, idx=u.idx, params=u.params) for u in sp.units], open(os.path.join(OUT, 'units.json'), 'w'))
say(f'units {U} (heads {sum(u.kind=="head" for u in sp.units)}, mlp groups {sum(u.kind=="mlp" for u in sp.units)}), '
    f'params {TOT/1e6:.2f}M, removable {P.sum()/1e6:.2f}M')
with torch.no_grad(), amp():
    sp.record_stats(xa(), dev)
STATS0 = sp.get_stats()
say('calibration statistics done')

def emb(s, z=None, fill='ridge', scales=None):
    with amp():
        return sp.embed_all(xl(s), dev, z=z, fill=fill, scales=scales).float()
E = {s: emb(s) for s in 'AGBC'}

# ------------------------------------------------------------------ label-free decisions (shared protocol)
REF = Reference(E, Y, n_eval_cls)
protos = REF.protos

def evaluate(z, fill='ridge', scales=None, sets='C'):
    """metrics on C (+ per-image 0/1 losses on every split in `sets`) of the masked model."""
    out, loss = REF.evaluate(lambda s: emb(s, z, fill, scales), gallery_compressed=GAL_C and z is not None, sets=sets)
    if z is not None:
        out['removed'] = float(P @ z / TOT)
    return out, loss

FULL = REF.full_metrics()
say(f'full model (C): R@1 {FULL["R1"]:.4f}  20-NN acc {FULL["knn"]:.4f}')
tau = decision_slack(E['A'], protos, E['G'], gallery_compressed=GAL_C, objective=args.objective)
wmargin = margin_weights(tau)
cvar = args.cvar_alpha or None

# ------------------------------------------------------------------ costs (full model, statistics of the full model)
t0 = time.time(); W_zero = unit_costs(sp, xa(), dev, k=args.k, amp=amp, fill='zero').numpy(); say(f'costs, zero fill: {time.time()-t0:.0f}s')
t0 = time.time(); W_mean = unit_costs(sp, xa(), dev, k=args.k, amp=amp, fill='mean').numpy(); say(f'costs, mean fill: {time.time()-t0:.0f}s')
t0 = time.time(); W_rdg = unit_costs(sp, xa(), dev, k=args.k, amp=amp, fill='ridge').numpy(); say(f'costs, ridge fill: {time.time()-t0:.0f}s')
np.save(os.path.join(OUT, 'W_ridge_A.npy'), W_rdg.astype(np.float32))

# cost-model tightness: which aggregation of per-unit costs predicts the true drift?
rng = np.random.default_rng(1); tight = []
for size in [max(1, U // 16), U // 8, U // 4]:
    z = np.zeros(U); z[rng.choice(U, size, replace=False)] = 1
    d = (emb('A', z) - E['A']).norm(dim=1).numpy()
    p_ss, p_lin = np.sqrt((W_rdg ** 2) @ z), W_rdg @ z
    tight.append(dict(units=int(size),
                      spearman=float(spearmanr(p_ss, d).correlation),
                      median_true_over_pred=float(np.median(d / np.maximum(p_ss, 1e-9))),
                      spearman_linear=float(spearmanr(p_lin, d).correlation),
                      median_true_over_pred_linear=float(np.median(d / np.maximum(p_lin, 1e-9)))))
    say(f'  cost-model tightness, {size} random units: sum-of-squares spearman {tight[-1]["spearman"]:.3f} '
        f'true/pred {tight[-1]["median_true_over_pred"]:.3f} | linear spearman {tight[-1]["spearman_linear"]:.3f} '
        f'true/pred {tight[-1]["median_true_over_pred_linear"]:.3f}')

R = dict(args=vars(args), model=args.model, dataset=args.dataset, total_params=TOT, full=dict(C=FULL),
         splits={s: len(i) for s, i in SPL.items()}, tightness=tight, budgets={str(b): {} for b in BUDGETS},
         curve=[], ltt={}, coverage={}, export=[])

ROW = '  %-44s %7.1f%% %8.3f %8.3f %8.4f %8.4f %7.3f'
def report(b, name, m):
    R['budgets'][str(b)][name] = m
    say(ROW % (name, 100 * m['removed'], m['r_agree'], m['p_agree'], m['R1'], m['knn'], m['drift']))

# ------------------------------------------------------------------ one-shot baselines (statistics of the full model)
t0 = time.time(); ZORD = ziplm_orders(sp, P); say(f'ZipLM-like OBS orders: {time.time()-t0:.0f}s')
for b in BUDGETS:
    budget = b * TOT
    say(f'=== remove {100*b:.0f}% params | full R@1(C) {FULL["R1"]:.4f}')
    say('  %-44s %8s %8s %8s %8s %8s %7s' % ('method', 'removed', 'r_agree', 'p_agree', 'R@1', '20-NN', 'drift'))
    z_kw, sc_kw = kwon_like(sp, W_zero, P, budget)
    cands = {
        'Random (mean)': (random_units(P, budget, 1), 'mean', None),
        'Random (ridge)': (random_units(P, budget, 1), 'ridge', None),
        'Global-1st (mean)': (solve_budget(W_mean ** 2, P, budget)[0], 'mean', None),
        'Global-1st (ridge, no margin)': (solve_budget(W_rdg ** 2, P, budget)[0], 'ridge', None),
        'Kwon-like (Fisher + LS tuning)': (z_kw, 'scale', sc_kw),
        'FLAP-like (fluctuation, mean)': (flap_like(sp, P, budget), 'mean', None),
        'CORP-like (local uniform, ridge)': (corp_like(sp, P, budget), 'ridge', None),
        'ZipLM-like (local OBS, global, ridge)': (ziplm_like(sp, P, budget, ZORD), 'ridge', None),
        'GRACE one-shot': (solve_budget(W_rdg ** 2, P, budget, weights=wmargin, cvar_alpha=cvar,
                                        groups=GROUPS, cap=capf(b, args.site_dev))[0], 'ridge', None),
    }
    for name, (zz, fill, sc) in cands.items():
        report(b, name, evaluate(zz, fill, sc)[0])

# ------------------------------------------------------------------ GRACE path: re-linearise + re-calibrate
@torch.no_grad()
def speed(m, x, reps=20):
    with amp():
        for _ in range(3): embed(m, x)
        if dev == 'cuda': torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(reps): embed(m, x)
        if dev == 'cuda': torch.cuda.synchronize()
    return x.shape[0] * reps / (time.time() - t0)
xs = next(iter(xl('C', 128)))
sp.clear_mask(); IPS_FULL = speed(model, xs)

grid = sorted(set(np.round(np.arange(args.step, max(BUDGETS) + 1e-9, args.step), 4).tolist()) | set(BUDGETS))

def run_path(recal, evaluate_all, site_dev=None):
    """Nested path. Returns masks, per-stage metrics on C, per-stage losses on B and C."""
    sdev = args.site_dev if site_dev is None else site_dev   # (not 'dev': that is the torch device)
    sp.set_stats(STATS0)
    path, z, W_s, curve, losses = [], np.zeros(U), W_rdg, [], []
    for i, frac in enumerate(grid):
        if i > 0:
            W_s = unit_costs(sp, xa(), dev, k=args.k, amp=amp, fill='ridge', z_fixed=z).numpy()
        z, _ = solve_budget(W_s ** 2, P, frac * TOT, weights=wmargin, cvar_alpha=cvar, fixed=z,
                            groups=GROUPS, cap=capf(frac, sdev))
        if recal:
            with amp():
                sp.recalibrate(z, xa(), dev, iters=recal)
        path.append(z.copy())
        is_budget = any(abs(frac - b) < 1e-6 for b in BUDGETS)
        if evaluate_all or is_budget:
            m, loss = evaluate(z, 'ridge', sets='BC' if evaluate_all else 'C')
            m['stage'], m['target'] = i, frac
            curve.append(m); losses.append(loss)
            say(f'  stage {i+1}/{len(grid)}: removed {100*m["removed"]:.1f}%  r_agree {m["r_agree"]:.3f}  '
                f'p_agree {m["p_agree"]:.3f}  R@1 {m["R1"]:.4f}  20-NN {m["knn"]:.4f}')
        if evaluate_all and is_budget:            # export with THIS stage's statistics
            pm = export_pruned(sp, z)
            with torch.no_grad():
                diff = (sp.embed_all([xs[:32]], dev, z=z, fill='ridge').float() - embed(pm, xs[:32]).float().cpu()).abs().max().item()
            e = dict(budget=frac, params=int(sum(p.numel() for p in pm.parameters())), img_per_s=speed(pm, xs),
                     img_per_s_full=IPS_FULL, max_abs_diff=diff)
            e['speedup'] = e['img_per_s'] / IPS_FULL
            R['export'].append(e)
            say(f'  export {100*frac:.0f}%: {e["params"]/1e6:.2f}M params, {e["img_per_s"]:.0f} img/s vs {IPS_FULL:.0f} '
                f'(x{e["speedup"]:.2f}), max |diff| vs masked model {diff:.1e}')
            if args.save_model:
                torch.save(pm.cpu(), os.path.join(OUT, f'pruned_{int(round(100*frac))}.pt'))
            del pm
            if dev == 'cuda':
                torch.cuda.empty_cache()
    return path, curve, losses

say(f'GRACE path ({len(grid)} stages, re-calibration iters {args.recal_iters}, site_dev {args.site_dev})')
t0 = time.time(); path, curve, losses = run_path(args.recal_iters, True); R['time_grace_s'] = time.time() - t0
np.save(os.path.join(OUT, 'path_masks.npy'), np.array(path, dtype=np.int8))
R['curve'] = curve
for m in curve:
    for b in BUDGETS:
        if abs(m['target'] - b) < 1e-6:
            R['budgets'][str(b)]['GRACE'] = m
if args.ablate_no_recal and args.recal_iters:
    say('ablation: GRACE path WITHOUT re-calibration')
    _, curve_nr, _ = run_path(0, False)
    for m in curve_nr:
        for b in BUDGETS:
            if abs(m['target'] - b) < 1e-6:
                R['budgets'][str(b)]['GRACE w/o re-calibration'] = m
for dv in [float(x) for x in args.dev_sweep.split(',') if x.strip()]:
    say(f'ablation: GRACE path with site_dev {dv}')
    _, curve_d, _ = run_path(args.recal_iters, False, site_dev=dv)
    for m in curve_d:
        for b in BUDGETS:
            if abs(m['target'] - b) < 1e-6:
                R['budgets'][str(b)][f'GRACE (dev={dv:g})' if dv >= 0 else 'GRACE (unconstrained)'] = m
sp.set_stats(STATS0)

say('=== summary at equal budgets (split C)')
for b in BUDGETS:
    say(f'--- {100*b:.0f}% removed')
    for name, m in R['budgets'][str(b)].items():
        say(ROW % (name, 100 * m['removed'], m['r_agree'], m['p_agree'], m['R1'], m['knn'], m['drift']))

# ------------------------------------------------------------------ Learn-then-Test certificate + coverage
nB = len(SPL['B'])
for task in ['retrieval', 'prototype']:
    LB = np.stack([l['B'][task] for l in losses], 1)          # (nB, stages)
    LC = np.stack([l['C'][task] for l in losses], 1)
    risks = LB.mean(0).tolist()
    for a in ALPHAS:
        k = ltt_fixed_sequence(risks, nB, a, args.delta)
        entry = dict(risks_B=risks, index=k)
        if k >= 0:
            mC = curve[k]
            entry.update(removed=mC['removed'], disagreement_C=float(LC[:, k].mean()), R1_C=mC['R1'])
            say(f'LTT[{task}, alpha={a}, delta={args.delta}]: certified {100*mC["removed"]:.1f}% removed; '
                f'held-out C disagreement {entry["disagreement_C"]:.3f} (<= {a}?), R@1 {mC["R1"]:.4f}')
        else:
            say(f'LTT[{task}, alpha={a}]: no level certified')
        R['ltt'][f'{task}@{a}'] = entry
        cov = coverage_experiment(np.concatenate([LB, LC]), a, args.delta, trials=args.cov_trials)
        cov['mean_removed'] = float(np.mean([curve[k]['removed'] if k >= 0 else 0.0 for k in cov['chosen']]))
        R['coverage'][f'{task}@{a}'] = cov
        say(f'  coverage over {cov["trials"]} random re-splits of B+C: violation rate {cov["violation_rate"]:.3f} '
            f'(target <= {args.delta}), none certified {cov["none_rate"]:.2f}, mean removed {100*cov["mean_removed"]:.1f}%')

# ------------------------------------------------------------------ files
with open(os.path.join(OUT, 'curve.csv'), 'w') as f:
    f.write('method,removed,r_agree,p_agree,R1,knn,drift\n')
    rows = [('GRACE path', m) for m in curve] + [(n, m) for d in R['budgets'].values() for n, m in d.items()]
    for name, m in rows:
        f.write(f'"{name}",{m["removed"]:.4f},{m["r_agree"]:.4f},{m["p_agree"]:.4f},{m["R1"]:.4f},{m["knn"]:.4f},{m["drift"]:.4f}\n')
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(21, 4.4))
    names = [n for n in R['budgets'][str(BUDGETS[0])] if n != 'GRACE']
    for i, (key, lab) in enumerate([('r_agree', 'retrieval agreement (fixed gallery)'), ('p_agree', 'prototype agreement'),
                                    ('R1', 'R@1 (labels, report only)'), ('knn', '20-NN accuracy (labels, report only)')]):
        ax[i].plot([100 * m['removed'] for m in curve], [m[key] for m in curve], 'o-', label='GRACE (path)', lw=2.2, color='k')
        for name in names:
            pts = [(100 * R['budgets'][b][name]['removed'], R['budgets'][b][name][key]) for b in R['budgets'] if name in R['budgets'][b]]
            ax[i].plot(*zip(*pts), 's--', label=name, alpha=.8, ms=4)
        if key in ('R1', 'knn'):
            ax[i].axhline(FULL[key], color='k', ls=':', label='full model')
        ax[i].set_xlabel('% parameters removed'); ax[i].set_title(lab); ax[i].grid(alpha=.3)
    ax[0].legend(fontsize=7)
    fig.suptitle(f'{args.model} on {args.dataset}'); fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_tradeoff.png'), dpi=130)
except Exception as ex:
    say('plot failed:', ex)
R['time_total_s'] = time.time() - T0
json.dump(R, open(os.path.join(OUT, 'results.json'), 'w'), indent=1)
say(f'DONE in {R["time_total_s"]/60:.1f} min -> {OUT}')
