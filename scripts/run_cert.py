"""Certificate study: how much can be removed WITH a statistical guarantee, under decisions that matter in practice.
One run = one (model, dataset). Label-free, training-free (labels of C only for the reported R@1 / k-NN accuracy).

  python scripts/run_cert.py --model vit_base_patch16_clip_224.openai --dataset cub \
      --data_root /tmp/data/cub --out_root /kaggle/working/outputs_cert

Why: with the strict decision "nearest gallery item unchanged" nothing is certifiable (5% of the parameters already
changes >10% of the top-1 items, although R@1 barely moves). Here every method's compression ladder is evaluated on a
FINE grid (1% steps by default up to 20%, then 2.5%) under six decisions (grace/evalkit.py CERT_TASKS):
  retrieval    nearest gallery item identical                (strict, the earlier certificate)
  retrieval_topk  returned item is among the full model's top-k (the answer is still a good answer)
  recall_topk     full model's answer still in the first k results
  prototype    nearest k-means prototype identical
  prototype_top2  nearest prototype among the full model's 2 nearest
  knn          k-NN class prediction unchanged (gallery labels = the deployed classifier's labels; no labels of B)
and certified with Learn-then-Test (fixed-sequence, Hoeffding-Bentkus) on split B, checked on held-out C, plus the
empirical coverage over random re-splits of B+C.

Ladders (each fixed before B is seen, so LTT is valid for every one of them):
  GRACE (dev=x)           re-linearised + re-calibrated path, trust region site_dev = x (--devs; -1 = unconstrained)
  CORP-like, ZipLM-like   one-shot baselines at every grid level (statistics of the full model)
Costs are re-linearised every --relin of removed parameters; statistics are re-calibrated at every grid level.

Outputs in <out_root>/<dataset>/<model>/ :
  cert.json         per ladder: per-stage metrics on C and risks on B/C; certificates; coverage; measured speed-up
  cert_losses.npz   per ladder and task the 0/1 loss matrices (images x stages) of B and C
                    -> any other alpha / delta can be certified offline (scripts/summarize_cert.py --alphas ...)
  log_cert.txt, fig_cert.png
"""
import argparse, json, os, sys, time
import numpy as np, torch, timm
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from grace import (UnitSpace2, unit_costs, solve_budget, decision_slack, margin_weights, corp_like, ziplm_like,
                   ziplm_orders, ltt_fixed_sequence, coverage_experiment, export_pruned, embed, recall_at_1)
from grace.data import load_cache, Batches
from grace.evalkit import make_splits, Reference, knn_accuracy, CERT_TASKS

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--dataset', required=True)
ap.add_argument('--data_root', required=True)
ap.add_argument('--out_root', default='outputs_cert')
ap.add_argument('--cache_dir', default='/tmp/cache')
ap.add_argument('--n_A', type=int, default=1000)
ap.add_argument('--n_G', type=int, default=1000)
ap.add_argument('--gallery', default='compressed', choices=['compressed', 'full'])
ap.add_argument('--objective', default='both', choices=['both', 'proto', 'retrieval'])
ap.add_argument('--groups', type=int, default=16)
ap.add_argument('--k', type=int, default=16, help='random Jacobian projections')
ap.add_argument('--bs', type=int, default=256)
ap.add_argument('--cost_bs', type=int, default=32)
ap.add_argument('--grid', default='0.01:0.20:0.01,0.20:0.40:0.025', help='start:stop:step,... (fractions of all params)')
ap.add_argument('--relin', type=float, default=0.05, help='re-linearise the costs every this fraction of removed params')
ap.add_argument('--recal_iters', type=int, default=1)
ap.add_argument('--devs', default='0.1,-1', help="GRACE ladders: trust-region site_dev values (-1 = unconstrained)")
ap.add_argument('--baselines', default='corp,ziplm', help="one-shot ladders: corp,ziplm ('' = none)")
ap.add_argument('--topk', type=int, default=5, help='k of retrieval_topk / recall_topk')
ap.add_argument('--knn_k', type=int, default=20)
ap.add_argument('--alphas', default='0.05,0.1,0.2')
ap.add_argument('--delta', type=float, default=0.1)
ap.add_argument('--cov_trials', type=int, default=200)
ap.add_argument('--fast_stats', type=int, default=1, help='1: calibration statistics in fp32 per batch (accumulated in fp64)')
ap.add_argument('--workers', type=int, default=2)
ap.add_argument('--pretrained', type=int, default=1)
ap.add_argument('--img_size', type=int, default=0)
ap.add_argument('--max_imgs', type=int, default=0, help='debug only')
args = ap.parse_args()

tag = args.model.replace('/', '_')
OUT = os.path.join(args.out_root, args.dataset, tag)
os.makedirs(OUT, exist_ok=True)
if os.path.exists(os.path.join(OUT, 'cert.json')):
    print('already done:', OUT); sys.exit(0)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(0); np.random.seed(0)
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.benchmark = True
ALPHAS = [float(a) for a in args.alphas.split(',')]
GAL_C = args.gallery == 'compressed'
GRID = sorted({round(float(x), 4) for part in args.grid.split(',') if part.strip()
               for a0, a1, st in [map(float, part.split(':'))] for x in np.arange(a0, a1 + 1e-9, st) if x > 0})
TASKS = list(CERT_TASKS)
logf = open(os.path.join(OUT, 'log_cert.txt'), 'a')
T0 = time.time()
def say(*a):
    s = f'[{time.time()-T0:6.0f}s] ' + ' '.join(str(x) for x in a)
    print(s, flush=True); logf.write(s + '\n'); logf.flush()
amp = (lambda: torch.autocast('cuda', dtype=torch.float16)) if dev == 'cuda' else (lambda: torch.autocast('cpu', enabled=False))

# ------------------------------------------------------------------ model, data, splits (same protocol as run_grace.py)
kw = dict(img_size=args.img_size) if args.img_size else {}
model = timm.create_model(args.model, pretrained=bool(args.pretrained), num_classes=0, **kw).to(dev).eval()
cache, cfg = load_cache(args.data_root, model, args.cache_dir, workers=args.workers, log=say)
X8, LAB = cache['x'], cache['y']
SPL = make_splits(len(LAB), args.n_A, args.n_G, args.max_imgs)
nB = len(SPL['B'])
Y = {s: LAB[torch.as_tensor(i)] for s, i in SPL.items()}
n_eval_cls = len(cache['classes']) - len(cache['classes']) // 2
say(f'{args.model} on {args.dataset}: A {len(SPL["A"])} G {len(SPL["G"])} B {nB} C {len(SPL["C"])} | grid {len(GRID)} levels '
    f'{GRID[0]:.2f}..{GRID[-1]:.2f} | tasks {TASKS} | gpu {dev}')
xl = lambda s, bs=args.bs: Batches(X8, SPL[s], bs, cfg, dev)
xa = lambda: Batches(X8, SPL['A'], args.cost_bs, cfg, dev)

sp = UnitSpace2(model, n_mlp_groups=args.groups)
if args.fast_stats:
    sp.stat_dtype = torch.float32
GROUPS = np.array([2 * u.layer + (u.kind == 'mlp') for u in sp.units])
capf = lambda frac, sd: None if sd < 0 else min(1.0, frac + sd)
P = sp.params.numpy(); U = len(P); TOT = sp.total_params
t0 = time.time()
with torch.no_grad(), amp():
    sp.record_stats(xa(), dev)
STATS0 = sp.get_stats()
say(f'units {U}, params {TOT/1e6:.2f}M | calibration statistics {time.time()-t0:.0f}s')

def emb(s, z=None, fill='ridge'):
    with amp():
        return sp.embed_all(xl(s), dev, z=z, fill=fill).float()
E = {s: emb(s) for s in 'AGBC'}
REF = Reference(E, Y, n_eval_cls)
FULL = REF.full_metrics()
say(f'full model (C): R@1 {FULL["R1"]:.4f}  20-NN acc {FULL["knn"]:.4f}')
wmargin = margin_weights(decision_slack(E['A'], REF.protos, E['G'], gallery_compressed=GAL_C, objective=args.objective))


def stage_eval(z):
    """metrics on C + 0/1 losses of every task on B and C for the masked model z (current statistics)."""
    EG = emb('G', z) if GAL_C else E['G']
    out, L = dict(removed=float(P @ z / TOT)), {}
    for s in 'BC':
        Ec = emb(s, z)
        L[s] = REF.cert_losses(Ec, EG, s, k=args.topk, knn_k=args.knn_k)
        if s == 'C':
            out.update(R1=recall_at_1(Ec, Y['C']), knn=knn_accuracy(Ec, EG, Y['C'], Y['G'], args.knn_k),
                       drift=(Ec - E['C']).norm(dim=1).mean().item())
    out['risk_C'] = {t: float(L['C'][t].mean()) for t in TASKS}
    return out, L


def log_stage(name, i, m):
    say(f'  {name:18s} {i+1:2d}/{len(GRID)} removed {100*m["removed"]:5.1f}% R@1 {m["R1"]:.4f} kNN {m["knn"]:.4f} | risk C: '
        + ' '.join(f'{t} {m["risk_C"][t]:.3f}' for t in TASKS))


LADDERS = {}          # name -> dict(z=[...], m=[...], L={'B': {task: (n, S)}, 'C': ...})
def add(name, zs, ms, Ls):
    LADDERS[name] = dict(z=zs, m=ms, L={s: {t: np.stack([l[s][t] for l in Ls], 1) for t in TASKS} for s in 'BC'})

# ------------------------------------------------------------------ one-shot baselines (statistics of the full model)
base = [b for b in args.baselines.split(',') if b]
if 'ziplm' in base:
    t0 = time.time(); ZORD = ziplm_orders(sp, P); say(f'ZipLM-like OBS orders: {time.time()-t0:.0f}s')
for b in base:
    name = {'corp': 'CORP-like', 'ziplm': 'ZipLM-like'}[b]
    sp.set_stats(STATS0); zs, ms, Ls = [], [], []
    for i, frac in enumerate(GRID):
        z = corp_like(sp, P, frac * TOT) if b == 'corp' else ziplm_like(sp, P, frac * TOT, ZORD)
        m, L = stage_eval(z); zs.append(z); ms.append(m); Ls.append(L); log_stage(name, i, m)
    add(name, zs, ms, Ls)

# ------------------------------------------------------------------ GRACE ladders
sp.set_stats(STATS0)
t0 = time.time(); W0 = unit_costs(sp, xa(), dev, k=args.k, amp=amp, fill='ridge').numpy(); say(f'costs (full model): {time.time()-t0:.0f}s')
for sd in [float(x) for x in args.devs.split(',') if x.strip()]:
    name = f'GRACE (dev={sd:g})' if sd >= 0 else 'GRACE (unconstrained)'
    sp.set_stats(STATS0)
    z, W, lin_at, zs, ms, Ls, t0 = np.zeros(U), W0, 0.0, [], [], [], time.time()
    for i, frac in enumerate(GRID):
        if i > 0 and GRID[i - 1] - lin_at >= args.relin - 1e-9:          # re-linearise at the current pruned model
            W, lin_at = unit_costs(sp, xa(), dev, k=args.k, amp=amp, fill='ridge', z_fixed=z).numpy(), GRID[i - 1]
        z, info = solve_budget(W ** 2, P, frac * TOT, weights=wmargin, fixed=z, groups=GROUPS, cap=capf(frac, sd))
        if args.recal_iters:
            with amp():
                sp.recalibrate(z, xa(), dev, iters=args.recal_iters)
        m, L = stage_eval(z); zs.append(z.copy()); ms.append(m); Ls.append(L); log_stage(name, i, m)
    add(name, zs, ms, Ls)
    say(f'{name}: {time.time()-t0:.0f}s')
sp.set_stats(STATS0); sp.clear_mask()

# ------------------------------------------------------------------ certificates + coverage + measured speed-up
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
IPS_FULL = speed(model, xs)
SPEED = {}
def speedup(name, k):
    """measured speed-up of the exported (physically smaller) model of stage k; depends only on the architecture."""
    if (name, k) not in SPEED:
        pm = export_pruned(sp, LADDERS[name]['z'][k]); sp.clear_mask()
        SPEED[(name, k)] = speed(pm, xs) / IPS_FULL
        del pm
        if dev == 'cuda': torch.cuda.empty_cache()
    return SPEED[(name, k)]

R = dict(args=vars(args), model=args.model, dataset=args.dataset, total_params=TOT, full=dict(C=FULL), grid=GRID,
         tasks=CERT_TASKS, splits={s: len(i) for s, i in SPL.items()}, img_per_s_full=IPS_FULL, ladders={}, cert={})
say(f'=== certificates (delta {args.delta}): certified removal on B -> held-out risk on C, R@1, speed-up | coverage')
for name, lad in LADDERS.items():
    R['ladders'][name] = dict(stages=lad['m'], risk_B={t: lad['L']['B'][t].mean(0).tolist() for t in TASKS})
    for t in TASKS:
        LB, LC = lad['L']['B'][t], lad['L']['C'][t]
        for a in ALPHAS:
            k = ltt_fixed_sequence(LB.mean(0).tolist(), nB, a, args.delta)
            cov = coverage_experiment(np.concatenate([LB, LC]), a, args.delta, trials=args.cov_trials)
            e = dict(index=k, removed=0.0, risk_C=None, R1=FULL['R1'], knn=FULL['knn'], speedup=1.0,
                     violation_rate=cov['violation_rate'], none_rate=cov['none_rate'],
                     mean_removed=float(np.mean([lad['m'][j]['removed'] if j >= 0 else 0.0 for j in cov['chosen']])))
            if k >= 0:
                m = lad['m'][k]
                e.update(removed=m['removed'], risk_C=float(LC[:, k].mean()), R1=m['R1'], knn=m['knn'], speedup=speedup(name, k))
            R['cert'][f'{name}|{t}@{a}'] = e
            say(f'  {name:22s} {t:12s} a={a:<5} certified {100*e["removed"]:5.1f}% '
                + (f'risk C {e["risk_C"]:.3f} R@1 {e["R1"]:.4f} kNN {e["knn"]:.4f} x{e["speedup"]:.2f}' if k >= 0 else 'none'.ljust(44))
                + f' | viol {e["violation_rate"]:.3f} none {e["none_rate"]:.2f} mean {100*e["mean_removed"]:.1f}%')

np.savez_compressed(os.path.join(OUT, 'cert_losses.npz'),
                    **{f'{name}|{s}|{t}': lad['L'][s][t] for name, lad in LADDERS.items() for s in 'BC' for t in TASKS})
np.save(os.path.join(OUT, 'cert_masks.npy'), {n: np.array(l['z'], dtype=np.int8) for n, l in LADDERS.items()}, allow_pickle=True)
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(TASKS) + 1, figsize=(4 * (len(TASKS) + 1), 3.6))
    for name, lad in LADDERS.items():
        x = [100 * m['removed'] for m in lad['m']]
        for i, t in enumerate(TASKS):
            ax[i].plot(x, lad['L']['B'][t].mean(0), '.-', label=name)
        ax[-1].plot(x, [m['R1'] for m in lad['m']], '.-', label=name)
    for i, t in enumerate(TASKS):
        for a in ALPHAS:
            ax[i].axhline(a, color='gray', ls=':', lw=.8)
        ax[i].set_title(f'risk on B: {t}', fontsize=9); ax[i].set_ylim(0, .5)
    ax[-1].axhline(FULL['R1'], color='k', ls=':'); ax[-1].set_title('R@1 on C', fontsize=9)
    for a_ in ax:
        a_.set_xlabel('% params removed', fontsize=8); a_.grid(alpha=.3)
    ax[0].legend(fontsize=6); fig.suptitle(f'{args.model} on {args.dataset}', fontsize=9); fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_cert.png'), dpi=120)
except Exception as ex:
    say('plot failed:', ex)
R['time_total_s'] = time.time() - T0
json.dump(R, open(os.path.join(OUT, 'cert.json'), 'w'), indent=1)
say(f'DONE in {R["time_total_s"]/60:.1f} min -> {OUT}')
