"""Method exploration: many candidate variants of GRACE on the same (model, dataset), same protocol and splits as
run_grace.py, so the numbers merge with the earlier GRACE / SOTA tables (scripts/summarize.py).

  python scripts/run_explore.py --model vit_base_patch16_clip_224.openai --dataset cub --data_root /tmp/data/cub \
      --out_root /kaggle/working/outputs_explore

--methods (comma-separated):
  corp, ziplm                one-shot references (CORP-like, ZipLM-like, statistics of the full model)
  grace:D[:cvarA]            GRACE path (re-linearised + re-calibrated) with trust region site_dev = D (-1 = unconstrained,
                             the original GRACE), optionally minimising CVaR_A of the per-image load instead of the mean
  ma:D                       GRACE-MA: measured-drift allocation across sites (grace/explore.py), trust region D
--post: post-processing evaluated on top of every selection at every budget (no new selection):
  ea   embedding alignment (closed-form linear map on the embedding, its D^2 params are charged)      -> name '+EA'
  rf   output re-fitting of attn.proj / mlp.fc2 to the full model's residual stream, block by block  -> name '+RF'
       (only for the methods listed in --rf_for, it costs ~2 forward passes of split A per block)
Outputs in <out_root>/<dataset>/<model>/: results.json (same format as run_grace.py), log.txt, explore_masks.npz.
"""
import argparse, json, os, sys, time
import numpy as np, torch, timm
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from grace import (UnitSpace2, unit_costs, solve_budget, decision_slack, margin_weights, corp_like, ziplm_like,
                   ziplm_orders, export_pruned, embed)
from grace.data import load_cache, Batches
from grace.evalkit import make_splits, Reference
from grace.explore import measured_step, refit_outputs, fit_alignment, apply_alignment

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--dataset', required=True)
ap.add_argument('--data_root', required=True)
ap.add_argument('--out_root', default='outputs_explore')
ap.add_argument('--cache_dir', default='/tmp/cache')
ap.add_argument('--n_A', type=int, default=1000)
ap.add_argument('--n_G', type=int, default=1000)
ap.add_argument('--gallery', default='compressed', choices=['compressed', 'full'])
ap.add_argument('--objective', default='both', choices=['both', 'proto', 'retrieval'])
ap.add_argument('--groups', type=int, default=16)
ap.add_argument('--k', type=int, default=16)
ap.add_argument('--bs', type=int, default=256)
ap.add_argument('--cost_bs', type=int, default=32)
ap.add_argument('--step', type=float, default=0.05)
ap.add_argument('--recal_iters', type=int, default=1)
ap.add_argument('--budgets', default='0.3,0.45,0.6,0.7')
ap.add_argument('--methods', default='corp,ziplm,grace:-1,grace:0,grace:0.1,grace:0.1:cvar0.1,ma:-1,ma:0.1')
ap.add_argument('--post', default='ea,rf')
ap.add_argument('--rf_for', default='corp,grace:-1,grace:0.1,ma:-1,ma:0.1')
ap.add_argument('--ma_imgs', type=int, default=128, help='images of split A used to measure the site curves (GRACE-MA)')
ap.add_argument('--rf_lam', type=float, default=1e-3)
ap.add_argument('--ea_lam', type=float, default=1e-2)
ap.add_argument('--fast_stats', type=int, default=1)
ap.add_argument('--workers', type=int, default=2)
ap.add_argument('--pretrained', type=int, default=1)
ap.add_argument('--img_size', type=int, default=0)
ap.add_argument('--max_imgs', type=int, default=0, help='debug / local pilots')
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
GAL_C = args.gallery == 'compressed'
POST = [p for p in args.post.split(',') if p]
RF_FOR = set(x for x in args.rf_for.split(',') if x)
logf = open(os.path.join(OUT, 'log.txt'), 'a')
T0 = time.time()
def say(*a):
    s = f'[{time.time()-T0:6.0f}s] ' + ' '.join(str(x) for x in a)
    print(s, flush=True); logf.write(s + '\n'); logf.flush()
amp = (lambda: torch.autocast('cuda', dtype=torch.float16)) if dev == 'cuda' else (lambda: torch.autocast('cpu', enabled=False))

kw = dict(img_size=args.img_size) if args.img_size else {}
model = timm.create_model(args.model, pretrained=bool(args.pretrained), num_classes=0, **kw).to(dev).eval()
cache, cfg = load_cache(args.data_root, model, args.cache_dir, workers=args.workers, log=say)
X8, LAB = cache['x'], cache['y']
SPL = make_splits(len(LAB), args.n_A, args.n_G, args.max_imgs)
Y = {s: LAB[torch.as_tensor(i)] for s, i in SPL.items()}
n_eval_cls = len(cache['classes']) - len(cache['classes']) // 2
say(f'{args.model} on {args.dataset}: A {len(SPL["A"])} G {len(SPL["G"])} C {len(SPL["C"])} | methods {args.methods} | post {POST} | {dev}')
xl = lambda s, bs=args.bs: Batches(X8, SPL[s], bs, cfg, dev)
xa = lambda: Batches(X8, SPL['A'], args.cost_bs, cfg, dev)

sp = UnitSpace2(model, n_mlp_groups=args.groups)
if args.fast_stats:
    sp.stat_dtype = torch.float32
GROUPS = np.array([2 * u.layer + (u.kind == 'mlp') for u in sp.units])
capf = lambda frac, sd: None if sd < 0 else min(1.0, frac + sd)
P = sp.params.numpy(); U = len(P); TOT = sp.total_params
with torch.no_grad(), amp():
    sp.record_stats(xa(), dev)
STATS0 = sp.get_stats()

def emb(s, z=None, fill='ridge'):
    with amp():
        return sp.embed_all(xl(s), dev, z=z, fill=fill).float()
@torch.no_grad()
def emb_model(m, s):
    with amp():
        return torch.cat([embed(m, x).float().cpu() for x in xl(s)])
E = {s: emb(s) for s in 'AGBC'}
REF = Reference(E, Y, n_eval_cls)
FULL = REF.full_metrics()
D = E['A'].shape[1]
say(f'units {U}, params {TOT/1e6:.2f}M | full model (C): R@1 {FULL["R1"]:.4f}  20-NN {FULL["knn"]:.4f}')
wmargin = margin_weights(decision_slack(E['A'], REF.protos, E['G'], gallery_compressed=GAL_C, objective=args.objective))
XSUB = [x for x in Batches(X8, SPL['A'][:args.ma_imgs], args.cost_bs, cfg, dev)]
E_SUB = E['A'][:args.ma_imgs].to(dev)

R = dict(args=vars(args), model=args.model, dataset=args.dataset, total_params=TOT, full=dict(C=FULL),
         splits={s: len(i) for s, i in SPL.items()}, tightness=[], budgets={str(b): {} for b in BUDGETS},
         curve=[], ltt={}, coverage={}, export=[], time_s={})
MASKS = {}
ROW = '  %-46s %7.1f%% %8.3f %8.3f %8.4f %8.4f %7.3f'
def report(b, name, m):
    R['budgets'][str(b)][name] = m
    say(ROW % (name, 100 * m['removed'], m['r_agree'], m['p_agree'], m['R1'], m['knn'], m['drift']))


def finalize(spec, name, b, z):
    """evaluate the selection z (current statistics) and every post-processing of it."""
    MASKS[f'{name}@{b}'] = z.astype(np.int8)
    removed = float(P @ z / TOT)
    fn = lambda s: emb(s, z)
    m, _ = REF.evaluate(fn, gallery_compressed=GAL_C); m['removed'] = removed; report(b, name, m)
    if 'ea' in POST:
        M = fit_alignment(emb('A', z), E['A'], args.ea_lam)
        m, _ = REF.evaluate(lambda s: apply_alignment(fn(s), M), gallery_compressed=GAL_C)
        m['removed'] = removed - D * D / TOT; report(b, name + '+EA', m)
    if 'rf' in POST and spec in RF_FOR:
        t0 = time.time()
        pm = export_pruned(sp, z); sp.clear_mask()
        refit_outputs(pm, model, xa(), amp, lam=args.rf_lam)
        m, _ = REF.evaluate(lambda s: emb_model(pm, s), gallery_compressed=GAL_C); m['removed'] = removed
        report(b, name + '+RF', m)
        if 'ea' in POST:
            M = fit_alignment(emb_model(pm, 'A'), E['A'], args.ea_lam)
            m, _ = REF.evaluate(lambda s: apply_alignment(emb_model(pm, s), M), gallery_compressed=GAL_C)
            m['removed'] = removed - D * D / TOT; report(b, name + '+RF+EA', m)
        say(f'    (+RF: {time.time()-t0:.0f}s)')
        del pm
        if dev == 'cuda':
            torch.cuda.empty_cache()


def name_of(spec):
    p = spec.split(':')
    if p[0] == 'corp': return 'CORP-like (local uniform, ridge)'
    if p[0] == 'ziplm': return 'ZipLM-like (local OBS, global, ridge)'
    d = float(p[1]); base = 'GRACE' if p[0] == 'grace' else 'GRACE-MA'
    inner = 'unconstrained' if d < 0 else f'dev={d:g}'
    if len(p) > 2 and p[2].startswith('cvar'):
        inner += f', cvar={float(p[2][4:]):g}'
    return f'{base} ({inner})'


grid = sorted(set(np.round(np.arange(args.step, max(BUDGETS) + 1e-9, args.step), 4).tolist()) | set(BUDGETS))
W0 = None
for spec in [s for s in args.methods.split(',') if s]:
    name, kind, t0 = name_of(spec), spec.split(':')[0], time.time()
    say(f'=== {name}')
    sp.set_stats(STATS0)
    if kind in ('corp', 'ziplm'):
        ZORD = ziplm_orders(sp, P) if kind == 'ziplm' else None
        for b in BUDGETS:
            z = corp_like(sp, P, b * TOT) if kind == 'corp' else ziplm_like(sp, P, b * TOT, ZORD)
            finalize(spec, name, b, z)
    else:
        p = spec.split(':'); sd = float(p[1])
        cvar = float(p[2][4:]) if len(p) > 2 and p[2].startswith('cvar') else None
        if W0 is None:
            W0 = unit_costs(sp, xa(), dev, k=args.k, amp=amp, fill='ridge').numpy()
        z, W = np.zeros(U), W0
        for i, frac in enumerate(grid):
            if i > 0:
                W = unit_costs(sp, xa(), dev, k=args.k, amp=amp, fill='ridge', z_fixed=z).numpy()
            if kind == 'grace':
                z, _ = solve_budget(W ** 2, P, frac * TOT, weights=wmargin, cvar_alpha=cvar, fixed=z, groups=GROUPS, cap=capf(frac, sd))
            else:
                z, info = measured_step(sp, z, W, P, frac * TOT, XSUB, E_SUB, wmargin[:args.ma_imgs], wmargin, amp,
                                        groups=GROUPS, cap=capf(frac, sd))
            if args.recal_iters:
                with amp():
                    sp.recalibrate(z, xa(), dev, iters=args.recal_iters)
            if any(abs(frac - b) < 1e-6 for b in BUDGETS):
                finalize(spec, name, frac, z)
            say(f'  stage {i+1}/{len(grid)} {100*float(P @ z / TOT):.1f}% removed')
    R['time_s'][name] = time.time() - t0
    say(f'  {name}: {R["time_s"][name]/60:.1f} min')
    json.dump(R, open(os.path.join(OUT, 'partial.json'), 'w'), indent=1)       # survives a time-limit kill
sp.set_stats(STATS0)

say('=== summary at equal budgets (split C)        removed  r_agree  p_agree      R@1    20-NN   drift')
for b in BUDGETS:
    say(f'--- {100*b:.0f}% removed (full R@1 {FULL["R1"]:.4f})')
    for name, m in sorted(R['budgets'][str(b)].items(), key=lambda kv: -kv[1]['R1']):
        say(ROW % (name, 100 * m['removed'], m['r_agree'], m['p_agree'], m['R1'], m['knn'], m['drift']))
np.savez_compressed(os.path.join(OUT, 'explore_masks.npz'), **MASKS)
R['time_total_s'] = time.time() - T0
json.dump(R, open(os.path.join(OUT, 'results.json'), 'w'), indent=1)
if os.path.exists(os.path.join(OUT, 'partial.json')):
    os.remove(os.path.join(OUT, 'partial.json'))
say(f'DONE in {R["time_total_s"]/60:.1f} min -> {OUT}')
