"""Method exploration: many candidate variants of GRACE on the same (model, dataset), same protocol and splits as
run_grace.py, so the numbers merge with the earlier GRACE / SOTA tables (scripts/summarize.py).

  python scripts/run_explore.py --model vit_base_patch16_clip_224.openai --dataset cub --data_root /tmp/data/cub \
      --out_root /kaggle/working/outputs_explore

--methods (comma-separated):
  corp, ziplm                one-shot references (CORP-like, ZipLM-like, statistics of the full model)
  flap                       FLAP (AAAI 2024) in its default AL-MM setting, after the official code (grace.prune.flap_almm):
                             fluctuation metric standardised per layer, global removal, bias compensation (mean fill)
  corp|ziplm|flap ':n<N>'    that method's statistics AND its re-fitting (+RF) use the first N images of splits A + B
                             (equal calibration data for every method, e.g. corp:n2500 vs tobs:u:caln2500)
  grace:D[:cvarA]            GRACE path (re-linearised + re-calibrated) with trust region site_dev = D (-1 = unconstrained,
                             the original GRACE), optionally minimising CVaR_A of the per-image load instead of the mean
  ma:D                       GRACE-MA: measured-drift allocation across sites (grace/explore.py), trust region D
  mar:D                      GRACE-MA with INTERLEAVED re-fitting: select -> RF (in place) -> re-calibrate -> select ...
                             (the next selection is measured on the re-fitted model)
  gr:D                       GRACE (first-order costs) with interleaved re-fitting
  corpi                      CORP-like with interleaved re-fitting (uniform allocation, same path; fair counterpart of mar)
  tobs:u | tobs:ma           TOBS, target-aware structured OBS (grace/explore.py): block by block, choose the units whose
                             removal the closed-form compensation recovers best (student input, teacher target); per-site
                             counts uniform (u) or from the GRACE-MA allocation (ma; run ma:-1 first)
  tobs:g | gn | gc | gho     TOBS with a global allocation (knapsack on per-site compensated error curves of the unpruned
                             model): g = weighted OBS fit (round 3), gn = no sensitivity, gc = plain fit scored by the
                             embedding sensitivity, gho = same scored on held-out images (split G)
  tobs options               ':l<lam>' ridge of that run (e.g. tobs:u:l0.01), ':self' own-output target (ZipLM/OBC-style
                             ablation, e.g. tobs:u:self), ':anc' ridge towards the PRETRAINED weights instead of zero,
                             ':swap<k>' exact swap local search after the greedy (<= k exchanges per site), ':calAB'
                             calibrate on splits A + B (diagnostic: estimation error), ':caln<N>' the first N images of A + B,
                             ':flip' add the horizontal flip of every calibration image (label-free, 2x rows);
                             tobs:inc / tobs:dec = SlimGPT-style depth profile (deeper blocks pruned more / less), same
                             total, slope 0.3 (tobs:dec0.15 = slope 0.15)
  any spec + ':w'            decision-aware least squares (token sensitivity of the embedding x image margin weights), e.g.
                             mar:-1:w, tobs:u:w
--post: post-processing evaluated on top of every selection at every budget (no new selection):
  ea   embedding alignment (closed-form linear map on the embedding, its D^2 params are charged)      -> name '+EA'
  rf   output re-fitting of attn.proj / mlp.fc2 to the full model's residual stream, block by block  -> name '+RF'
       (only for the methods listed in --rf_for, it costs ~2 forward passes of split A per block)
  rfs  ablation: re-fitting to each projection's OWN original output (layer-wise reconstruction)   -> name '+RFself'
  drf  decision-aware re-fitting (rows weighted by token sensitivity x image margin weight)       -> name '+DRF'
--split_seed: another random split A/G/B/C (repeat the study over seeds; outputs go to <model>__seed<k>)
Outputs in <out_root>/<dataset>/<model>/: results.json (same format as run_grace.py), log.txt, explore_masks.npz.
"""
import argparse, json, os, re, sys, time
import numpy as np, torch, timm
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from grace import (UnitSpace2, unit_costs, solve_budget, decision_slack, margin_weights, corp_like, uniform_counts, ziplm_like,
                   flap_almm, flap_stats,
                   ziplm_orders, export_pruned, embed)
from grace.data import load_cache, Batches
from grace.evalkit import make_splits, Reference
from grace.explore import (measured_step, fit_alignment, apply_alignment, refit_masked, Snapshot, clean_copy,
                           decision_token_weights, tobs_prune, tobs_curves)
from grace.solve import allocate_prefixes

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
ap.add_argument('--methods', default='corp,ma:-1,mar:-1,corpi,tobs:u,tobs:u:w,tobs:ma,tobs:ma:w,mar:-1:w')
ap.add_argument('--post', default='rf,rfs,drf')
ap.add_argument('--rf_for', default='corp,ma:-1')
ap.add_argument('--rfs_for', default='corp', help='methods that also get the RF-self ablation')
ap.add_argument('--ma_imgs', type=int, default=128, help='images of split A used to measure the site curves (GRACE-MA)')
ap.add_argument('--ma_stride', type=int, default=1, help='measure every k-th prefix of a site (interpolate in between)')
ap.add_argument('--split_seed', type=int, default=0)
ap.add_argument('--dw_beta', type=float, default=0.5, help='decision-aware rows: (1-beta) + beta * token sensitivity')
ap.add_argument('--dw_img', type=int, default=1, help='decision-aware rows: also weight images by their margin weight')
ap.add_argument('--dw_k', type=int, default=4, help='random projections for the token sensitivities')
ap.add_argument('--rf_lam', type=float, default=1e-3)
ap.add_argument('--ea_lam', type=float, default=1e-2)
ap.add_argument('--fast_stats', type=int, default=1)
ap.add_argument('--workers', type=int, default=2)
ap.add_argument('--pretrained', type=int, default=1)
ap.add_argument('--img_size', type=int, default=0)
ap.add_argument('--max_imgs', type=int, default=0, help='debug / local pilots')
ap.add_argument('--match', type=int, default=1, help='1: uniform methods (corp, tobs:u) remove exactly the budget, with '
                'identical per-site counts (grace.prune.uniform_counts); 0: per-site rounding of rounds 1-3')
ap.add_argument('--bench', type=int, default=0, help='1: export every distinct pruned architecture and measure its speed')
args = ap.parse_args()

tag = args.model.replace('/', '_') + (f'__seed{args.split_seed}' if args.split_seed else '')
OUT = os.path.join(args.out_root, args.dataset, tag)
os.makedirs(OUT, exist_ok=True)
def spec_n(spec):
    """':n<N>' option of corp / ziplm / flap: calibration on the first N images of splits A + B (0 = split A)."""
    p = spec.split(':')
    if p[0] not in ('corp', 'ziplm', 'flap'):
        return 0
    return next((int(x[1:]) for x in p[1:] if re.fullmatch(r'n[0-9]+', x)), 0)


def name_of(spec):
    p = spec.split(':')
    nc = spec_n(spec)
    cn = f', calib {nc}' if nc else ''
    if p[0] == 'corp': return f'CORP-like (local uniform, ridge{cn})'
    if p[0] == 'ziplm': return f'ZipLM-like (local OBS, global, ridge{cn})'
    if p[0] == 'flap': return f'FLAP (AL-MM, bias compensation{cn})'
    w = ', decision-aware' if 'w' in p[2:] else ''
    if p[0] == 'corpi': return f'CORP-like (interleaved RF{w})'
    if p[0] == 'tobs':
        lam = [x for x in p[2:] if x.startswith('l')]
        dp = re.fullmatch(r'(inc|dec)([0-9.]*)', p[1])
        if dp:
            alloc = ('depth-increasing' if dp[1] == 'inc' else 'depth-decreasing') + (f' {float(dp[2]):g}' if dp[2] else '')
        else:
            alloc = {'u': 'uniform', 'ma': 'MA allocation', 'g': 'global', 'gn': 'global, no sensitivity',
                     'gc': 'global, consistent', 'gho': 'global, held-out'}[p[1]]
        sw = [x for x in p[2:] if x.startswith('swap')]
        cn = [x for x in p[2:] if x.startswith('caln')]
        return (f'TOBS ({alloc}{w}' + (', own-output target' if 'self' in p[2:] else '')
                + (', anchored' if 'anc' in p[2:] else '') + (f', swap{sw[0][4:]}' if sw else '')
                + (', calib A+B' if 'calAB' in p[2:] else '') + (f', calib {int(cn[0][4:])}' if cn else '')
                + (', flip views' if 'flip' in p[2:] else '')
                + (f', lam={float(lam[0][1:]):g}' if lam else '') + ')')
    d = float(p[1]); base = {'grace': 'GRACE', 'ma': 'GRACE-MA', 'mar': 'GRACE-MA (interleaved RF)', 'gr': 'GRACE (interleaved RF)'}[p[0]]
    if p[0] in ('mar', 'gr'):
        return base[:-1] + ('' if d < 0 else f', dev={d:g}') + w + ')'
    inner = 'unconstrained' if d < 0 else f'dev={d:g}'
    if len(p) > 2 and p[2].startswith('cvar'):
        inner += f', cvar={float(p[2][4:]):g}'
    return f'{base} ({inner})'


SPECS = [s for s in args.methods.split(',') if s]
if any(x.startswith('tobs:ma') for x in SPECS) and 'ma:-1' not in SPECS:     # TOBS(MA allocation) needs the MA masks first
    SPECS.insert(next(i for i, x in enumerate(SPECS) if x.startswith('tobs:ma')), 'ma:-1')
if os.path.exists(os.path.join(OUT, 'results.json')):     # finished run: add the methods it does not have yet (phased runs)
    old = json.load(open(os.path.join(OUT, 'results.json')))
    have = set(old.get('time_s', {}))
    need = [sp_ for sp_ in SPECS if name_of(sp_) not in have]
    if any(sp_.startswith('tobs:ma') for sp_ in need) and 'GRACE-MA (unconstrained)' in have:
        mk = os.path.join(OUT, 'explore_masks.npz')
        if not (os.path.exists(mk) and any(k.startswith('GRACE-MA (unconstrained)@') for k in np.load(mk).files)):
            need.append('ma:-1')
    if not need and not (args.bench and not old.get('speed')):
        print('already done (all requested methods present):', OUT); sys.exit(0)
    os.replace(os.path.join(OUT, 'results.json'), os.path.join(OUT, 'partial.json'))     # -> resumed below
    if os.path.exists(os.path.join(OUT, 'explore_masks.npz')):
        os.replace(os.path.join(OUT, 'explore_masks.npz'), os.path.join(OUT, 'partial_masks.npz'))
    print('adding methods to a finished run:', need)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(0); np.random.seed(0)
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.benchmark = True
BUDGETS = sorted(float(b) for b in args.budgets.split(','))
GAL_C = args.gallery == 'compressed'
POST = [p for p in args.post.split(',') if p]
RF_FOR = set(x for x in args.rf_for.split(',') if x)
RFS_FOR = set(x for x in args.rfs_for.split(',') if x)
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
SPL = make_splits(len(LAB), args.n_A, args.n_G, args.max_imgs, seed=args.split_seed)
Y = {s: LAB[torch.as_tensor(i)] for s, i in SPL.items()}
n_eval_cls = len(cache['classes']) - len(cache['classes']) // 2
say(f'{args.model} on {args.dataset}: A {len(SPL["A"])} G {len(SPL["G"])} C {len(SPL["C"])} | methods {args.methods} | post {POST} | {dev}')
xl = lambda s, bs=args.bs: Batches(X8, SPL[s], bs, cfg, dev)
xa = XA0 = lambda: Batches(X8, SPL['A'], args.cost_bs, cfg, dev)

sp = UnitSpace2(model, n_mlp_groups=args.groups)
if args.fast_stats:
    sp.stat_dtype = torch.float32
GROUPS = np.array([2 * u.layer + (u.kind == 'mlp') for u in sp.units])
capf = lambda frac, sd: None if sd < 0 else min(1.0, frac + sd)
P = sp.params.numpy(); U = len(P); TOT = sp.total_params
with torch.no_grad(), amp():
    sp.record_stats(xa(), dev)
STATS0 = sp.get_stats()
FULLM, SNAP = clean_copy(model), Snapshot(model)       # RF targets / original projection weights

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
IMGW = None
if args.dw_img:
    IMGW = np.clip(wmargin / wmargin.mean(), 0.25, 4.0); IMGW = IMGW / IMGW.mean()
_TOKW = {}
def tokw():
    if 'w' not in _TOKW:
        t0 = time.time(); _TOKW['w'] = decision_token_weights(FULLM, xa(), amp, k=args.dw_k)
        w = _TOKW['w']; say(f'decision-aware token weights: {time.time()-t0:.0f}s | CLS weight, first/last block: '
                            f'{float(w[(0, "mlp")][0]):.2f} / {float(w[(len(model.blocks)-1, "mlp")][0]):.2f} (mean 1)')
    return _TOKW['w']
DW = lambda on: dict(tok_w=tokw(), img_w=IMGW, beta=args.dw_beta) if on else {}
XSUB = [x for x in Batches(X8, SPL['A'][:args.ma_imgs], args.cost_bs, cfg, dev)]
E_SUB = E['A'][:args.ma_imgs].to(dev)

R = dict(args=vars(args), model=args.model, seed=args.split_seed, dataset=args.dataset, total_params=TOT, full=dict(C=FULL),
         splits={s: len(i) for s, i in SPL.items()}, tightness=[], budgets={str(b): {} for b in BUDGETS},
         curve=[], ltt={}, coverage={}, export=[], time_s={}, tobs_curves={}, speed={})
MASKS = {}
PARTIAL = os.path.join(OUT, 'partial.json')
DONE = set()
if os.path.exists(PARTIAL):            # resume an interrupted / crashed run: finished methods are kept, not re-run
    old = json.load(open(PARTIAL))
    for b, d in old['budgets'].items():
        R['budgets'].setdefault(b, {}).update(d)
    R['time_s'].update(old.get('time_s', {})); DONE = set(old.get('time_s', {}))
    R['tobs_curves'].update(old.get('tobs_curves', {})); R['speed'].update(old.get('speed', {}))
    if os.path.exists(os.path.join(OUT, 'partial_masks.npz')):
        MASKS.update({k: v for k, v in np.load(os.path.join(OUT, 'partial_masks.npz')).items()})
    if any(m.startswith('tobs:ma') for m in args.methods.split(',')) and not any(k.startswith('GRACE-MA (unconstrained)@') for k in MASKS):
        DONE.discard('GRACE-MA (unconstrained)')                    # TOBS(MA allocation) needs its masks: run it again
    say(f'resuming: {len(DONE)} finished methods kept from partial.json: {sorted(DONE)}')
ROW = '  %-46s %7.1f%% %8.3f %8.3f %8.4f %8.4f %7.3f'
def report(b, name, m):
    R['budgets'][str(b)][name] = m
    say(ROW % (name, 100 * m['removed'], m['r_agree'], m['p_agree'], m['R1'], m['knn'], m['drift']))


def finalize(spec, name, b, z, fill='ridge', post_stats=None):
    """evaluate the selection z (current statistics, compensation `fill`) and every post-processing of it
    (the re-fittings always start from the ridge-compensated selection, as for every other method)."""
    MASKS[f'{name}@{b}'] = z.astype(np.int8)
    removed = float(P @ z / TOT)
    fn = lambda s: emb(s, z, fill)
    m, _ = REF.evaluate(fn, gallery_compressed=GAL_C); m['removed'] = removed; report(b, name, m)
    if 'ea' in POST:
        M = fit_alignment(emb('A', z), E['A'], args.ea_lam)
        m, _ = REF.evaluate(lambda s: apply_alignment(fn(s), M), gallery_compressed=GAL_C)
        m['removed'] = removed - D * D / TOT; report(b, name + '+EA', m)
    if post_stats is not None:
        sp.set_stats(post_stats)
    for post, tgt, lab, allowed, wt in (('rf', 'full', '+RF', RF_FOR, False), ('rfs', 'self', '+RFself', RFS_FOR, False),
                                        ('drf', 'full', '+DRF', RF_FOR, True)):
        if post not in POST or spec not in allowed or spec.split(':')[0] in INTERLEAVED:
            continue
        t0 = time.time()
        sp.set_mask(z, 'ridge'); refit_masked(sp, FULLM, xa(), amp, lam=args.rf_lam, target=tgt, **DW(wt)); sp.clear_mask()
        fn = lambda s: emb(s, z)
        m, _ = REF.evaluate(fn, gallery_compressed=GAL_C); m['removed'] = removed
        report(b, name + lab, m)
        if 'ea' in POST:
            M = fit_alignment(emb('A', z), E['A'], args.ea_lam)
            m, _ = REF.evaluate(lambda s: apply_alignment(fn(s), M), gallery_compressed=GAL_C)
            m['removed'] = removed - D * D / TOT; report(b, name + lab + '+EA', m)
        SNAP.restore()                                    # back to the selection's own weights (not interleaved)
        say(f'    ({lab}: {time.time()-t0:.0f}s)')


INTERLEAVED = ('mar', 'gr', 'corpi', 'tobs')


_CURVES = {}
def tobs_global_counts(src, b, lam):
    """TOBS-global: per-site compensated error curves (pass 1, unpruned model), allocation by a multiple-choice
    knapsack:  min sum_s E_s(n_s)  s.t.  removed params >= b * total.  'g': curves in embedding units (token
    sensitivity weighted rows x block sensitivity), 'gn': raw residual-stream error (ablation)."""
    ck = (src, lam)
    if ck not in _CURVES:
        t0 = time.time()
        if src == 'gn':
            _CURVES[ck] = tobs_curves(FULLM, sp.site_units, sp.units, xa(), amp, lam=lam)
        else:
            if 'raw' not in _TOKW:
                _TOKW['raw'] = decision_token_weights(FULLM, xa(), amp, k=args.dw_k, raw=True)
            raw = _TOKW['raw']
            tw = {q: a / a.mean() for q, a in raw.items()}
            sc = {q: float(a.mean()) for q, a in raw.items()}
            ho = Batches(X8, SPL['G'], args.cost_bs, cfg, dev) if src == 'gho' else None
            _CURVES[ck] = tobs_curves(FULLM, sp.site_units, sp.units, xa(), amp, lam=lam, tok_w=tw, scale=sc,
                                       fit='weighted' if src == 'g' else 'plain', score_batches=ho)
            say('  block sensitivities (mlp, relative to block 0): ' + ' '.join(f'{sc[(l, "mlp")] / sc[(0, "mlp")]:.2g}' for l in range(len(model.blocks))))
        R['tobs_curves'][f'{src}_l{lam:g}'] = {f'{k[0]}_{k[1]}': [float(v) for v in c] for k, (_, c) in _CURVES[ck].items()}
        say(f'  TOBS-global pass 1 ({src}): {time.time()-t0:.0f}s | error of removing a whole sublayer, last 4 blocks: '
            + ' '.join(f'{k[0]}{k[1][0]}:{c[-1]:.3g}' for k, (_, c) in _CURVES[ck].items() if k[0] >= len(model.blocks) - 4))
    cur = _CURVES[ck]
    keys = list(cur)
    errs = [cur[k][1] for k in keys]
    pars = [np.concatenate([[0.0], np.cumsum(P[cur[k][0]])]) for k in keys]
    n = allocate_prefixes(errs, pars, b * TOT)
    counts = dict(zip(keys, n))
    say(f'  allocation at {b}: ' + ' '.join(f'{k[0]}{k[1][0]}:{c}' for k, c in counts.items()))
    return counts


def depth_counts(b, slope):
    """SlimGPT-style depth profile: site fraction proportional to 1 + slope * (2 l / (L-1) - 1) (slope > 0: prune deeper
    blocks more), scaled so the removed parameters match b * TOT (bisection on the scale)."""
    L = len(model.blocks); keys = list(sp.site_units)
    def cnt(m):
        return {k: int(round(np.clip(m * (1 + slope * (2 * k[0] / (L - 1) - 1)), 0, 1) * len(sp.site_units[k]))) for k in keys}
    rem = lambda c: sum(c[k] * P[sp.site_units[k]].mean() for k in keys)
    lo, hi = 0.0, 2.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if rem(cnt(mid)) < b * TOT else (lo, mid)
    return cnt(hi)


class FlipBatches:
    """calibration batches, optionally followed by their horizontal flips (label-free augmentation: twice the rows for
    the closed-form compensation; the flipped view of an image is a plausible input of the same distribution)."""
    def __init__(self, base, flip):
        self.base, self.flip = base, flip
    def __len__(self):
        return len(self.base) * (2 if self.flip else 1)
    def __iter__(self):
        for x in self.base:
            yield x
            if self.flip:
                yield torch.flip(x, dims=[3])


@torch.no_grad()
def run_tobs(spec, name, weighted):
    p = spec.split(':'); src = p[1]
    lam = next((float(x[1:]) for x in p[2:] if x.startswith('l')), args.rf_lam)
    target = 'self' if 'self' in p[2:] else 'full'
    anchor = 'anc' in p[2:]
    swap = next((int(x[4:]) for x in p[2:] if x.startswith('swap')), 0)
    cidx = SPL['A']
    if 'calAB' in p[2:] or any(x.startswith('caln') for x in p[2:]):
        cidx = np.concatenate([SPL['A'], SPL['B']])
        ncal = next((int(x[4:]) for x in p[2:] if x.startswith('caln')), len(cidx))
        if ncal > len(cidx):
            say(f'  {name}: only {len(cidx)} calibration images in A+B (asked {ncal})')
        cidx = cidx[:ncal]
    flip = 'flip' in p[2:]
    cal = lambda: FlipBatches(Batches(X8, cidx, args.cost_bs, cfg, dev), flip)
    say(f'  calibration: {len(cidx)} images' + (' x 2 (horizontal flips)' if flip else ''))
    dp = re.fullmatch(r'(inc|dec)([0-9.]*)', src)
    for b in BUDGETS:
        if dp:
            sl = float(dp[2]) if dp[2] else 0.3
            counts = depth_counts(b, sl if dp[1] == 'inc' else -sl)
        elif src in ('g', 'gn', 'gc', 'gho'):
            counts = tobs_global_counts(src, b, lam)
        elif src == 'u':
            counts = (uniform_counts(sp, P, b * TOT) if args.match else
                      {key: int(round(b * len(uis))) for key, uis in sp.site_units.items()})
        else:
            zz = MASKS.get(f'GRACE-MA (unconstrained)@{b}')
            if zz is None:
                say(f'  {name}: no GRACE-MA mask at {b} (run ma:-1 before it) -> skipped'); continue
            counts = {key: int(zz[uis].sum()) for key, uis in sp.site_units.items()}
        SNAP.restore(); work = clean_copy(model)
        z = tobs_prune(work, FULLM, sp.site_units, sp.units, counts, cal(), amp, lam=lam, target=target, swap=swap,
                       anchor=anchor, **DW(weighted))
        MASKS[f'{name}@{b}'] = z.astype(np.int8)
        m, _ = REF.evaluate(lambda s: emb_model(work, s), gallery_compressed=GAL_C); m['removed'] = float(P @ z / TOT)
        report(b, name, m)
        del work
        if dev == 'cuda':
            torch.cuda.empty_cache()


grid = sorted(set(np.round(np.arange(args.step, max(BUDGETS) + 1e-9, args.step), 4).tolist()) | set(BUDGETS))
W0 = None
for spec in SPECS:
    name, kind, t0 = name_of(spec), spec.split(':')[0], time.time()
    if name in DONE:
        say(f'=== {name}: done in an earlier run, skipped'); continue
    say(f'=== {name}')
    sp.set_stats(STATS0); SNAP.restore()
    ncal = spec_n(spec)
    if ncal:                                       # this method's statistics and re-fitting on N images of A + B
        CAL_IDX = np.concatenate([SPL['A'], SPL['B']])[:ncal]
        xa = lambda: Batches(X8, CAL_IDX, args.cost_bs, cfg, dev)
        with torch.no_grad(), amp():
            sp.record_stats(xa(), dev)
        say(f'  calibration: {len(CAL_IDX)} images (statistics and re-fitting)')
    weighted = 'w' in spec.split(':')[2:]
    if kind == 'flap':
        stats = sp.get_stats()
        for b in BUDGETS:
            sp.set_stats(stats); z = flap_almm(sp, P, b * TOT)
            sp.set_stats(flap_stats(stats)); finalize(spec, name, b, z, fill='mean', post_stats=stats)
        sp.set_stats(stats)
    elif kind == 'tobs':
        run_tobs(spec, name, weighted)
    elif kind in ('corp', 'ziplm'):
        ZORD = ziplm_orders(sp, P) if kind == 'ziplm' else None
        for b in BUDGETS:
            z = (corp_like(sp, P, b * TOT, counts=uniform_counts(sp, P, b * TOT) if args.match else None) if kind == 'corp'
                 else ziplm_like(sp, P, b * TOT, ZORD))
            finalize(spec, name, b, z)
    else:
        p = spec.split(':'); sd = float(p[1]) if len(p) > 1 and p[1] != 'w' else -1.0
        cvar = next((float(q[4:]) for q in p[2:] if q.startswith('cvar')), None)
        if W0 is None and kind != 'corpi':
            W0 = unit_costs(sp, xa(), dev, k=args.k, amp=amp, fill='ridge').numpy()
        z, W = np.zeros(U), W0
        for i, frac in enumerate(grid):
            if i > 0 and kind != 'corpi':
                W = unit_costs(sp, xa(), dev, k=args.k, amp=amp, fill='ridge', z_fixed=z).numpy()
            if kind in ('grace', 'gr'):
                z, _ = solve_budget(W ** 2, P, frac * TOT, weights=wmargin, cvar_alpha=cvar, fixed=z, groups=GROUPS, cap=capf(frac, sd))
            elif kind in ('ma', 'mar'):
                z, info = measured_step(sp, z, W, P, frac * TOT, XSUB, E_SUB, wmargin[:args.ma_imgs], wmargin, amp,
                                        groups=GROUPS, cap=capf(frac, sd), stride=args.ma_stride)
            else:                                          # corpi: uniform allocation at the re-fitted model, nested
                z = np.maximum(z, corp_like(sp, P, frac * TOT))
            if kind in INTERLEAVED:                        # re-fit at this stage, the next selection sees it
                sp.set_mask(z, 'ridge'); refit_masked(sp, FULLM, xa(), amp, lam=args.rf_lam, target='full', **DW(weighted))
                sp.clear_mask()
            if args.recal_iters:
                with amp():
                    sp.recalibrate(z, xa(), dev, iters=args.recal_iters)
            if any(abs(frac - b) < 1e-6 for b in BUDGETS):
                finalize(spec, name, frac, z)
            say(f'  stage {i+1}/{len(grid)} {100*float(P @ z / TOT):.1f}% removed')
    SNAP.restore(); xa = XA0
    R['time_s'][name] = time.time() - t0
    say(f'  {name}: {R["time_s"][name]/60:.1f} min')
    json.dump(R, open(PARTIAL, 'w'), indent=1)                                  # survives a time-limit kill / crash
    np.savez_compressed(os.path.join(OUT, 'partial_masks.npz'), **MASKS)
sp.set_stats(STATS0)


@torch.no_grad()
def bench():
    """physically pruned models (grace/export.py): every distinct architecture among the masks (methods with the same
    per-site counts share one), images/s at batch 64 and latency at batch 1, fp16 on the GPU. Weight VALUES do not
    change the speed, so the exported masked model stands for every method with that architecture."""
    from grace import export_pruned
    xs = next(iter(xl('C', 64)))
    def run(m, x, reps):
        with amp():
            for _ in range(5): embed(m, x)
            if dev == 'cuda': torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(reps): embed(m, x)
            if dev == 'cuda': torch.cuda.synchronize()
        return (time.time() - t0) / reps
    def measure(m):
        t64 = min(run(m, xs, 10) for _ in range(3)); t1 = min(run(m, xs[:1], 30) for _ in range(3))
        return dict(img_per_s=64 / t64, latency_ms=1000 * t1, params=int(sum(q.numel() for q in m.parameters())))
    sp.clear_mask()
    if 'full' not in R['speed']:
        R['speed']['full'] = measure(FULLM); say(f'  speed, full model: {R["speed"]["full"]}')
    full = R['speed']['full']
    for key, zz in sorted(MASKS.items()):
        name, b = key.rsplit('@', 1)
        sig = tuple(int(zz[uis].sum()) for uis in sp.site_units.values())
        arch = 'b' + b + '_' + str(abs(hash(sig)) % 10 ** 8)
        if arch not in R['speed']:
            sp.set_stats(STATS0); pm = export_pruned(sp, zz.astype(np.float64))
            e = measure(pm); e.update(budget=float(b), removed=float(P @ zz / TOT), methods=[])
            e['speedup'] = e['img_per_s'] / full['img_per_s']; e['latency_speedup'] = full['latency_ms'] / e['latency_ms']
            R['speed'][arch] = e; del pm
            say(f'  speed {name} @ {b}: {e["img_per_s"]:.0f} img/s (x{e["speedup"]:.2f}), batch-1 latency '
                f'{e["latency_ms"]:.2f} ms (x{e["latency_speedup"]:.2f}), {e["params"]/1e6:.1f}M params')
        if name not in R['speed'][arch]['methods']:
            R['speed'][arch]['methods'].append(name)
    if dev == 'cuda':
        torch.cuda.empty_cache()


if args.bench:
    say('=== speed of the pruned architectures'); t0 = time.time(); bench(); say(f'  speed: {time.time()-t0:.0f}s')

say('=== summary at equal budgets (split C)        removed  r_agree  p_agree      R@1    20-NN   drift')
for b in BUDGETS:
    say(f'--- {100*b:.0f}% removed (full R@1 {FULL["R1"]:.4f})')
    for name, m in sorted(R['budgets'][str(b)].items(), key=lambda kv: -kv[1]['R1']):
        say(ROW % (name, 100 * m['removed'], m['r_agree'], m['p_agree'], m['R1'], m['knn'], m['drift']))
np.savez_compressed(os.path.join(OUT, 'explore_masks.npz'), **MASKS)
R['time_total_s'] = time.time() - T0
json.dump(R, open(os.path.join(OUT, 'results.json'), 'w'), indent=1)
for f in ('partial.json', 'partial_masks.npz'):
    if os.path.exists(os.path.join(OUT, f)):
        os.remove(os.path.join(OUT, f))
say(f'DONE in {R["time_total_s"]/60:.1f} min -> {OUT}')
