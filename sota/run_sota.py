"""Run a published SOTA method with ITS OWN CODE on the same model, data, calibration split and
evaluation protocol as GRACE (grace/evalkit.py), so the numbers are directly comparable.

  python sota/run_sota.py --method snapvit --repo /kaggle/working/ext/SnapViT \
      --model vit_base_patch16_dinov3.lvd1689m --dataset cub --data_root /tmp/data/cub --out_root /kaggle/working/outputs_sota

Methods (official repositories, cloned by the notebook; only their pruning code is called, no
fine-tuning, calibration = our unlabelled split A):
  snapvit  SnapViT, Simoncini et al., NeurIPS 2025  github.com/WalterSimoncini/SnapViT
           label-free: DINO-loss gradients + xNES search of block weights + SparseGPT correction
           (the 'sparse-gpt-dino' strategy of their jobs/ga/dino-sparsegpt.sh). Prunes heads + MLP neurons.
  vbp      Variance-Based Pruning, Berisha et al., ICCV 2025  github.com/boschresearch/variance-based-pruning
           MLP neurons with the lowest activation variance (global), mean folded into the bias;
           reported WITHOUT their optional distillation fine-tuning. MLP only.
  tome     Token Merging, Bolya et al., ICLR 2023  github.com/facebookresearch/ToMe
           training-free token reduction (orthogonal axis: removes no parameters). Matched on
           estimated compute (r chosen so that token-FLOPs drop by the budget). timm ViT only.

Budgets are fractions of ALL model parameters, as in GRACE. A method that cannot reach a budget
(e.g. VBP above the MLP share of the model) is recorded as infeasible.
Output: <out_root>/<dataset>/<model>/<method>/results.json (+ log.txt)
"""
import argparse, copy, json, os, sys, time, types
import numpy as np, torch, timm
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from grace.units import embed
from grace.data import load_cache, Batches
from grace.evalkit import make_splits, Reference

ap = argparse.ArgumentParser()
ap.add_argument('--method', required=True, choices=['snapvit', 'vbp', 'tome'])
ap.add_argument('--repo', required=True, help='path of the cloned official repository')
ap.add_argument('--model', required=True)
ap.add_argument('--dataset', required=True)
ap.add_argument('--data_root', required=True)
ap.add_argument('--out_root', default='outputs_sota')
ap.add_argument('--cache_dir', default='/tmp/cache')
ap.add_argument('--n_A', type=int, default=1000)
ap.add_argument('--n_G', type=int, default=1000)
ap.add_argument('--budgets', default='0.3,0.45,0.6,0.7')
ap.add_argument('--bs', type=int, default=256)
ap.add_argument('--workers', type=int, default=2)
ap.add_argument('--img_size', type=int, default=0)
ap.add_argument('--pretrained', type=int, default=1)
ap.add_argument('--max_imgs', type=int, default=0, help='debug only')
# SnapViT (defaults = their jobs/ga/dino-sparsegpt.sh, data = our split A)
ap.add_argument('--snap_bs', type=int, default=8, help='images per batch for the DINO-loss gradients (x12 crops)')
ap.add_argument('--snap_ga_evals', type=int, default=50)
ap.add_argument('--snap_ga_samples', type=int, default=1000)
ap.add_argument('--snap_pca', type=int, default=192)
ap.add_argument('--snap_head_offset', type=float, default=0.15, help='head ratio = mlp ratio - offset (as in their ratio pairs)')
args = ap.parse_args()

tag = args.model.replace('/', '_')
OUT = os.path.abspath(os.path.join(args.out_root, args.dataset, tag, args.method))   # absolute: SnapViT chdir()s
os.makedirs(OUT, exist_ok=True)
if os.path.exists(os.path.join(OUT, 'results.json')):
    print('already done:', OUT); sys.exit(0)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(0); np.random.seed(0)
BUDGETS = sorted(float(b) for b in args.budgets.split(','))
logf = open(os.path.join(OUT, 'log.txt'), 'a')
T0 = time.time()
def say(*a):
    s = f'[{time.time()-T0:6.0f}s] ' + ' '.join(str(x) for x in a)
    print(s, flush=True); logf.write(s + '\n'); logf.flush()
amp = (lambda: torch.autocast('cuda', dtype=torch.float16)) if dev == 'cuda' else (lambda: torch.autocast('cpu', enabled=False))

# ------------------------------------------------------------------ model, data, reference (shared protocol)
kw = dict(img_size=args.img_size) if args.img_size else {}
model = timm.create_model(args.model, pretrained=bool(args.pretrained), num_classes=0, **kw).to(dev).eval()
cache, cfg = load_cache(args.data_root, model, args.cache_dir, workers=args.workers, log=say)
X8, LAB = cache['x'], cache['y']
SPL = make_splits(len(LAB), args.n_A, args.n_G, args.max_imgs)
Y = {s: LAB[torch.as_tensor(i)] for s, i in SPL.items()}
n_eval_cls = len(cache['classes']) - len(cache['classes']) // 2
xl = lambda s, bs=args.bs: Batches(X8, SPL[s], bs, cfg, dev)
TOT = sum(p.numel() for p in model.parameters())
say(f'{args.method} | {args.model} on {args.dataset} | A {len(SPL["A"])} G {len(SPL["G"])} B {len(SPL["B"])} C {len(SPL["C"])} | params {TOT/1e6:.2f}M')

@torch.no_grad()
def emb_of(m, s, fn=None):
    with amp():
        return torch.cat([(fn or (lambda mm, x: embed(mm, x)))(m, x).float().cpu() for x in xl(s)])
E = {s: emb_of(model, s) for s in 'AGBC'}
REF = Reference(E, Y, n_eval_cls)
FULL = REF.full_metrics()
say(f'full model (C): R@1 {FULL["R1"]:.4f}  20-NN {FULL["knn"]:.4f}')

@torch.no_grad()
def speed(m, fn=None, reps=20):
    x = next(iter(xl('C', 128)))
    f = fn or (lambda mm, xx: embed(mm, xx))
    with amp():
        for _ in range(3): f(m, x)
        if dev == 'cuda': torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(reps): f(m, x)
        if dev == 'cuda': torch.cuda.synchronize()
    return x.shape[0] * reps / (time.time() - t0)
IPS_FULL = speed(model)
R = dict(method=args.method, model=args.model, dataset=args.dataset, total_params=TOT, full=dict(C=FULL),
         args=vars(args), budgets={}, img_per_s_full=IPS_FULL)

def record(b, pm, fn=None, extra=None):
    m, _ = REF.evaluate(lambda s: emb_of(pm, s, fn), gallery_compressed=True)
    m['removed'] = 1 - sum(p.numel() for p in pm.parameters()) / TOT
    m['img_per_s'] = speed(pm, fn); m['speedup'] = m['img_per_s'] / IPS_FULL
    m.update(extra or {})
    R['budgets'][str(b)] = m
    say(f'  budget {100*b:.0f}%: removed {100*m["removed"]:.1f}% params | r_agree {m["r_agree"]:.3f} p_agree {m["p_agree"]:.3f} '
        f'R@1 {m["R1"]:.4f} 20-NN {m["knn"]:.4f} drift {m["drift"]:.3f} | x{m["speedup"]:.2f}')

def infeasible(b, why):
    R['budgets'][str(b)] = dict(infeasible=why); say(f'  budget {100*b:.0f}%: infeasible ({why})')

# ------------------------------------------------------------------ VBP (official pruner.py)
def run_vbp():
    sys.path.insert(0, os.path.join(args.repo, 'src'))
    from pruner import score, threshold, indices, prune
    ns = types.SimpleNamespace(model='vit', device=dev, num_batches=0, percentage=None)
    loader = [(x, 0) for x in xl('A', 64)]
    variances, means = score(ns, copy.deepcopy(model), loader)
    D = model.blocks[0].mlp.fc2.out_features
    n_neur = sum(b.mlp.fc1.out_features for b in model.blocks)
    for b in BUDGETS:
        p = b * TOT / (n_neur * (2 * D + 1))          # each neuron = fc1 row + fc1 bias + fc2 column
        if p >= 0.995:
            infeasible(b, f'needs {100*p:.0f}% of all MLP neurons'); continue
        ns.percentage = p
        pm = prune(ns, copy.deepcopy(model), indices(ns, variances, threshold(ns, variances)), means).eval()
        record(b, pm, extra=dict(mlp_fraction=p))

# ------------------------------------------------------------------ ToMe (official timm patch)
def run_tome():
    from timm.models.vision_transformer import VisionTransformer
    if not isinstance(model, VisionTransformer):
        for b in BUDGETS: infeasible(b, 'ToMe patch supports timm VisionTransformer only')
        return
    sys.path.insert(0, args.repo)
    import tome
    N = model.patch_embed.num_patches + model.num_prefix_tokens
    L = len(model.blocks)
    fn = lambda mm, x: torch.nn.functional.normalize(mm(x).float(), dim=-1)    # ToMe resets its state in forward()
    for b in BUDGETS:
        r = int(round(2 * N * b / (L - 1)))          # mean tokens over layers ~= (1 - b) N
        pm = copy.deepcopy(model)
        tome.patch.timm(pm); pm.r = r
        record(b, pm, fn, extra=dict(r=r, removed_note='ToMe removes tokens, not parameters'))

# ------------------------------------------------------------------ SnapViT (official src/)
def run_snapvit():
    os.chdir(args.repo); sys.path.insert(0, args.repo)
    try:
        import open_clip  # noqa: F401  (only needed by their SigLIP factory, which we do not use)
    except ImportError:
        sys.modules['open_clip'] = types.SimpleNamespace(create_model_from_pretrained=None)
    from src.models.base_factory import ModelFactory
    from src.utils.modules import OptionalLinear
    from src.models.prunable import load_prunable_model
    from src.models.enums import PrunableModelType, SparseGPTDampingStrategy
    from src.utils.ga.fitness import build_fitness_function
    from src.utils.ga import GAOptimizerType, optimize_function_ga
    from src.utils.ga.loss import GALossType
    from src.utils.models import deepcopy_model, count_mlp_parameters, count_attn_parameters, freeze_model

    # Compatibility shim (no algorithmic change): timm >= 1.0.20 (needed for DINOv3) passes an extra
    # `is_causal` keyword to attention modules; SnapViT's modules predate it. It is always False here.
    import src.models.base_factory as _bf
    from src.utils.modules.attention import DynamicHeadsAttention
    _dha_fwd, _eva_fwd = DynamicHeadsAttention.forward, _bf.eva_forward
    def _dha_compat(self, x, attn_mask=None, **kw): return _dha_fwd(self, x, attn_mask=attn_mask)
    def _eva_compat(self, x, rope=None, attn_mask=None, **kw): return _eva_fwd(self, x, rope=rope, attn_mask=attn_mask)
    DynamicHeadsAttention.forward = _dha_compat
    _bf.eva_forward = _eva_compat

    class _Factory(ModelFactory):          # only to reuse their replace_attention()
        def build(self, **kw): pass
        def get_transform(self, **kw): pass

    student = _Factory().replace_attention(copy.deepcopy(model))
    student.head = OptionalLinear(linear=student.head)
    teacher = copy.deepcopy(student); teacher.head = torch.nn.Identity(); freeze_model(model=teacher)
    nb, nh = len(student.blocks), student.blocks[0].attn.num_heads
    freeze_model(model=student, exclusions=sum([[f'blocks.{i}.mlp.fc1', f'blocks.{i}.attn.qkv'] for i in range(nb)], []))
    prunable, dino_aug = load_prunable_model(type_=PrunableModelType.SPARSE_GPT_DINO, backbone=student, backbone_transform=None,
                                             device=torch.device(dev), estimation_epochs=1,
                                             min_hidden_dim_keep_ratio=0.05, min_head_keep_ratio=0.2)

    class _DS(torch.utils.data.Dataset):   # label-free: dummy label 0
        def __init__(self, idx, tf): self.idx, self.tf = idx, tf
        def __len__(self): return len(self.idx)
        def __getitem__(self, i): return self.tf(X8[int(self.idx[i])]), 0
    mean = torch.tensor(cfg['mean']).view(3, 1, 1); std = torch.tensor(cfg['std']).view(3, 1, 1)
    norm = lambda x: (x.float() / 255 - mean) / std
    DL = torch.utils.data.DataLoader
    prune_dl = DL(_DS(SPL['A'], dino_aug), batch_size=args.snap_bs, num_workers=args.workers)
    ga_dl = DL(_DS(SPL['A'][:args.snap_ga_samples], norm), batch_size=64, num_workers=args.workers)
    corr_dl = DL(_DS(SPL['A'], norm), batch_size=16, num_workers=args.workers)

    ga_ratios = [(0.25, 0.1), (0.45, 0.3), (0.65, 0.5)]        # their defaults
    def pruning_function(model, solution):
        out = []
        for mr, hr in ga_ratios:
            p = deepcopy_model(model)
            p.prune(data_loader=prune_dl, pruning_ratio=mr, pruning_ratio_heads=hr,
                    block_weights=torch.tensor(solution.astype(np.float32)).abs(), estimate_pruning_weights=False)
            out.append(p)
        return out
    t0 = time.time()
    fitness = build_fitness_function(model=prunable, teacher=teacher, pruning_data_loader=prune_dl, eval_data_loader=ga_dl,
                                     device=torch.device(dev), pruning_function=pruning_function,
                                     loss_types=[GALossType.COSINE_SIMILARITY],
                                     num_pca_components=min(args.snap_pca, student.embed_dim - 1))
    bw0 = torch.cat([torch.linspace(1.2, 0.8, nb), torch.linspace(1.2, 0.8, nb).unsqueeze(1).repeat(1, nh).reshape(-1)]).numpy()
    bw, fit, _ = optimize_function_ga(type_=GAOptimizerType.XNES, fitness_function=fitness, ndim_problem=nb + nh * nb,
                                      max_function_evaluations=args.snap_ga_evals, seed=42, starting_point=bw0,
                                      covariance_init=None, xnes_num_individuals=None)
    R['time_search_s'] = time.time() - t0
    say(f'SnapViT search done in {R["time_search_s"]:.0f}s (fitness {fit})')
    bw = torch.tensor(bw).abs().to(dev)
    n_mlp, n_attn = count_mlp_parameters(student), count_attn_parameters(student)
    dinov3 = 'dinov3' in args.model
    for b in BUDGETS:
        f = lambda mr: n_mlp * mr + n_attn * min(0.8, max(0.0, mr - args.snap_head_offset))
        if f(0.95) < b * TOT:
            infeasible(b, 'beyond SnapViT keep-ratio limits'); continue
        lo, hi = 0.0, 0.95
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) < b * TOT else (lo, mid)
        mr = hi; hr = min(0.8, max(0.0, mr - args.snap_head_offset))
        p = deepcopy_model(prunable)
        p.prune(data_loader=prune_dl, pruning_ratio=mr, pruning_ratio_heads=hr, block_weights=bw,
                estimate_pruning_weights=False, apply_correction=True, correction_data_loader=corr_dl,
                damping_percentage=0.1 if dinov3 else 0.01,
                damping_strategy=SparseGPTDampingStrategy.MAX if dinov3 else SparseGPTDampingStrategy.MEAN)
        pm = p.model.eval()
        for q in pm.parameters():
            q.requires_grad_(False)
        record(b, pm, extra=dict(mlp_ratio=mr, head_ratio=hr))

{'snapvit': run_snapvit, 'vbp': run_vbp, 'tome': run_tome}[args.method]()
R['time_total_s'] = time.time() - T0
json.dump(R, open(os.path.join(OUT, 'results.json'), 'w'), indent=1)
say(f'DONE in {R["time_total_s"]/60:.1f} min -> {OUT}')
