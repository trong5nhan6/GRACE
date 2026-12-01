"""Round 2 on a wider/deeper toy ViT (more redundancy, closer to foundation models).
Compares, at EQUAL removed params, selection x fill strategies. All label-free."""
import sys, time, json, numpy as np, torch, torch.nn.functional as F, timm
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
sys.path.insert(0, '..')
from grace import *
from grace.prune import UnitSpace2, unit_costs2, solve_budget, corp_like
torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(2); dev = 'cpu'
X, y = load_digits(return_X_y=True)
X = ((torch.tensor(X, dtype=torch.float32).view(-1, 1, 8, 8) / 16.0) - 0.3) / 0.35; y = torch.tensor(y)
idx = np.arange(len(y))
tr, rest = train_test_split(idx, train_size=1000, stratify=y, random_state=0)
A, B = train_test_split(rest, train_size=400, stratify=y[rest], random_state=0)
CFG = dict(img_size=8, patch_size=2, in_chans=1, num_classes=0, embed_dim=192, depth=8, num_heads=8, mlp_ratio=4.0)
model = timm.models.VisionTransformer(**CFG)
try:
    ck = torch.load('toy_encoder_v2.pt', weights_only=False); model.load_state_dict(ck['model']); proxies = ck['proxies']
    print('loaded toy_encoder_v2.pt')
except FileNotFoundError:
    proxies = torch.nn.Parameter(torch.randn(10, 192) * 0.1)
    opt = torch.optim.AdamW(list(model.parameters()) + [proxies], lr=5e-4, weight_decay=0.05)
    E_ = 100; sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, E_); t0 = time.time()
    for ep in range(E_):
        model.train(); perm = torch.tensor(tr)[torch.randperm(len(tr))]
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]; xb = torch.roll(X[b], shifts=tuple(np.random.randint(-1, 2, 2)), dims=(2, 3))
            xb = xb + 0.1 * torch.randn_like(xb)
            loss = F.cross_entropy(16 * embed(model, xb) @ F.normalize(proxies, dim=1).T, y[b], label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    proxies = proxies.detach(); print(f'trained in {time.time()-t0:.0f}s')
    torch.save(dict(model=model.state_dict(), proxies=proxies), 'toy_encoder_v2.pt')
model.eval()
protos = F.normalize(proxies, dim=1)
loader = lambda ids, bs=100: [X[ids[i:i + bs]] for i in range(0, len(ids), bs)]
sp = UnitSpace2(model, n_mlp_groups=16)
P = sp.params.numpy(); U = len(P); TOT = sp.total_params
print(f'units {U}, params {TOT/1e6:.2f}M')
sp.record_stats(loader(A), dev)
E_A = sp.embed_all(loader(A), dev); E_B = sp.embed_all(loader(B), dev)
dec_p = lambda E: (E @ protos.T).argmax(1)
def dec_r(E):
    S = E @ E.T; S.fill_diagonal_(-2); return S.argmax(1)
yB = y[B]
print(f'full: proto acc(B) {(dec_p(E_B)==yB).float().mean():.4f}  R@1(B) {(yB[dec_r(E_B)]==yB).float().mean():.4f}')
t2 = (E_A @ protos.T).topk(2, 1).values; tau = ((t2[:, 0] - t2[:, 1]) / 2).numpy()
tau2 = np.maximum(tau, np.quantile(tau, 0.1)) ** 2

t0 = time.time(); W_mean = unit_costs(sp, loader(A, 50), dev, k=24).numpy(); print(f'costs(mean fill) {time.time()-t0:.0f}s')
t0 = time.time(); W_rdg = unit_costs2(sp, loader(A, 50), dev, k=24, fill='ridge').numpy(); print(f'costs(ridge fill) {time.time()-t0:.0f}s')

# tightness of compensation-aware costs vs ridge-filled reality
rng = np.random.default_rng(0); tt = []
for size in [8, 24, 48]:
    z = np.zeros(U); z[rng.choice(U, size, replace=False)] = 1
    d = (sp.embed_all(loader(A), dev, z=z, fill='ridge') - E_A).norm(dim=1).numpy()
    p = np.sqrt((W_rdg ** 2) @ z)
    from scipy.stats import spearmanr
    tt.append((size, float(spearmanr(p, d).correlation), float(np.median(d / np.maximum(p, 1e-9)))))
    print(f'  ridge cost tightness size {size}: spearman {tt[-1][1]:.3f}, median true/pred {tt[-1][2]:.3f}')

def evaluate(z, fill):
    Ec = sp.embed_all(loader(B), dev, z=z, fill=fill)
    return dict(p_agree=(dec_p(Ec) == dec_p(E_B)).float().mean().item(), p_acc=(dec_p(Ec) == yB).float().mean().item(),
                r_agree=(dec_r(Ec) == dec_r(E_B)).float().mean().item(), r1=(yB[dec_r(Ec)] == yB).float().mean().item(),
                drift=(Ec - E_B).norm(dim=1).mean().item())

def multistage(budget, stages=3):
    z = np.zeros(U)
    for s in range(1, stages + 1):
        W_s = W_rdg if s == 1 else unit_costs2(sp, loader(A, 50), dev, k=16, fill='ridge', z_fixed=z).numpy()
        z, _ = solve_budget(W_s ** 2, P, budget * s / stages, fixed=z)
    return z

RES = dict(tightness=tt, budgets={})
for frac in [0.3, 0.45, 0.6, 0.7]:
    budget = frac * TOT
    t0 = time.time()
    cands = {
        'random + mean': (random_units(P, budget, 1), 'mean'),
        'random + ridge': (random_units(P, budget, 1), 'ridge'),
        'v1 mean-cost + mean': (solve_budget(W_mean ** 2, P, budget)[0], 'mean'),
        'v1 mean-cost + ridge': (solve_budget(W_mean ** 2, P, budget)[0], 'ridge'),
        'CORP-like (local, uniform) + ridge': (corp_like(sp, P, budget), 'ridge'),
        'CA-knapsack + ridge': (solve_budget(W_rdg ** 2, P, budget)[0], 'ridge'),
        'CA-margin-weighted + ridge': (solve_budget(W_rdg ** 2, P, budget, weights=1 / tau2)[0], 'ridge'),
        'CA-CVaR(0.2) + ridge': (solve_budget(W_rdg ** 2 / tau2[:, None], P, budget, alpha=0.2)[0], 'ridge'),
        'CA-multistage(3) + ridge': (multistage(budget), 'ridge'),
    }
    print(f'\n=== remove {frac*100:.0f}% of params  (selection {time.time()-t0:.0f}s)')
    print('%-36s %8s %8s %8s %8s %7s' % ('method', 'p_agree', 'p_acc', 'r_agree', 'R@1', 'drift'))
    RES['budgets'][frac] = {}
    for name, (z, fill) in cands.items():
        r = evaluate(z, fill); r['removed'] = float(P @ z / TOT); RES['budgets'][frac][name] = r
        print('%-36s %8.3f %8.3f %8.3f %8.3f %7.3f' % (name, r['p_agree'], r['p_acc'], r['r_agree'], r['r1'], r['drift']))
json.dump(RES, open('results_poc_v2.json', 'w'), indent=1)
