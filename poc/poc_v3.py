"""Round 3: iterative re-linearisation with small steps (fix collapse at high sparsity)."""
import sys, time, json, numpy as np, torch, torch.nn.functional as F, timm
exec(open('poc_v2.py').read().split("t0 = time.time(); W_mean")[0])      # reuse setup (loads cached encoder)
W_rdg = unit_costs2(sp, loader(A, 50), dev, k=24, fill='ridge').numpy()
def evaluate(z, fill='ridge'):
    Ec = sp.embed_all(loader(B), dev, z=z, fill=fill)
    return dict(p_agree=(dec_p(Ec) == dec_p(E_B)).float().mean().item(), r_agree=(dec_r(Ec) == dec_r(E_B)).float().mean().item(),
                r1=(yB[dec_r(Ec)] == yB).float().mean().item(), drift=(Ec - E_B).norm(dim=1).mean().item())
def iterative(budget, step, k=16, margin_w=False):
    z = np.zeros(U); done = 0.0; W_s = W_rdg; t0 = time.time()
    while done < budget - 1:
        nxt = min(budget, done + step * TOT)
        if done > 0:
            W_s = unit_costs2(sp, loader(A, 50), dev, k=k, fill='ridge', z_fixed=z).numpy()
        z, _ = solve_budget(W_s ** 2, P, nxt, fixed=z, weights=(1 / tau2) if margin_w else None)
        done = P @ z
    return z, time.time() - t0
RES = {}
print('%-6s %-28s %8s %8s %8s %7s %6s' % ('budget', 'method', 'p_agree', 'r_agree', 'R@1', 'drift', 'sec'))
for frac in [0.45, 0.6, 0.7, 0.8]:
    budget = frac * TOT; RES[frac] = {}
    z0, _ = solve_budget(W_rdg ** 2, P, budget)
    runs = {'one-shot CA-knapsack': (z0, 0)}
    for step in [0.15, 0.05]:
        runs[f'iterative step {int(step*100)}%'] = iterative(budget, step)
    runs['iterative 5% + margin-w'] = iterative(budget, 0.05, margin_w=True)
    for name, (z, sec) in runs.items():
        r = evaluate(z); r['sec'] = sec; RES[frac][name] = r
        print('%-6.2f %-28s %8.3f %8.3f %8.3f %7.3f %6.0f' % (frac, name, r['p_agree'], r['r_agree'], r['r1'], r['drift'], sec))
json.dump(RES, open('results_poc_v3.json', 'w'), indent=1)
