"""Check: physically pruned + folded model == masked model (embedding), params and CPU speed."""
import sys, time, json, numpy as np, torch
exec(open('poc_v2.py').read().split("t0 = time.time(); W_mean")[0])
from grace.export import export_pruned
from grace.units import embed
W = unit_costs2(sp, loader(A, 50), dev, k=16, fill='ridge').numpy()
xb = X[B[:256]]
torch.set_num_threads(2)
def speed(m, reps=5):
    with torch.no_grad():
        embed(m, xb); t0 = time.time()
        for _ in range(reps): embed(m, xb)
    return (time.time() - t0) / reps
sp.clear_mask(); sp.mode = 'off'
t_full = speed(model)
OUT = []
for frac in [0.3, 0.5, 0.7]:
    z, _ = solve_budget(W ** 2, P, frac * TOT)
    Em = sp.embed_all([xb], dev, z=z, fill='ridge')
    pm = export_pruned(sp, z)
    with torch.no_grad(): Ep = embed(pm, xb)
    n = sum(p.numel() for p in pm.parameters())
    r = dict(frac=frac, max_abs_diff=float((Em - Ep).abs().max()), params=n, params_full=TOT, speedup=t_full / speed(pm))
    OUT.append(r); print(r)
json.dump(OUT, open('results_poc_export.json', 'w'), indent=1)
