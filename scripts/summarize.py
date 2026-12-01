"""Collect all runs into summary tables + figure.
  python scripts/summarize.py --out_root /kaggle/working/outputs
writes <out_root>/summary.csv, summary.md, summary_tradeoff.png"""
import argparse, glob, json, os

ap = argparse.ArgumentParser()
ap.add_argument('--out_root', default='/kaggle/working/outputs')
a = ap.parse_args()
runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.out_root, '*', '*', 'results.json')))]
print(f'{len(runs)} finished runs')
METHODS = ['random (mean fill)', 'global first-order (mean fill)', 'CORP-like (local, uniform, ridge)', 'GRACE one-shot', 'GRACE']
SHORT = {'random (mean fill)': 'Random', 'global first-order (mean fill)': 'Global-1st', 'CORP-like (local, uniform, ridge)': 'CORP-like',
         'GRACE one-shot': 'GRACE-1shot', 'GRACE': 'GRACE'}

rows = []
for r in runs:
    for b, d in r['budgets'].items():
        for meth, m in d.items():
            rows.append(dict(dataset=r['dataset'], model=r['model'], budget=float(b), method=meth, **m, full_R1=r['full']['C']['R1']))
with open(os.path.join(a.out_root, 'summary.csv'), 'w') as f:
    keys = ['dataset', 'model', 'budget', 'method', 'removed', 'r_agree', 'p_agree', 'R1', 'full_R1', 'drift']
    f.write(','.join(keys) + '\n')
    for x in rows:
        f.write(','.join(str(round(x[k], 5)) if isinstance(x[k], float) else str(x[k]) for k in keys) + '\n')

md = ['# GRACE results\n']
for metric, title in [('R1', 'R@1 on held-out split C (full model in brackets)'),
                      ('r_agree', 'Retrieval top-1 agreement with the full model'),
                      ('p_agree', 'Prototype (pseudo-class) agreement with the full model')]:
    md.append(f'\n## {title}\n')
    budgets = sorted({x['budget'] for x in rows})
    for b in budgets:
        md.append(f'\n### {int(100*b)}% parameters removed\n')
        md.append('| dataset | model | ' + ' | '.join(SHORT[m] for m in METHODS) + ' |')
        md.append('|---|---|' + '---|' * len(METHODS))
        for r in runs:
            d = r['budgets'].get(str(b))
            if not d: continue
            vals = [d[m][metric] for m in METHODS]
            best = max(vals)
            cells = [(f'**{v:.3f}**' if v == best else f'{v:.3f}') for v in vals]
            name = r['model'].split('.')[0].replace('vit_', '')
            full = f' ({r["full"]["C"]["R1"]:.3f})' if metric == 'R1' else ''
            md.append(f'| {r["dataset"]} | {name}{full} | ' + ' | '.join(cells) + ' |')
md.append('\n## Learn-then-Test certificate (delta = %s)\n' % (runs[0]['args']['delta'] if runs else ''))
md.append('| dataset | model | task@alpha | certified removed | held-out disagreement | R@1 |')
md.append('|---|---|---|---|---|---|')
for r in runs:
    for key, e in r['ltt'].items():
        if e['index'] >= 0:
            md.append(f'| {r["dataset"]} | {r["model"].split(".")[0]} | {key} | {100*e["removed"]:.1f}% | {e["disagreement_C"]:.3f} | {e["R1_C"]:.4f} |')
        else:
            md.append(f'| {r["dataset"]} | {r["model"].split(".")[0]} | {key} | none | - | - |')
md.append('\n## Physical export (T4, fp16, batch 128)\n')
md.append('| dataset | model | budget | params (M) | img/s | speedup | max diff |')
md.append('|---|---|---|---|---|---|---|')
for r in runs:
    for e in r['export']:
        md.append(f'| {r["dataset"]} | {r["model"].split(".")[0]} | {int(100*e["budget"])}% | {e["params"]/1e6:.1f} | '
                  f'{e["img_per_s"]:.0f} | x{e["speedup"]:.2f} | {e["max_abs_diff"]:.1e} |')
md.append('\n## Cost-model tightness (random removal sets, split A)\n')
md.append('| dataset | model | units | spearman | median true/pred |')
md.append('|---|---|---|---|---|')
for r in runs:
    for t in r['tightness']:
        md.append(f'| {r["dataset"]} | {r["model"].split(".")[0]} | {t["units"]} | {t["spearman"]:.3f} | {t["median_true_over_pred"]:.3f} |')
open(os.path.join(a.out_root, 'summary.md'), 'w').write('\n'.join(md) + '\n')
print('\n'.join(md[:40]))

try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    n = len(runs)
    if n:
        cols = min(4, n); rws = (n + cols - 1) // cols
        fig, axs = plt.subplots(rws, cols, figsize=(4.2 * cols, 3.4 * rws), squeeze=False)
        for i, r in enumerate(runs):
            ax = axs[i // cols][i % cols]
            ax.plot([100 * m['removed'] for m in r['curve']], [m['R1'] for m in r['curve']], 'o-', lw=2, label='GRACE')
            for meth in METHODS[:-1]:
                pts = sorted((100 * d[meth]['removed'], d[meth]['R1']) for d in r['budgets'].values())
                ax.plot(*zip(*pts), 's--', alpha=.8, label=SHORT[meth])
            ax.axhline(r['full']['C']['R1'], color='k', ls=':')
            ax.set_title(f'{r["dataset"]} / {r["model"].split(".")[0].replace("vit_", "")}', fontsize=9)
            ax.set_xlabel('% params removed', fontsize=8); ax.set_ylabel('R@1', fontsize=8); ax.grid(alpha=.3)
        axs[0][0].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(a.out_root, 'summary_tradeoff.png'), dpi=130)
except Exception as ex:
    print('plot failed', ex)
print('wrote', os.path.join(a.out_root, 'summary.md'))
