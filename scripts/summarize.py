"""Collect all runs into summary tables + figure.
  python scripts/summarize.py --out_root /kaggle/working/outputs
writes <out_root>/summary.csv, summary.md, summary_tradeoff.png"""
import argparse, glob, json, os

ap = argparse.ArgumentParser()
ap.add_argument('--out_root', default='/kaggle/working/outputs')
a = ap.parse_args()
runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.out_root, '*', '*', 'results.json')))]
print(f'{len(runs)} finished runs')
SHORT = {'Random (mean)': 'Rand', 'Random (ridge)': 'Rand+R', 'Global-1st (mean)': 'Glob',
         'Global-1st (ridge, no margin)': 'Glob+R', 'Kwon-like (Fisher + LS tuning)': 'Kwon',
         'FLAP-like (fluctuation, mean)': 'FLAP', 'CORP-like (local uniform, ridge)': 'CORP',
         'ZipLM-like (local OBS, global, ridge)': 'ZipLM', 'GRACE one-shot': 'G-1shot',
         'GRACE w/o re-calibration': 'G-noRecal', 'GRACE': 'GRACE'}
METHODS = [m for m in SHORT if any(m in d for r in runs for d in r['budgets'].values())]
name = lambda r: r['model'].split('.')[0].replace('vit_', '').replace('_patch16', '')

rows = []
for r in runs:
    for b, d in r['budgets'].items():
        for meth, m in d.items():
            rows.append(dict(dataset=r['dataset'], model=r['model'], budget=float(b), method=meth, full_R1=r['full']['C']['R1'],
                             **{k: m[k] for k in ['removed', 'r_agree', 'p_agree', 'R1', 'drift']}))
keys = ['dataset', 'model', 'budget', 'method', 'removed', 'r_agree', 'p_agree', 'R1', 'full_R1', 'drift']
with open(os.path.join(a.out_root, 'summary.csv'), 'w') as f:
    f.write(','.join(keys) + '\n')
    for x in rows:
        f.write(','.join(str(round(x[k], 5)) if isinstance(x[k], float) else str(x[k]) for k in keys) + '\n')

md = ['# GRACE results\n', 'Methods: ' + ', '.join(f'{v} = {k}' for k, v in SHORT.items() if k in METHODS) + '\n']
for metric, title in [('R1', 'R@1 on held-out split C (full model in brackets)'),
                      ('r_agree', 'Retrieval agreement with the full model (fixed gallery G)'),
                      ('p_agree', 'Prototype (pseudo-class) agreement with the full model')]:
    md.append(f'\n## {title}\n')
    for b in sorted({x['budget'] for x in rows}):
        md.append(f'\n### {round(100*b)}% parameters removed\n')
        md.append('| dataset | model | ' + ' | '.join(SHORT[m] for m in METHODS) + ' |')
        md.append('|---|---|' + '---|' * len(METHODS))
        for r in runs:
            d = r['budgets'].get(str(b))
            if not d: continue
            vals = [d[m][metric] if m in d else None for m in METHODS]
            best = max(v for v in vals if v is not None)
            cells = ['-' if v is None else (f'**{v:.3f}**' if v == best else f'{v:.3f}') for v in vals]
            full = f' ({r["full"]["C"]["R1"]:.3f})' if metric == 'R1' else ''
            md.append(f'| {r["dataset"]} | {name(r)}{full} | ' + ' | '.join(cells) + ' |')

md.append('\n## Learn-then-Test certificate (delta = %s), certified on B, measured on C\n' % (runs[0]['args']['delta'] if runs else ''))
md.append('| dataset | model | task@alpha | certified removed | held-out disagreement | R@1 | coverage: violation rate | none certified | mean removed |')
md.append('|---|---|---|---|---|---|---|---|---|')
for r in runs:
    for key, e in r['ltt'].items():
        c = r.get('coverage', {}).get(key, {})
        cov = (f'{c["violation_rate"]:.3f} | {c["none_rate"]:.2f} | {100*c["mean_removed"]:.1f}%' if c else '- | - | -')
        if e['index'] >= 0:
            md.append(f'| {r["dataset"]} | {name(r)} | {key} | {100*e["removed"]:.1f}% | {e["disagreement_C"]:.3f} | {e["R1_C"]:.4f} | {cov} |')
        else:
            md.append(f'| {r["dataset"]} | {name(r)} | {key} | none | - | - | {cov} |')

md.append('\n## Physical export (fp16, batch 128)\n')
md.append('| dataset | model | budget | params (M) | img/s | speedup | max diff |')
md.append('|---|---|---|---|---|---|---|')
for r in runs:
    for e in r['export']:
        md.append(f'| {r["dataset"]} | {name(r)} | {round(100*e["budget"])}% | {e["params"]/1e6:.1f} | '
                  f'{e["img_per_s"]:.0f} | x{e["speedup"]:.2f} | {e["max_abs_diff"]:.1e} |')

md.append('\n## Cost-model tightness (random removal sets, split A): sum-of-squares vs linear aggregation\n')
md.append('| dataset | model | units | spearman (sq) | true/pred (sq) | spearman (lin) | true/pred (lin) |')
md.append('|---|---|---|---|---|---|---|')
for r in runs:
    for t in r['tightness']:
        md.append(f'| {r["dataset"]} | {name(r)} | {t["units"]} | {t["spearman"]:.3f} | {t["median_true_over_pred"]:.3f} | '
                  f'{t.get("spearman_linear", float("nan")):.3f} | {t.get("median_true_over_pred_linear", float("nan")):.3f} |')
open(os.path.join(a.out_root, 'summary.md'), 'w').write('\n'.join(md) + '\n')
print('\n'.join(md[:40]))

try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    n = len(runs)
    if n:
        cols = min(4, n); rws = (n + cols - 1) // cols
        fig, axs = plt.subplots(rws, cols, figsize=(4.4 * cols, 3.6 * rws), squeeze=False)
        for i, r in enumerate(runs):
            ax = axs[i // cols][i % cols]
            ax.plot([100 * m['removed'] for m in r['curve']], [m['R1'] for m in r['curve']], 'o-', lw=2.2, color='k', label='GRACE')
            for meth in METHODS:
                if meth == 'GRACE': continue
                pts = sorted((100 * d[meth]['removed'], d[meth]['R1']) for d in r['budgets'].values() if meth in d)
                if pts: ax.plot(*zip(*pts), 's--', alpha=.8, ms=3, label=SHORT[meth])
            ax.axhline(r['full']['C']['R1'], color='k', ls=':')
            ax.set_title(f'{r["dataset"]} / {name(r)}', fontsize=9)
            ax.set_xlabel('% params removed', fontsize=8); ax.set_ylabel('R@1', fontsize=8); ax.grid(alpha=.3)
        axs[0][0].legend(fontsize=6)
        fig.tight_layout(); fig.savefig(os.path.join(a.out_root, 'summary_tradeoff.png'), dpi=130)
except Exception as ex:
    print('plot failed', ex)
print('wrote', os.path.join(a.out_root, 'summary.md'))
