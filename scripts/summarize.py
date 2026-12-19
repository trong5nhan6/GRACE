"""Collect GRACE runs and (optionally) SOTA runs into summary tables + figure.
  python scripts/summarize.py --out_root /kaggle/working/outputs [--sota_root /kaggle/working/outputs_sota] [--dst DIR]
writes <dst>/summary.csv, summary.md, summary_tradeoff.png (dst defaults to out_root, or sota_root if out_root is empty)."""
import argparse, glob, json, os, re, runpy
ZOO = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'grace', 'zoo.py'))['MODELS']   # no torch import
ZORDER = {v[0]: i for i, v in enumerate(ZOO.values())}   # tables follow the zoo order (ascending backbone quality)

ap = argparse.ArgumentParser()
ap.add_argument('--out_root', default='/kaggle/working/outputs')
ap.add_argument('--sota_root', default='')
ap.add_argument('--dst', default='')
a = ap.parse_args()

SHORT = {'Random (mean)': 'Rand', 'Random (ridge)': 'Rand+R', 'Global-1st (mean)': 'Glob',
         'Global-1st (ridge, no margin)': 'Glob+R', 'Kwon-like (Fisher + LS tuning)': 'Kwon*',
         'FLAP-like (fluctuation, mean)': 'FLAP*', 'CORP-like (local uniform, ridge)': 'CORP*',
         'ZipLM-like (local OBS, global, ridge)': 'ZipLM*', 'vbp': 'VBP†', 'tome': 'ToMe†', 'snapvit': 'SnapViT†',
         'GRACE one-shot': 'G-1shot', 'GRACE w/o re-calibration': 'G-noRecal', 'GRACE': 'GRACE'}
NOTE = ('`*` = re-implementation in the spirit of the method (their code targets BERT/LLMs); '
        '`†` = official code of the authors run on the same model / data / protocol '
        '(SnapViT NeurIPS 2025, VBP ICCV 2025 without fine-tuning, ToMe ICLR 2023: token merging, removes no parameters, '
        'matched on estimated compute; its "removed" column is the nominal budget).')

roots = lambda v: [r for pat in v.split(',') if pat.strip() for r in sorted(glob.glob(pat.strip())) if os.path.isdir(r)]   # several roots / wildcards
runs = {}
for f in [f for r in roots(a.out_root) for f in sorted(glob.glob(os.path.join(r, '*', '*', 'results.json')))]:
    r = json.load(open(f)); k = (r['dataset'], r['model'], r.get('seed', 0))
    if k in runs:                        # several GRACE-type roots (e.g. outputs + outputs_explore): merge the methods
        for b, d in r['budgets'].items():
            runs[k]['budgets'].setdefault(b, {}).update(d)
    else:
        runs[k] = r
for f in [f for r in roots(a.sota_root) for f in sorted(glob.glob(os.path.join(r, '*', '*', '*', 'results.json')))]:
    s = json.load(open(f))
    r = runs.setdefault((s['dataset'], s['model'], s.get('seed', 0)), dict(dataset=s['dataset'], model=s['model'], full=s['full'],
                                                          budgets={}, ltt={}, coverage={}, export=[], tightness=[], args={}))
    for b, m in s['budgets'].items():
        if 'infeasible' in m:
            continue
        if s['method'] == 'tome':
            m = dict(m, removed=float(b))
        r['budgets'].setdefault(b, {})[s['method']] = m
runs = [runs[k] for k in sorted(runs, key=lambda k: (k[0], ZORDER.get(k[1], 99), k[1], k[2]))]
print(f'{len(runs)} (dataset, model) pairs')
dst = a.dst or (roots(a.out_root) or roots(a.sota_root) or [(a.out_root or a.sota_root or '.').split(',')[0]])[0]
os.makedirs(dst, exist_ok=True)
METHODS = [m for m in SHORT if any(m in d for r in runs for d in r['budgets'].values())]
def short(m):                            # e.g. 'GRACE-MA (dev=0.1)+RF+EA' -> 'MA-dev0.1+RF+EA'
    base, *suf = re.split(r'\+(?=RF|EA|DRF)', m)    # not the '+' of 'calib A+B'
    s = SHORT.get(base) or (base.replace('GRACE-MA (interleaved RF', 'MA-iRF').replace('GRACE (interleaved RF', 'G-iRF')
                            .replace('CORP-like (interleaved RF)', 'CORP-iRF').replace('GRACE-MA (unconstrained)', 'MA-free').replace('GRACE-MA (dev=', 'MA-dev')
                            .replace('GRACE (unconstrained)', 'G-free').replace('GRACE (dev=', 'G-dev')
                            .replace(', cvar=', '-cvar')
                            .replace('CORP-like (local uniform, ridge', 'CORP*').replace('ZipLM-like (local OBS, global, ridge', 'ZipLM*').replace('FLAP (AL-MM, bias compensation', 'FLAP')
                            .replace('TOBS (global, no sensitivity', 'TOBS-gn').replace('TOBS (global, consistent', 'TOBS-gc')
                            .replace('TOBS (global, held-out', 'TOBS-gho').replace('TOBS (global', 'TOBS-g').replace('TOBS (uniform', 'TOBS-u')
                            .replace('TOBS (MA allocation', 'TOBS-ma').replace(', decision-aware', '-w').replace(', own-output target', '-self').replace(', anchored', '-anc').replace(', swap', '-swap').replace(', calib A+B', '-calAB').replace(', flip views', '-flip').replace(', calib ', '-cal')
                            .replace('TOBS (depth-decreasing ', 'TOBS-dec').replace('TOBS (depth-increasing ', 'TOBS-inc').replace('TOBS (depth-increasing', 'TOBS-inc').replace('TOBS (depth-decreasing', 'TOBS-dec').replace(', lam=', '-lam').rstrip(')'))
    return '+'.join([s] + suf)
for m in sorted({k for r in runs for d in r['budgets'].values() for k in d} - set(METHODS)):   # e.g. 'GRACE (dev=0.2)'
    METHODS.append(m); SHORT.setdefault(m, short(m))
name = lambda r: r['model'].split('.')[0].replace('vit_', '').replace('_patch16', '').replace('_patch14', '') + (f' s{r["seed"]}' if r.get('seed') else '')

keys = ['dataset', 'model', 'budget', 'method', 'removed', 'r_agree', 'p_agree', 'R1', 'knn', 'full_R1', 'full_knn', 'drift', 'speedup']
import csv
with open(os.path.join(dst, 'summary.csv'), 'w', newline='') as f:
    w = csv.writer(f)                    # quotes method names that contain commas, e.g. 'Global-1st (ridge, no margin)'
    w.writerow(keys)
    for r in runs:
        for b, d in r['budgets'].items():
            for meth, m in d.items():
                x = dict(dataset=r['dataset'], model=r['model'], budget=float(b), method=meth, full_R1=r['full']['C']['R1'],
                         full_knn=r['full']['C'].get('knn', float('nan')), **{k: m.get(k, float('nan')) for k in keys[4:9] + ['drift', 'speedup']})
                w.writerow([round(x[k], 5) if isinstance(x[k], float) else x[k] for k in keys])

md = ['# GRACE results\n', 'Methods: ' + ', '.join(f'{SHORT[k]} = {k}' for k in METHODS) + '\n', NOTE + '\n']
# leaderboard: over every (dataset, model, budget) cell, R@1 relative to the full model, rank among the methods present
cells = [(r, b, d) for r in runs for b, d in r['budgets'].items() if len(d) > 1]
if cells:
    import numpy as np
    stat = {m: dict(rel=[], rank=[], win=0, n=0) for m in METHODS}
    for r, b, d in cells:
        vals = {m: d[m]['R1'] for m in METHODS if m in d}
        order = sorted(vals.values(), reverse=True)
        for m, v in vals.items():
            st = stat[m]; st['n'] += 1; st['rel'].append(v / r['full']['C']['R1']); st['rank'].append(1 + order.index(v))
            st['win'] += v == order[0]
    md.append(f'\n## Leaderboard (R@1 on C; {len(cells)} cells = dataset x model x budget; rank among the methods run on that cell)\n')
    md.append('| method | cells | wins | mean rank | mean R@1 / full | worst R@1 / full |')
    md.append('|---|---|---|---|---|---|')
    for m in sorted(METHODS, key=lambda m: (np.mean(stat[m]['rank']) if stat[m]['n'] else 99)):
        st = stat[m]
        if st['n']:
            md.append(f'| {SHORT[m]} | {st["n"]} | {st["win"]} | {np.mean(st["rank"]):.2f} | {np.mean(st["rel"]):.3f} | {np.min(st["rel"]):.3f} |')
for metric, title in [('R1', 'Retrieval: R@1 on held-out split C (full model in brackets)'),
                      ('knn', 'Classification: 20-NN top-1 accuracy, queries C vs labelled gallery G (full model in brackets)'),
                      ('r_agree', 'Retrieval agreement with the full model (fixed gallery G)'),
                      ('p_agree', 'Prototype (pseudo-class) agreement with the full model')]:
    md.append(f'\n## {title}\n')
    for b in sorted({float(b) for r in runs for b in r['budgets']}):
        md.append(f'\n### {round(100*b)}% parameters removed\n')
        md.append('| dataset | model | ' + ' | '.join(SHORT[m] for m in METHODS) + ' |')
        md.append('|---|---|' + '---|' * len(METHODS))
        for r in runs:
            d = r['budgets'].get(str(b))
            if not d: continue
            vals = [d[m].get(metric) if m in d else None for m in METHODS]
            ok = [v for v in vals if v is not None]
            best = max(ok) if ok else None
            cells = ['-' if v is None else (f'**{v:.3f}**' if v == best else f'{v:.3f}') for v in vals]
            full = f' ({r["full"]["C"][metric]:.3f})' if metric in ('R1', 'knn') and metric in r['full']['C'] else ''
            md.append(f'| {r["dataset"]} | {name(r)}{full} | ' + ' | '.join(cells) + ' |')

if any(r['ltt'] for r in runs):
    md.append('\n## Learn-then-Test certificate (delta = %s), certified on B, measured on C\n' % next(r['args']['delta'] for r in runs if r['args']))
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

md.append('\n## Measured speed-up (fp16, batch 128, same GPU type)\n')
md.append('| dataset | model | budget | method | params removed | img/s | speedup |')
md.append('|---|---|---|---|---|---|---|')
for r in runs:
    for e in r['export']:
        md.append(f'| {r["dataset"]} | {name(r)} | {round(100*e["budget"])}% | GRACE (exported) | {100*(1-e["params"]/r["total_params"]):.1f}% | '
                  f'{e["img_per_s"]:.0f} | x{e["speedup"]:.2f} |')
    for b, d in sorted(r['budgets'].items()):
        for meth in ('snapvit', 'vbp', 'tome'):
            if meth in d and 'speedup' in d[meth]:
                pr = 0.0 if meth == 'tome' else d[meth]['removed']
                md.append(f'| {r["dataset"]} | {name(r)} | {round(100*float(b))}% | {SHORT[meth]} | {100*pr:.1f}% | '
                          f'{d[meth]["img_per_s"]:.0f} | x{d[meth]["speedup"]:.2f} |')

if any(r['tightness'] for r in runs):
    md.append('\n## Cost-model tightness (random removal sets, split A): sum-of-squares vs linear aggregation\n')
    md.append('| dataset | model | units | spearman (sq) | true/pred (sq) | spearman (lin) | true/pred (lin) |')
    md.append('|---|---|---|---|---|---|---|')
    for r in runs:
        for t in r['tightness']:
            md.append(f'| {r["dataset"]} | {name(r)} | {t["units"]} | {t["spearman"]:.3f} | {t["median_true_over_pred"]:.3f} | '
                      f'{t.get("spearman_linear", float("nan")):.3f} | {t.get("median_true_over_pred_linear", float("nan")):.3f} |')
open(os.path.join(dst, 'summary.md'), 'w', encoding='utf-8').write('\n'.join(md) + '\n')
print('\n'.join(md[:30]))

try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    n = len(runs)
    if n:
        cols = min(4, n); rws = (n + cols - 1) // cols
        fig, axs = plt.subplots(rws, cols, figsize=(4.6 * cols, 3.8 * rws), squeeze=False)
        for i, r in enumerate(runs):
            ax = axs[i // cols][i % cols]
            if r.get('curve'):
                ax.plot([100 * m['removed'] for m in r['curve']], [m['R1'] for m in r['curve']], 'o-', lw=2.2, color='k', label='GRACE')
            for meth in METHODS:
                if meth == 'GRACE' and r.get('curve'): continue
                pts = sorted((100 * d[meth]['removed'], d[meth]['R1']) for d in r['budgets'].values() if meth in d)
                if pts: ax.plot(*zip(*pts), 's--', alpha=.8, ms=3, label=SHORT[meth])
            ax.axhline(r['full']['C']['R1'], color='k', ls=':')
            ax.set_title(f'{r["dataset"]} / {name(r)}', fontsize=9)
            ax.set_xlabel('% params removed', fontsize=8); ax.set_ylabel('R@1', fontsize=8); ax.grid(alpha=.3)
        axs[0][0].legend(fontsize=6)
        fig.tight_layout(); fig.savefig(os.path.join(dst, 'summary_tradeoff.png'), dpi=130)
except Exception as ex:
    print('plot failed', ex)
print('wrote', os.path.join(dst, 'summary.md'))
