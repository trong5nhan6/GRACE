"""Tables of the certificate study (scripts/run_cert.py).
  python scripts/summarize_cert.py --root /kaggle/working/outputs_cert [--dst DIR] [--alphas 0.05,0.1 --delta 0.05]
--root accepts several folders / wildcards (comma-separated). With --alphas / --delta the certificates are recomputed
offline from cert_losses.npz (no GPU needed; speed-ups are then taken from the stage list when already measured).
Writes <dst>/summary_cert.md and summary_cert.csv."""
import argparse, csv, glob, json, os, runpy, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
ZOO = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'grace', 'zoo.py'))['MODELS']
ZORDER = {v[0]: i for i, v in enumerate(ZOO.values())}

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='/kaggle/working/outputs_cert')
ap.add_argument('--dst', default='')
ap.add_argument('--alphas', default='', help='recompute the certificates at these risk levels')
ap.add_argument('--delta', type=float, default=0.0, help='recompute with this delta (0 = as in the runs)')
a = ap.parse_args()

roots = [r for pat in a.root.split(',') if pat.strip() for r in sorted(glob.glob(pat.strip())) if os.path.isdir(r)]
files = [f for r in roots for f in sorted(glob.glob(os.path.join(r, '*', '*', 'cert.json')))]
runs = [json.load(open(f)) | dict(_dir=os.path.dirname(f)) for f in files]
runs.sort(key=lambda r: (r['dataset'], ZORDER.get(r['model'], 99), r['model']))
print(f'{len(runs)} runs')
dst = a.dst or (roots[0] if roots else '.')
os.makedirs(dst, exist_ok=True)
name = lambda r: r['model'].split('.')[0].replace('vit_', '').replace('_patch16', '').replace('_patch14', '').replace('_reg4', '')

if a.alphas or a.delta:                                   # offline re-certification from the saved loss matrices
    from grace.certify import ltt_fixed_sequence, coverage_experiment
    for r in runs:
        delta = a.delta or r['args']['delta']
        alphas = [float(x) for x in (a.alphas or r['args']['alphas']).split(',')]
        npz = np.load(os.path.join(r['_dir'], 'cert_losses.npz'))
        old, r['cert'] = r['cert'], {}
        for lname, lad in r['ladders'].items():
            for t in r['tasks']:
                LB, LC = npz[f'{lname}|B|{t}'], npz[f'{lname}|C|{t}']
                for al in alphas:
                    k = ltt_fixed_sequence(LB.mean(0).tolist(), LB.shape[0], al, delta)
                    cov = coverage_experiment(np.concatenate([LB, LC]), al, delta, trials=200)
                    m = lad['stages'][k] if k >= 0 else None
                    sp = next((e['speedup'] for kk, e in old.items() if kk.startswith(lname + '|') and e.get('index') == k and m), None)
                    r['cert'][f'{lname}|{t}@{al:g}'] = dict(
                        index=k, removed=m['removed'] if m else 0.0, risk_C=float(LC[:, k].mean()) if m else None,
                        R1=m['R1'] if m else r['full']['C']['R1'], knn=m['knn'] if m else r['full']['C']['knn'], speedup=sp,
                        violation_rate=cov['violation_rate'], none_rate=cov['none_rate'])
        r['args'] = dict(r['args'], delta=delta)

TASK_ORDER = runs[0]['tasks'] if runs else {}
keys = sorted({k.split('|')[1] for r in runs for k in r['cert']}, key=lambda s: (list(TASK_ORDER).index(s.rsplit('@', 1)[0]) if s.rsplit('@', 1)[0] in TASK_ORDER else 99, float(s.rsplit('@', 1)[1])))
ladders = list(dict.fromkeys(k.split('|')[0] for r in runs for k in r['cert']))
with open(os.path.join(dst, 'summary_cert.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['dataset', 'model', 'ladder', 'task', 'alpha', 'delta', 'certified_removed', 'risk_C', 'R1', 'full_R1', 'knn',
                'full_knn', 'speedup', 'violation_rate', 'none_rate'])
    for r in runs:
        for k, e in r['cert'].items():
            lad, ta = k.split('|'); t, al = ta.rsplit('@', 1)
            w.writerow([r['dataset'], r['model'], lad, t, al, r['args']['delta'], round(e['removed'], 4), e['risk_C'], e['R1'],
                        r['full']['C']['R1'], e['knn'], r['full']['C']['knn'], e['speedup'], e['violation_rate'], e['none_rate']])

fmt = lambda e: '-' if e is None else (f'{100*e["removed"]:.1f}%' + (f' x{e["speedup"]:.2f}' if e.get('speedup') and e['removed'] > 0 else ''))
md = ['# Certified compression (Learn-then-Test)\n',
      'Each cell: largest removal certified on split B with  P(risk <= alpha) >= 1 - delta  (fixed-sequence LTT, '
      'Hoeffding-Bentkus), with the measured speed-up of the exported model. Best ladder in bold.\n',
      'Decisions: ' + '; '.join(f'`{t}` = {d}' for t, d in (runs[0]['tasks'] if runs else {}).items()) + '\n']
md.append('\n## Mean certified removal over all runs\n')
md.append('| task@alpha | ' + ' | '.join(ladders) + ' |'); md.append('|---|' + '---|' * len(ladders))
for ta in keys:
    vals = [[r['cert'][f'{l}|{ta}']['removed'] for r in runs if f'{l}|{ta}' in r['cert']] for l in ladders]
    mean = [100 * np.mean(v) if v else None for v in vals]
    best = max(x for x in mean if x is not None)
    md.append(f'| {ta} | ' + ' | '.join('-' if x is None else (f'**{x:.1f}%**' if x == best else f'{x:.1f}%') for x in mean) + ' |')
for ta in keys:
    md.append(f'\n## {ta}  (delta = {runs[0]["args"]["delta"] if runs else "-"})\n')
    md.append('| dataset | model | ' + ' | '.join(ladders) + ' | R@1 at best (full) | held-out risk at best | coverage violation (max) |')
    md.append('|---|---|' + '---|' * (len(ladders) + 3))
    for r in runs:
        es = [r['cert'].get(f'{l}|{ta}') for l in ladders]
        rem = [e['removed'] if e else -1 for e in es]
        bi = int(np.argmax(rem)); b = es[bi]
        cells = [('**' + fmt(e) + '**') if (e and e['removed'] == rem[bi] and e['removed'] > 0) else fmt(e) for e in es]
        viol = max(e['violation_rate'] for e in es if e)
        risk = '-' if b['risk_C'] is None else f'{b["risk_C"]:.3f}'
        md.append(f'| {r["dataset"]} | {name(r)} | ' + ' | '.join(cells)
                  + f' | {b["R1"]:.4f} ({r["full"]["C"]["R1"]:.4f}) | {risk} | {viol:.3f} |')
open(os.path.join(dst, 'summary_cert.md'), 'w', encoding='utf-8').write('\n'.join(md) + '\n')
print('\n'.join(md[:20]))
print('wrote', os.path.join(dst, 'summary_cert.md'))
