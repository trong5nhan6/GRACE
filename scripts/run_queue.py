"""Run every (model, dataset) pair, one job per GPU at a time, until the queue is empty.
Finished runs (results.json present) are skipped, so the notebook can simply be re-run to resume.

  python scripts/run_queue.py --gpus 0,1 --data_base /kaggle/working/data --out_root /kaggle/working/outputs \
      --datasets cub,cars,pets,flowers,aircraft --models dinov3_s,dinov3_b,clip_b,siglip2_b
"""
import argparse, os, subprocess, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from grace.zoo import MODELS, DEFAULT_MODELS, DATASETS

ap = argparse.ArgumentParser()
ap.add_argument('--gpus', default='0,1')
ap.add_argument('--data_base', default='/tmp/data')
ap.add_argument('--out_root', default='/kaggle/working/outputs')
ap.add_argument('--cache_dir', default='/tmp/cache')
ap.add_argument('--datasets', default=DATASETS)
ap.add_argument('--models', default=DEFAULT_MODELS)
ap.add_argument('--extra', default='', help='extra args passed to every run, e.g. "--budgets 0.3,0.5"')
a = ap.parse_args()

here = os.path.dirname(os.path.abspath(__file__))
gpus = a.gpus.split(',')
ds = [d for d in a.datasets.split(',') if d]
jobs = []
for d in ds:                                  # dataset-major: the main datasets (cub, cars) finish first,
    for m in a.models.split(','):             # so a run cut by the 12 h limit already gives complete tables
        name, common, grace_only = MODELS[m]
        extra = common + grace_only
        out = os.path.join(a.out_root, d, name.replace('/', '_'), 'results.json')
        if os.path.exists(out):
            print('skip (done):', d, m); continue
        if not os.path.isdir(os.path.join(a.data_base, d)):
            print('skip (no data):', d); continue
        jobs.append((d, m, name, extra))
print(f'{len(jobs)} jobs on GPUs {gpus}')
os.makedirs(os.path.join(a.out_root, '_logs'), exist_ok=True)
running, status, t0 = {}, [], time.time()
while jobs or running:
    for g in gpus:
        if g not in running and jobs:
            d, m, name, extra = jobs.pop(0)
            log = os.path.join(a.out_root, '_logs', f'{d}__{m}.txt')
            cmd = [sys.executable, os.path.join(here, 'run_grace.py'), '--model', name, '--dataset', d,
                   '--data_root', os.path.join(a.data_base, d), '--out_root', a.out_root, '--cache_dir', a.cache_dir] + extra + a.extra.split()
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, PYTHONUNBUFFERED='1')
            running[g] = (subprocess.Popen(cmd, stdout=open(log, 'w'), stderr=subprocess.STDOUT, env=env), d, m, time.time())
            print(f'[{(time.time()-t0)/60:6.1f} min] GPU{g} start {d} / {m}', flush=True)
    time.sleep(20)
    for g in list(running):
        p, d, m, ts = running[g]
        if p.poll() is not None:
            ok = p.returncode == 0
            status.append((d, m, 'OK' if ok else f'FAILED ({p.returncode})', (time.time() - ts) / 60))
            print(f'[{(time.time()-t0)/60:6.1f} min] GPU{g} {"done" if ok else "FAILED"} {d} / {m} '
                  f'({(time.time()-ts)/60:.1f} min)' + ('' if ok else f' -> see {a.out_root}/_logs/{d}__{m}.txt'), flush=True)
            del running[g]
print('\nSUMMARY')
for d, m, s, mins in status:
    print(f'  {d:10s} {m:10s} {s:12s} {mins:6.1f} min')
