"""Run every (method, model, dataset) SOTA job, one job per GPU at a time; finished jobs are skipped.

  python sota/run_sota_queue.py --gpus 0,1 --data_base /tmp/data --out_root /kaggle/working/outputs_sota \
      --ext /kaggle/working/ext --methods snapvit,vbp,tome --datasets cub,cars --models dinov3_b,clip_b
"""
import argparse, os, subprocess, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from grace.zoo import MODELS, DEFAULT_MODELS, DATASETS

REPOS = {'snapvit': 'SnapViT', 'vbp': 'variance-based-pruning', 'tome': 'ToMe'}

ap = argparse.ArgumentParser()
ap.add_argument('--gpus', default='0,1')
ap.add_argument('--data_base', default='/tmp/data')
ap.add_argument('--out_root', default='/kaggle/working/outputs_sota')
ap.add_argument('--cache_dir', default='/tmp/cache')
ap.add_argument('--ext', default='/kaggle/working/ext', help='folder holding the cloned official repositories')
ap.add_argument('--methods', default='vbp,tome,snapvit')
ap.add_argument('--datasets', default=DATASETS)
ap.add_argument('--models', default=DEFAULT_MODELS)
ap.add_argument('--extra', default='', help='extra args passed to every run')
a = ap.parse_args()

here = os.path.dirname(os.path.abspath(__file__))
gpus = a.gpus.split(',')
jobs = []
for d in [x for x in a.datasets.split(',') if x]:    # dataset-major (main datasets first),
    for meth in a.methods.split(','):                 # cheap methods first inside a dataset
        for m in a.models.split(','):
            name, common, _ = MODELS[m]
            if os.path.exists(os.path.join(a.out_root, d, name.replace('/', '_'), meth, 'results.json')):
                print('skip (done):', meth, d, m); continue
            if not os.path.isdir(os.path.join(a.data_base, d)):
                print('skip (no data):', d); continue
            jobs.append((meth, d, m, name, common))
print(f'{len(jobs)} jobs on GPUs {gpus}')
os.makedirs(os.path.join(a.out_root, '_logs'), exist_ok=True)
running, status, t0 = {}, [], time.time()
while jobs or running:
    for g in gpus:
        if g not in running and jobs:
            meth, d, m, name, common = jobs.pop(0)
            log = os.path.join(a.out_root, '_logs', f'{meth}__{d}__{m}.txt')
            cmd = [sys.executable, os.path.join(here, 'run_sota.py'), '--method', meth, '--repo', os.path.join(a.ext, REPOS[meth]),
                   '--model', name, '--dataset', d, '--data_root', os.path.join(a.data_base, d), '--out_root', a.out_root,
                   '--cache_dir', a.cache_dir] + common + a.extra.split()
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, PYTHONUNBUFFERED='1')
            running[g] = (subprocess.Popen(cmd, stdout=open(log, 'w'), stderr=subprocess.STDOUT, env=env), meth, d, m, time.time())
            print(f'[{(time.time()-t0)/60:6.1f} min] GPU{g} start {meth} / {d} / {m}', flush=True)
    time.sleep(20)
    for g in list(running):
        p, meth, d, m, ts = running[g]
        if p.poll() is not None:
            ok = p.returncode == 0
            status.append((meth, d, m, 'OK' if ok else f'FAILED ({p.returncode})', (time.time() - ts) / 60))
            print(f'[{(time.time()-t0)/60:6.1f} min] GPU{g} {"done" if ok else "FAILED"} {meth} / {d} / {m} '
                  f'({(time.time()-ts)/60:.1f} min)' + ('' if ok else f' -> see {a.out_root}/_logs/{meth}__{d}__{m}.txt'), flush=True)
            del running[g]
print('\nSUMMARY')
for meth, d, m, s, mins in status:
    print(f'  {meth:8s} {d:10s} {m:10s} {s:12s} {mins:6.1f} min')
