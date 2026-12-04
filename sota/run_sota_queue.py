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
ap.add_argument('--keep_cache', type=int, default=0, help='1: keep the image cache of finished datasets in cache_dir')
ap.add_argument('--poll', type=float, default=20, help='seconds between checks')
ap.add_argument('--deadline', type=float, default=0, help='unix time: no job is started that would not finish before it '
                '(estimated from the finished ones), running jobs are stopped at it; 0 = no limit')
a = ap.parse_args()


def free_gb(p):
    import shutil
    try:
        return shutil.disk_usage(p).free / 1e9
    except OSError:
        return float('nan')


def clean_cache(d, jobs, running, cache_dir, out_root, idx=0):
    """delete the image cache of dataset d once no queued or running job needs it (dataset-major queue)"""
    import glob
    if any(j[idx] == d for j in jobs) or any(r[1 + idx] == d for r in running.values()):
        return
    gone = 0
    for f in glob.glob(os.path.join(cache_dir, f'{d}_*.pt')):
        gone += os.path.getsize(f); os.remove(f)
    print(f'  cache of {d} removed ({gone/1e9:.1f} GB) | free: /tmp {free_gb(cache_dir):.0f} GB, output {free_gb(out_root):.1f} GB', flush=True)

if '--save_model' in a.extra:
    print('WARNING: --save_model writes ~0.2-0.3 GB per budget and run into out_root; Kaggle keeps at most ~19.5 GB of output')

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
running, status, skipped, killed, t0 = {}, [], [], set(), time.time()
while jobs or running:
    for g in gpus:
        if g not in running and jobs:
            done_t = [x[-1] * 60 for x in status if x[-2] == 'OK']
            est = sum(done_t) / len(done_t) if done_t else 0
            if a.deadline and time.time() + est > a.deadline:
                print(f'[{(time.time()-t0)/60:6.1f} min] time limit: {len(jobs)} job(s) not started '
                      f'(a job takes ~{est/60:.0f} min) -> run them in another session', flush=True)
                skipped.extend(jobs); jobs.clear(); break
            meth, d, m, name, common = jobs.pop(0)
            log = os.path.join(a.out_root, '_logs', f'{meth}__{d}__{m}.txt')
            cmd = [sys.executable, os.path.join(here, 'run_sota.py'), '--method', meth, '--repo', os.path.join(a.ext, REPOS[meth]),
                   '--model', name, '--dataset', d, '--data_root', os.path.join(a.data_base, d), '--out_root', a.out_root,
                   '--cache_dir', a.cache_dir] + common + a.extra.split()
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, PYTHONUNBUFFERED='1')
            running[g] = (subprocess.Popen(cmd, stdout=open(log, 'w'), stderr=subprocess.STDOUT, env=env), meth, d, m, time.time())
            print(f'[{(time.time()-t0)/60:6.1f} min] GPU{g} start {meth} / {d} / {m}', flush=True)
    time.sleep(a.poll)
    if a.deadline and time.time() > a.deadline:
        for g in running:
            if running[g][0].poll() is not None or running[g][0] in killed:
                continue
            running[g][0].kill(); killed.add(running[g][0])
            print(f'time limit reached: stopping {running[g][1:-1]} (its results are lost; run it again later)', flush=True)
    for g in list(running):
        p, meth, d, m, ts = running[g]
        if p.poll() is not None:
            ok = p.returncode == 0
            status.append((meth, d, m, 'OK' if ok else ('STOPPED (time limit)' if a.deadline and time.time() > a.deadline else f'FAILED ({p.returncode})'), (time.time() - ts) / 60))
            print(f'[{(time.time()-t0)/60:6.1f} min] GPU{g} {"done" if ok else "FAILED"} {meth} / {d} / {m} '
                  f'({(time.time()-ts)/60:.1f} min)' + ('' if ok else f' -> see {a.out_root}/_logs/{meth}__{d}__{m}.txt'), flush=True)
            del running[g]
            if not a.keep_cache:
                clean_cache(d, jobs, running, a.cache_dir, a.out_root, idx=1)
print('\nSUMMARY')
for meth, d, m, s, mins in status:
    print(f'  {meth:8s} {d:10s} {m:10s} {s:12s} {mins:6.1f} min')
for j in skipped:
    print(f'  {j[0]:8s} {j[1]:10s} {j[2]:10s} NOT STARTED (time limit)')
