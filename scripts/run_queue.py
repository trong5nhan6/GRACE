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
ap.add_argument('--script', default='run_grace.py', help='run_grace.py, run_cert.py (certificate study) or run_explore.py (method exploration)')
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
ds = [d for d in a.datasets.split(',') if d]
jobs = []
for d in ds:                                  # dataset-major: the main datasets (cub, cars) finish first,
    for m in a.models.split(','):             # so a run cut by the 12 h limit already gives complete tables
        name, common, grace_only = MODELS[m]
        extra = common + grace_only
        ex = a.extra.split(); seed = ex[ex.index('--split_seed') + 1] if '--split_seed' in ex else '0'
        out = os.path.join(a.out_root, d, name.replace('/', '_') + (f'__seed{seed}' if seed != '0' else ''),
                           'cert.json' if 'cert' in a.script else 'results.json')
        if os.path.exists(out) and 'explore' not in a.script:    # run_explore decides itself (it can add methods to a run)
            print('skip (done):', d, m); continue
        if not os.path.isdir(os.path.join(a.data_base, d)):
            print('skip (no data):', d); continue
        jobs.append((d, m, name, extra))
print(f'{len(jobs)} jobs on GPUs {gpus}')
os.makedirs(os.path.join(a.out_root, '_logs'), exist_ok=True)
running, status, skipped, killed, t0 = {}, [], [], set(), time.time()
while jobs or running:
    for g in gpus:
        if g not in running and jobs:
            done_t = [x[-1] * 60 for x in status if x[-2] == 'OK' and x[-1] > 2]      # > 2 min: not an 'already done' exit
            est = sum(done_t) / len(done_t) if done_t else 0
            if a.deadline and time.time() + est > a.deadline:
                print(f'[{(time.time()-t0)/60:6.1f} min] time limit: {len(jobs)} job(s) not started '
                      f'(a job takes ~{est/60:.0f} min) -> run them in another session', flush=True)
                skipped.extend(jobs); jobs.clear(); break
            d, m, name, extra = jobs.pop(0)
            log = os.path.join(a.out_root, '_logs', f'{d}__{m}.txt')
            cmd = [sys.executable, os.path.join(here, a.script), '--model', name, '--dataset', d,
                   '--data_root', os.path.join(a.data_base, d), '--out_root', a.out_root, '--cache_dir', a.cache_dir] + extra + a.extra.split()
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, PYTHONUNBUFFERED='1')
            running[g] = (subprocess.Popen(cmd, stdout=open(log, 'w'), stderr=subprocess.STDOUT, env=env), d, m, time.time())
            print(f'[{(time.time()-t0)/60:6.1f} min] GPU{g} start {d} / {m}', flush=True)
    time.sleep(a.poll)
    if a.deadline and time.time() > a.deadline:
        for g in running:
            if running[g][0].poll() is not None or running[g][0] in killed:
                continue
            running[g][0].kill(); killed.add(running[g][0])
            print(f'time limit reached: stopping {running[g][1:-1]} (its results are lost; run it again later)', flush=True)
    for g in list(running):
        p, d, m, ts = running[g]
        if p.poll() is not None:
            ok = p.returncode == 0
            status.append((d, m, 'OK' if ok else ('STOPPED (time limit)' if a.deadline and time.time() > a.deadline else f'FAILED ({p.returncode})'), (time.time() - ts) / 60))
            print(f'[{(time.time()-t0)/60:6.1f} min] GPU{g} {"done" if ok else "FAILED"} {d} / {m} '
                  f'({(time.time()-ts)/60:.1f} min)' + ('' if ok else f' -> see {a.out_root}/_logs/{d}__{m}.txt'), flush=True)
            del running[g]
            if not a.keep_cache:
                clean_cache(d, jobs, running, a.cache_dir, a.out_root, idx=0)
print('\nSUMMARY')
for d, m, s, mins in status:
    print(f'  {d:10s} {m:10s} {s:12s} {mins:6.1f} min')
for j in skipped:
    print(f'  {j[0]:10s} {j[1]:10s} NOT STARTED (time limit)')
