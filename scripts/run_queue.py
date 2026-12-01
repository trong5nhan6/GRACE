"""Run every (model, dataset) pair, one job per GPU at a time, until the queue is empty.
Finished runs (results.json present) are skipped, so the notebook can simply be re-run to resume.

  python scripts/run_queue.py --gpus 0,1 --data_base /kaggle/working/data --out_root /kaggle/working/outputs \
      --datasets cub,cars,pets,flowers,aircraft --models dinov3_s,dinov3_b,clip_b,siglip2_b
"""
import argparse, os, subprocess, sys, time

MODELS = {   # short name -> (timm name, extra args tuned for a 16 GB T4)
    'dinov3_s': ('vit_small_patch16_dinov3.lvd1689m', ['--k', '16', '--cost_bs', '64', '--bs', '512']),
    'dinov3_b': ('vit_base_patch16_dinov3.lvd1689m', ['--k', '8', '--cost_bs', '32', '--bs', '256']),
    'clip_b': ('vit_base_patch16_clip_224.openai', ['--k', '8', '--cost_bs', '32', '--bs', '256']),
    'siglip2_b': ('vit_base_patch16_siglip_224.v2_webli', ['--k', '8', '--cost_bs', '32', '--bs', '256']),
}

ap = argparse.ArgumentParser()
ap.add_argument('--gpus', default='0,1')
ap.add_argument('--data_base', default='/tmp/data')
ap.add_argument('--out_root', default='/kaggle/working/outputs')
ap.add_argument('--cache_dir', default='/tmp/cache')
ap.add_argument('--datasets', default='cub,cars,pets,flowers,aircraft')
ap.add_argument('--models', default='dinov3_s,dinov3_b,clip_b,siglip2_b')
ap.add_argument('--extra', default='', help='extra args passed to every run, e.g. "--budgets 0.3,0.5"')
a = ap.parse_args()

here = os.path.dirname(os.path.abspath(__file__))
gpus = a.gpus.split(',')
ds = [d for d in a.datasets.split(',') if d]
jobs = []
for m in a.models.split(','):                 # model-major, datasets interleaved -> the 2 GPUs rarely
    for d in ds:                              # build the same image cache at the same time
        name, extra = MODELS[m]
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
