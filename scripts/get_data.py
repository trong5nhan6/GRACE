"""Prepare the datasets from ONE source:
  * --input given and present (a Kaggle Dataset with the folders or the zips): use ONLY it, never Google Drive;
  * otherwise: download from Google Drive (scripts/fetch_data.py, one zip at a time).

  python scripts/get_data.py --datasets cub,cars,aircraft,pets,flowers --input /kaggle/input/... \
      --links "cub=<url>,cars=<url>,..." --dsets /kaggle/working/GRACE/datasets --data /tmp/data --tmp /tmp/raw

Datasets already prepared in --data are skipped. Exit code 1 if any dataset is missing at the end."""
import argparse, glob, os, subprocess, sys, zipfile

ap = argparse.ArgumentParser()
ap.add_argument('--datasets', required=True)
ap.add_argument('--input', default='', help="Kaggle input folder ('' = none)")
ap.add_argument('--links', default='', help='name=url pairs for Google Drive (used only without --input)')
ap.add_argument('--dsets', required=True, help='where zips are unzipped (the datasets folder)')
ap.add_argument('--data', required=True, help='ImageFolder views')
ap.add_argument('--tmp', default='/tmp/raw', help='download folder for Drive zips')
a = ap.parse_args()

here = os.path.dirname(os.path.abspath(__file__))
names = [d for d in a.datasets.split(',') if d]
ready = lambda d: os.path.isdir(os.path.join(a.data, d)) and bool(os.listdir(os.path.join(a.data, d)))
todo = lambda: [d for d in names if not ready(d)]
KEY = {'cub': 'cub', 'cars': 'car', 'aircraft': 'aircraft', 'pets': 'pet', 'flowers': 'flower'}   # zip-name keywords


def prepare(src, need, extract):
    cmd = [sys.executable, os.path.join(here, 'prepare_data.py'), '--name', 'all', '--src', src,
           '--dst', a.data, '--only', ','.join(need)] + ([] if extract else ['--no_extract'])
    subprocess.call(cmd)


def tree(root, depth=3, limit=40):
    out = []
    for cur, dirs, files in os.walk(root):
        lvl = os.path.relpath(cur, root).count(os.sep) + (cur != root)
        if lvl >= depth:
            dirs[:] = []
        dirs.sort()
        out.append('  ' * lvl + os.path.basename(cur) + f'/  ({len(files)} files)')
        if len(out) >= limit:
            out.append('  ...'); break
    return '\n'.join(out)


print('already prepared:', [d for d in names if ready(d)] or 'none')
has_input = bool(a.input) and os.path.isdir(a.input) and bool(os.listdir(a.input))
if a.input and not has_input:
    print(f'input {a.input} not found or empty -> Google Drive. Mounted inputs:')
    for p in sorted(glob.glob('/kaggle/input/*')) + sorted(glob.glob('/kaggle/input/*/*')) + sorted(glob.glob('/kaggle/input/*/*/*')):
        print('   ', p)

if todo() and has_input:
    print(f'SOURCE: Kaggle input {a.input} (Google Drive is NOT used)', flush=True)
    prepare(a.input, todo(), extract=False)                       # 1) folders (Kaggle unzips uploaded zips)
    need = todo()
    zips = [z for z in glob.glob(os.path.join(a.input, '**', '*.zip'), recursive=True)
            if any(KEY.get(d, d) in os.path.basename(z).lower() for d in need)]
    for z in zips:                                                # 2) zips of the datasets still missing
        print('unzip', z, '->', a.dsets, flush=True)
        with zipfile.ZipFile(z) as f:
            f.extractall(a.dsets, [m for m in f.namelist() if '/.git/' not in '/' + m and '__MACOSX' not in m])
    if zips and todo():
        prepare(a.dsets, todo(), extract=False)
    if todo():
        print(f'\nNOT FOUND in the input: {todo()}. What the input contains:\n{tree(a.input)}')
elif todo():
    print('SOURCE: Google Drive', flush=True)
    if not a.links:
        print('no Drive links given')
    else:
        subprocess.call([sys.executable, os.path.join(here, 'fetch_data.py'), '--links', a.links, '--only', ','.join(todo()),
                         '--raw', a.dsets, '--data', a.data, '--tmp', a.tmp])

print('ready:', [d for d in names if ready(d)], '| missing:', todo())
sys.exit(1 if todo() else 0)
