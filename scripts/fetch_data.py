"""Download the datasets ONE BY ONE from Google Drive, unzip each into <raw>/ (the 'datasets' folder),
delete its archive right away, and build the ImageFolder view with prepare_data.py.

  python scripts/fetch_data.py --links "cub=<drive url>,cars=<drive url>,..." --only cub,cars \
      --raw /tmp/datasets --data /tmp/data --tmp /tmp/raw

Datasets whose view already exists in --data are skipped, so the script can be re-run after a failure.
Exit code 1 if any requested dataset could not be prepared."""
import argparse, os, re, shutil, subprocess, sys, time, zipfile

ap = argparse.ArgumentParser()
ap.add_argument('--links', required=True, help='comma-separated name=url pairs (Google Drive share links or file ids)')
ap.add_argument('--only', default='', help='subset of names to fetch (default: all in --links)')
ap.add_argument('--raw', default='/tmp/datasets', help='where the archives are unzipped (kept: the views link into it)')
ap.add_argument('--data', default='/tmp/data', help='ImageFolder views built by prepare_data.py')
ap.add_argument('--tmp', default='/tmp/raw', help='where archives are downloaded (each is deleted after unzipping)')
a = ap.parse_args()

here = os.path.dirname(os.path.abspath(__file__))
links = dict(kv.split('=', 1) for kv in a.links.split(',') if kv.strip())
links = {k.strip(): v.strip() for k, v in links.items()}
names = [x for x in a.only.split(',') if x] or list(links)
SKIP = ('/.git/', '__MACOSX/')                    # not needed (Cars196.zip ships its .git folder)


def file_id(url):
    m = re.search(r'/d/([\w-]+)', url) or re.search(r'id=([\w-]+)', url)
    return m.group(1) if m else url


def zip_ok(p):
    try:
        zipfile.ZipFile(p).close(); return True
    except Exception:
        return False


def free_gb(p):
    os.makedirs(p, exist_ok=True)
    return shutil.disk_usage(p).free / 1e9


QUOTA_MSG = ('Google Drive says "Quota exceeded": this file was downloaded too often and Drive blocks it for ~24 h. '
             'Fix: upload the zips once as a Kaggle Dataset and set KAGGLE_INPUT (no quota), or in Drive use '
             '"Make a copy" on the file and put the link of the copy in DRIVE_LINKS (a copy has a fresh quota).')


def drive_error(p):
    """text of a Drive HTML error page saved instead of the zip, else ''"""
    try:
        with open(p, 'rb') as f:
            head = f.read(4096)
    except OSError:
        return ''
    if head[:2] == b'PK':
        return ''
    t = head.decode('utf-8', 'replace')
    m = re.search(r'<title>(.*?)</title>', t, re.S)
    return (m.group(1).strip() if m else t[:120]) or 'empty file'


def download(url, dst):
    """True if dst is a complete zip; 'quota' if Drive refuses the file; False otherwise. Partial files are removed."""
    fid = file_id(url)
    direct = f'https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t'
    for attempt in range(3):
        if zip_ok(dst):
            return True
        err = drive_error(dst) if os.path.exists(dst) else ''
        if err:
            os.remove(dst)
            if 'quota' in err.lower():
                return 'quota'
            print(f'    Drive answered: {err}', flush=True)
        print(f'    download attempt {attempt + 1} ...', flush=True)
        subprocess.call(['curl', '-L', '--fail', '--retry', '3', '--retry-delay', '10', '-C', '-', '-sS', '-o', dst, direct])
    if zip_ok(dst):
        return True
    err = drive_error(dst) if os.path.exists(dst) else ''
    if os.path.exists(dst):
        os.remove(dst)                            # never leave a partial download behind (disk)
    if 'quota' in err.lower():
        return 'quota'
    gd = shutil.which('gdown')
    if gd:
        print('    curl failed, trying gdown ...', flush=True)
        subprocess.call([gd, '--fuzzy', url, '-O', dst])
        if zip_ok(dst):
            return True
        if os.path.exists(dst):
            os.remove(dst)
    return False


def unzip(src, dst):
    with zipfile.ZipFile(src) as z:
        members = [m for m in z.infolist() if not any(s in '/' + m.filename.replace('\\', '/') for s in SKIP)]
        for m in members:
            z.extract(m, dst)
    return len(members)


failed = []
for name in names:
    view = os.path.join(a.data, name)
    if os.path.isdir(view) and os.listdir(view):
        print(f'[{name}] ready (skip)'); continue
    if name not in links:
        print(f'[{name}] no link given'); failed.append(name); continue
    t0 = time.time()
    arc = os.path.join(a.tmp, f'{name}.zip')
    os.makedirs(a.tmp, exist_ok=True)
    print(f'[{name}] downloading -> {arc}  (free in {a.tmp}: {free_gb(a.tmp):.0f} GB)', flush=True)
    ok = download(links[name], arc)
    if ok == 'quota':
        print(f'[{name}] DOWNLOAD FAILED. {QUOTA_MSG}'); failed.append(name); continue
    if not ok:
        print(f'[{name}] DOWNLOAD FAILED: is the file shared as "Anyone with the link"? Is the disk full?')
        failed.append(name); continue
    size = os.path.getsize(arc) / 1e9
    print(f'[{name}] {size:.2f} GB downloaded in {time.time() - t0:.0f}s; unzipping -> {a.raw}', flush=True)
    try:
        n = unzip(arc, a.raw)
    except Exception as e:
        print(f'[{name}] UNZIP FAILED: {e!r}'); failed.append(name); continue
    finally:
        os.remove(arc)                            # this archive is no longer needed
    print(f'[{name}] {n} files unzipped, archive deleted (free: {free_gb(a.raw):.0f} GB)', flush=True)
    subprocess.call([sys.executable, os.path.join(here, 'prepare_data.py'), '--name', 'all', '--src', a.raw,
                     '--dst', a.data, '--only', name])
    if not (os.path.isdir(view) and os.listdir(view)):
        print(f'[{name}] PREPARE FAILED (see above)'); failed.append(name); continue
    print(f'[{name}] done in {time.time() - t0:.0f}s', flush=True)

print('ready:', [n for n in names if n not in failed], '| failed:', failed)
sys.exit(1 if failed else 0)
