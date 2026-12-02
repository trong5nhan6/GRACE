"""Turn the raw dataset archives (downloaded from Drive) into ImageFolder layout via symlinks.

  python scripts/prepare_data.py --name cub      --src /kaggle/tmp/dl/cub      --dst /kaggle/working/data/cub
  python scripts/prepare_data.py --name all      --src /tmp/raw                --dst /tmp/data
  supported --name: cub | cars | pets | flowers | aircraft | imagefolder | all
  ('all' finds the five datasets under --src by folder name and writes <dst>/<name> for each)

Accepted layouts: CUB_200_2011 (images/<class>/); Stanford Cars as car_ims + cars_annos.mat OR as
anno_{train,test}.csv + car_data/{train,test}/<class name>/; Oxford Pets images/*.jpg; Flowers-102 as
102flowers + imagelabels.mat OR as {train,valid,test}/<label 1..102>/; FGVC-Aircraft data/variants.txt.

--src is a folder containing the archive(s) (.tgz/.tar.gz/.tar/.zip, extracted automatically) or the
extracted files. Output: <dst>/<class>/<image> (symlinks). Class folder names are chosen so that the
sorted order matches the standard class order, hence 'second half of the classes' = standard DML test split
(CUB 101-200, Cars 99-196).
"""
import argparse, glob, os, re, shutil, tarfile, zipfile
from collections import Counter

IMG = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')


def extract_all(src):
    for f in sorted(glob.glob(os.path.join(src, '**', '*'), recursive=True)):
        low = f.lower()
        done = f + '.extracted'
        if os.path.exists(done):
            continue
        out = os.path.dirname(f)
        try:
            if low.endswith(('.tgz', '.tar.gz', '.tar')):
                print('extract', f, flush=True); tarfile.open(f).extractall(out)
            elif low.endswith('.zip'):
                print('extract', f, flush=True); zipfile.ZipFile(f).extractall(out)
            else:
                continue
        except Exception as e:
            print(f'ERROR extracting {f}: {e!r} (incomplete download? delete it and download again)'); continue
        open(done, 'w').close()


def find(src, pattern):
    hits = sorted(glob.glob(os.path.join(src, '**', pattern), recursive=True))
    return hits


def link(dst, cls, path, name=None):
    """symlink (Linux/Kaggle); falls back to a hard link, then a copy (e.g. Windows without symlink rights)."""
    d = os.path.join(dst, cls)
    os.makedirs(d, exist_ok=True)
    t = os.path.join(d, name or os.path.basename(path))
    if os.path.exists(t):
        return
    try:
        os.symlink(os.path.abspath(path), t)
    except OSError:
        try:
            os.link(os.path.abspath(path), t)
        except OSError:
            shutil.copy2(path, t)


def safe(s):
    return re.sub(r'[^\w\-\.]+', '_', s.strip())


def prep_cub(src, dst):
    imgs = [d for d in find(src, 'images') if os.path.isdir(d) and 'CUB_200_2011' in d]
    root = imgs[0] if imgs else [d for d in find(src, 'images') if os.path.isdir(d)][0]
    for cls in sorted(os.listdir(root)):
        for f in sorted(os.listdir(os.path.join(root, cls))):
            if f.lower().endswith(IMG):
                link(dst, cls, os.path.join(root, cls, f))


def prep_cars(src, dst):
    mats = find(src, 'cars_annos.mat')
    if mats:                                   # classic DML format: car_ims/ + cars_annos.mat
        from scipy.io import loadmat
        ann = loadmat(mats[0])['annotations'][0]
        base = os.path.dirname(mats[0])
        car_ims = find(src, 'car_ims')
        base_ims = os.path.dirname(car_ims[0]) if car_ims else base
        for a in ann:
            rel = str(a['relative_im_path'][0]); c = int(a['class'][0][0])
            p = os.path.join(base_ims, rel)
            if os.path.exists(p):
                link(dst, f'{c:03d}', p)
        return
    csvs = find(src, 'anno_train.csv')
    if csvs:                                   # anno_{train,test}.csv (fname,x1,y1,x2,y2,class 1..196) + car_data/{train,test}/<name>/
        base = os.path.dirname(csvs[0])
        for split in ['train', 'test']:
            roots = [d for d in find(base, split) if os.path.isdir(d)]
            paths = {}
            for r in roots:
                for f in glob.glob(os.path.join(r, '*', '*')):
                    if f.lower().endswith(IMG):
                        paths[os.path.basename(f)] = f
            n = 0
            for line in open(os.path.join(base, f'anno_{split}.csv')):
                parts = line.strip().split(',')
                if len(parts) < 6 or parts[0] not in paths:
                    continue
                link(dst, f'{int(parts[-1]):03d}', paths[parts[0]], name=f'{split}_{parts[0]}'); n += 1
            print(f'cars {split}: {n} images')
        return
    prep_imagefolder(src, dst)                 # e.g. Kaggle "cars by classes folder" (train/ + test/ merged)
    print('WARNING: cars without cars_annos.mat -> classes sorted by NAME, not the standard 1-196 order')


def prep_pets(src, dst):
    files = [f for f in find(src, '*.jpg') if os.sep + 'images' + os.sep in f]
    for f in files:
        cls = os.path.basename(f).rsplit('_', 1)[0]
        link(dst, cls.lower(), f)


def prep_flowers(src, dst):
    mats = find(src, 'imagelabels.mat')
    if not mats:                               # {train,valid,test}/<label 1..102>/<image>
        n = 0
        for split in ['train', 'valid', 'test']:
            for r in [d for d in find(src, split) if os.path.isdir(d)]:
                for c in os.listdir(r):
                    if not c.isdigit():
                        continue
                    for f in os.listdir(os.path.join(r, c)):
                        if f.lower().endswith(IMG):
                            link(dst, f'{int(c):03d}', os.path.join(r, c, f), name=f'{split}_{f}'); n += 1
        print(f'flowers: {n} images')
        return
    from scipy.io import loadmat
    labels = loadmat(mats[0])['labels'][0]
    for f in find(src, 'image_*.jpg'):
        i = int(re.findall(r'(\d+)', os.path.basename(f))[0])
        link(dst, f'{int(labels[i - 1]):03d}', f)


def prep_aircraft(src, dst):
    data = os.path.dirname(find(src, 'variants.txt')[0])
    variants = [l.strip() for l in open(os.path.join(data, 'variants.txt')) if l.strip()]
    order = {v: i for i, v in enumerate(variants)}
    for split in ['train', 'val', 'test']:
        for line in open(os.path.join(data, f'images_variant_{split}.txt')):
            img, var = line.strip().split(' ', 1)
            link(dst, f'{order[var]:03d}_{safe(var)}', os.path.join(data, 'images', img + '.jpg'))


def prep_imagefolder(src, dst):
    """Any tree of <...>/<class>/<image>; train/val/test sub-trees with the same class names are merged."""
    cnt = Counter()
    for f in glob.glob(os.path.join(src, '**', '*'), recursive=True):
        if f.lower().endswith(IMG):
            cls = os.path.basename(os.path.dirname(f))
            link(dst, safe(cls), f); cnt[cls] += 1
    print(f'{len(cnt)} classes')


# folder-name patterns used by --name all (first match wins, searched up to 5 levels below --src)
AUTO = {'cub': ['CUB_200_2011', 'cub'], 'cars': ['Cars196', 'stanford_cars', 'cars'],
        'pets': ['Oxford-IIIT Pet', 'oxford_pets', 'pets'], 'flowers': ['Flowers 102', 'flowers102', 'flowers'],
        'aircraft': ['FGVC Aircraft', 'fgvc-aircraft', 'aircraft']}


def autodetect(src):
    dirs = [d for k in range(1, 6) for d in glob.glob(os.path.join(src, *['*'] * k)) if os.path.isdir(d)]   # up to 5 levels deep
    found = {}
    for name, pats in AUTO.items():
        for pat in pats:
            hit = [d for d in dirs if pat.lower() in os.path.basename(d).lower()]
            if hit:
                found[name] = sorted(hit, key=len)[0]; break
    return found


def run(name, src, dst):
    if os.path.exists(dst):
        shutil.rmtree(dst)
    globals()['prep_' + name](src, dst)
    classes = sorted(os.listdir(dst))
    n = sum(len(os.listdir(os.path.join(dst, c))) for c in classes)
    print(f'[{name}] {len(classes)} classes, {n} images -> {dst}  (eval = classes {len(classes)//2+1}..{len(classes)})')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True, choices=['cub', 'cars', 'pets', 'flowers', 'aircraft', 'imagefolder', 'all'])
    ap.add_argument('--src', required=True)
    ap.add_argument('--dst', required=True)
    ap.add_argument('--only', default='', help="with --name all: comma-separated subset, e.g. 'cub,cars'")
    ap.add_argument('--no_extract', action='store_true', help='do not unzip archives found under --src (e.g. read-only Kaggle input)')
    a = ap.parse_args()
    if not a.no_extract:
        extract_all(a.src)
    if a.name == 'all':
        found = autodetect(a.src)
        want = [x for x in a.only.split(',') if x] or list(AUTO)
        for name in want:
            if name not in found:
                print(f'[{name}] NOT FOUND under {a.src}'); continue
            print(f'[{name}] source folder: {found[name]}')
            try:
                run(name, found[name], os.path.join(a.dst, name))
            except Exception as e:            # one broken dataset must not stop the others
                import traceback; traceback.print_exc()
                print(f'[{name}] FAILED: {e!r}')
                shutil.rmtree(os.path.join(a.dst, name), ignore_errors=True)
    else:
        run(a.name, a.src, a.dst)
