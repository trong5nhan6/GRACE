"""Turn the raw dataset archives (downloaded from Drive) into ImageFolder layout via symlinks.

  python scripts/prepare_data.py --name cub      --src /kaggle/tmp/dl/cub      --dst /kaggle/working/data/cub
  supported --name: cub | cars | pets | flowers | aircraft | imagefolder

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
        if low.endswith(('.tgz', '.tar.gz', '.tar')):
            print('extract', f); tarfile.open(f).extractall(out)
        elif low.endswith('.zip'):
            print('extract', f); zipfile.ZipFile(f).extractall(out)
        else:
            continue
        open(done, 'w').close()


def find(src, pattern):
    hits = sorted(glob.glob(os.path.join(src, '**', pattern), recursive=True))
    return hits


def link(dst, cls, path):
    d = os.path.join(dst, cls)
    os.makedirs(d, exist_ok=True)
    t = os.path.join(d, os.path.basename(path))
    if not os.path.exists(t):
        os.symlink(os.path.abspath(path), t)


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
    prep_imagefolder(src, dst)                 # e.g. Kaggle "cars by classes folder" (train/ + test/ merged)
    print('WARNING: cars without cars_annos.mat -> classes sorted by NAME, not the standard 1-196 order')


def prep_pets(src, dst):
    files = [f for f in find(src, '*.jpg') if os.sep + 'images' + os.sep in f]
    for f in files:
        cls = os.path.basename(f).rsplit('_', 1)[0]
        link(dst, cls.lower(), f)


def prep_flowers(src, dst):
    from scipy.io import loadmat
    labels = loadmat(find(src, 'imagelabels.mat')[0])['labels'][0]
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


ap = argparse.ArgumentParser()
ap.add_argument('--name', required=True, choices=['cub', 'cars', 'pets', 'flowers', 'aircraft', 'imagefolder'])
ap.add_argument('--src', required=True)
ap.add_argument('--dst', required=True)
a = ap.parse_args()
extract_all(a.src)
if os.path.exists(a.dst):
    shutil.rmtree(a.dst)
globals()['prep_' + a.name](a.src, a.dst)
classes = sorted(os.listdir(a.dst))
n = sum(len(os.listdir(os.path.join(a.dst, c))) for c in classes)
print(f'[{a.name}] {len(classes)} classes, {n} images -> {a.dst}  (eval = classes {len(classes)//2+1}..{len(classes)})')
