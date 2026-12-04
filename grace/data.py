"""Fast data path: decode + resize + crop every evaluation image ONCE into a uint8 tensor cache
(on disk, shared by all runs that use the same preprocessing), then normalise on the GPU.
All the many forward/backward passes of the method then read from RAM -> the GPU stays busy."""
import hashlib, os, time
import numpy as np
import torch
import timm
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder


class ToUint8:
    def __call__(self, img):
        a = np.asarray(img.convert('RGB'), dtype=np.uint8)
        return torch.from_numpy(a.transpose(2, 0, 1).copy())


def preprocess_cfg(model):
    cfg = timm.data.resolve_data_config({}, model=model)
    pe = getattr(model, 'patch_embed', None)
    if pe is not None and getattr(pe, 'img_size', None) is not None and not getattr(pe, 'dynamic_img_size', False):
        cfg['input_size'] = (3, *pe.img_size)          # e.g. model created with a non-default img_size
        cfg['crop_pct'] = 1.0 if cfg['input_size'][1] != 224 else cfg['crop_pct']
    tf = timm.data.create_transform(**cfg, is_training=False)
    geo = [t for t in tf.transforms if type(t).__name__ not in ('MaybeToTensor', 'ToTensor', 'Normalize')]
    return cfg, geo


def eval_class_indices(ds, which='second_half'):
    n = len(ds.classes)
    lo = n // 2 if which == 'second_half' else 0
    return np.array([i for i, (_, c) in enumerate(ds.samples) if c >= lo])


def load_cache(root, model, cache_dir, which='second_half', workers=4, log=print):
    cfg, geo = preprocess_cfg(model)
    key = f"{os.path.abspath(root)}|{cfg['input_size']}|{cfg['crop_pct']}|{cfg['interpolation']}|{cfg.get('crop_mode')}|{which}"
    h = hashlib.md5(key.encode()).hexdigest()[:10]
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f'{os.path.basename(os.path.normpath(root))}_{h}.pt')
    lock = path + '.lock'
    while True:
        if os.path.exists(path):
            d = torch.load(path, weights_only=False)
            log(f'cache hit {path}: {tuple(d["x"].shape)}')
            return d, cfg
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL)
            os.close(fd)
            break
        except FileExistsError:
            time.sleep(10)          # another process is building the same cache
    try:
        import torchvision.transforms as T
        ds = ImageFolder(root, transform=T.Compose(geo + [ToUint8()]))
        idx = eval_class_indices(ds, which)
        # Windows spawns worker processes that re-import the calling script (no __main__ guard there): use 0
        dl = DataLoader(Subset(ds, idx), batch_size=64, num_workers=0 if os.name == 'nt' else workers)
        t0 = time.time()
        xs, ys = [], []
        for x, y in dl:
            xs.append(x); ys.append(y)
        d = dict(x=torch.cat(xs), y=torch.cat(ys), paths=[ds.samples[i][0] for i in idx], classes=ds.classes)
        torch.save(d, path + '.tmp'); os.replace(path + '.tmp', path)
        log(f'cache built {path}: {tuple(d["x"].shape)} in {time.time()-t0:.0f}s')
        return d, cfg
    finally:
        if os.path.exists(lock):
            os.remove(lock)


class Batches:
    """Iterate normalised float batches on the GPU from a uint8 CPU cache."""
    def __init__(self, x_u8, idx, bs, cfg, device):
        self.x, self.idx, self.bs, self.dev = x_u8, np.asarray(idx), bs, device
        self.mean = torch.tensor([float(v) for v in cfg['mean']], dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([float(v) for v in cfg['std']], dtype=torch.float32, device=device).view(1, 3, 1, 1)

    def __len__(self):
        return (len(self.idx) + self.bs - 1) // self.bs

    def __iter__(self):
        for i in range(0, len(self.idx), self.bs):
            xb = self.x[torch.as_tensor(self.idx[i:i + self.bs])].to(self.dev, non_blocking=True)
            yield (xb.float().div_(255) - self.mean) / self.std
