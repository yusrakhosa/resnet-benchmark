"""Data pipeline for CIFAR-10 / CIFAR-100.

* 45k / 5k train / validation split of the official training set (as in He et al., 2016), fixed seed.
* Paper augmentation: pad 4 px with zeros, random 32x32 crop, random horizontal flip.
* Per-channel mean/std normalisation (computed on the training split - see compute_mean_std()).
* Two loader flavours sharing the SAME split:
    - get_torch_loaders(): standard torchvision Dataset + torch DataLoader (used for M2 checks).
    - get_loaders(fast=True): whole dataset kept on the GPU, augmentation done on GPU in batches.
      Colab only has 2 CPU cores, so this is ~3-5x faster than the CPU DataLoader and is what training uses.
Owner: Muhammad Zafeer.
"""
import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from .utils import DATA_DIR, SMOKE

CIFAR10_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

STATS = {  # per-channel mean / std of the training images (0-1 scale)
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
    "fake": ((0.5, 0.5, 0.5), (0.29, 0.29, 0.29)),
}
NUM_CLASSES = {"cifar10": 10, "cifar100": 100, "fake": 10}


# ----------------------------------------------------------------------------- raw arrays
def load_raw(dataset="cifar10", root=DATA_DIR):
    """Return dict(train_x uint8 [N,32,32,3], train_y int64 [N], test_x, test_y, classes).
    dataset='fake' gives random images (no download) - used only by the smoke test."""
    if dataset == "fake" or SMOKE:
        k = NUM_CLASSES[dataset]
        g = np.random.default_rng(0)
        names = CIFAR10_CLASSES if k == 10 else [f"class{i}" for i in range(k)]
        return dict(train_x=g.integers(0, 256, (2000, 32, 32, 3), dtype=np.uint8),
                    train_y=g.integers(0, k, 2000).astype(np.int64),
                    test_x=g.integers(0, 256, (500, 32, 32, 3), dtype=np.uint8),
                    test_y=g.integers(0, k, 500).astype(np.int64), classes=names)
    import torchvision
    cls = {"cifar10": torchvision.datasets.CIFAR10, "cifar100": torchvision.datasets.CIFAR100}[dataset]
    tr = cls(str(root), train=True, download=True)
    te = cls(str(root), train=False, download=True)
    return dict(train_x=tr.data, train_y=np.array(tr.targets, dtype=np.int64),
                test_x=te.data, test_y=np.array(te.targets, dtype=np.int64), classes=list(tr.classes))


def cifar100_coarse(root=DATA_DIR):
    """CIFAR-100 superclass info read from the original pickle files that torchvision downloads.
    Returns (train_coarse [50000], test_coarse [10000], coarse_names [20])."""
    if SMOKE:
        tr, te = load_raw("cifar100")["train_y"], load_raw("cifar100")["test_y"]
        return tr // 5, te // 5, [f"super{i}" for i in range(20)]
    base = Path(root) / "cifar-100-python"
    def rd(name):
        with open(base / name, "rb") as f:
            return pickle.load(f, encoding="latin1")
    meta = rd("meta")
    return (np.array(rd("train")["coarse_labels"]), np.array(rd("test")["coarse_labels"]),
            meta["coarse_label_names"])


def split_indices(n=50000, val_size=5000, seed=0):
    """Fixed, seeded 45k/5k split. Same seed -> same split for every member and every run."""
    val_size = min(val_size, n // 10)  # only matters for the tiny 'fake' dataset
    perm = np.random.default_rng(seed).permutation(n)
    return perm[val_size:], perm[:val_size]


def compute_mean_std(train_x_uint8):
    x = train_x_uint8.astype(np.float32) / 255.0
    return x.mean(axis=(0, 1, 2)), x.std(axis=(0, 1, 2))


def class_counts(y, num_classes):
    return np.bincount(y, minlength=num_classes)


# ----------------------------------------------------------------------------- standard DataLoader
class NumpyCIFAR(Dataset):
    def __init__(self, x, y, transform):
        self.x, self.y, self.transform = x, y, transform

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        from PIL import Image
        return self.transform(Image.fromarray(self.x[i])), int(self.y[i])


def build_transforms(dataset, augment=True):
    import torchvision.transforms as T
    mean, std = STATS[dataset]
    norm = [T.ToTensor(), T.Normalize(mean, std)]
    train = T.Compose(([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip()] if augment else []) + norm)
    return train, T.Compose(norm)


def get_torch_loaders(dataset="cifar10", batch_size=128, augment=True, val_size=5000,
                      split_seed=0, num_workers=2, raw=None):
    """Classic torchvision/torch DataLoader version of the pipeline."""
    raw = raw or load_raw(dataset)
    tr_idx, va_idx = split_indices(len(raw["train_y"]), val_size, split_seed)
    t_train, t_eval = build_transforms(dataset, augment)
    full_train = NumpyCIFAR(raw["train_x"], raw["train_y"], t_train)
    full_eval = NumpyCIFAR(raw["train_x"], raw["train_y"], t_eval)
    test = NumpyCIFAR(raw["test_x"], raw["test_y"], t_eval)
    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    return dict(train=DataLoader(Subset(full_train, tr_idx), shuffle=True, drop_last=False, **kw),
                val=DataLoader(Subset(full_eval, va_idx), shuffle=False, **kw),
                test=DataLoader(test, shuffle=False, **kw),
                classes=raw["classes"], num_classes=len(raw["classes"]))


# ----------------------------------------------------------------------------- fast GPU loader
class GPULoader:
    """Iterates over (x, y) batches of a uint8 image tensor living on `device`.
    Augmentation (zero-pad 4 + random crop + h-flip) is applied per sample, on the device."""

    def __init__(self, x_uint8, y, dataset, batch_size=128, shuffle=False, augment=False,
                 device="cpu", drop_last=False, seed=0):
        self.x = torch.as_tensor(x_uint8).permute(0, 3, 1, 2).contiguous().to(device)  # N,3,32,32 uint8
        self.y = torch.as_tensor(y).long().to(device)
        mean, std = STATS[dataset]
        self.mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=device).view(1, 3, 1, 1)
        self.bs, self.shuffle, self.augment, self.drop_last = batch_size, shuffle, augment, drop_last
        self.device = device
        self.gen = torch.Generator(device="cpu").manual_seed(seed)
        self.dataset = self  # so len(loader.dataset) works like a DataLoader

    def __len__(self):
        n = len(self.y)
        return n // self.bs if self.drop_last else (n + self.bs - 1) // self.bs

    def _augment(self, x):
        b = x.shape[0]
        x = torch.nn.functional.pad(x, (4, 4, 4, 4))  # zeros, as in the paper
        oy = torch.randint(0, 9, (b,), generator=self.gen).to(x.device)
        ox = torch.randint(0, 9, (b,), generator=self.gen).to(x.device)
        ar = torch.arange(32, device=x.device)
        rows = (oy[:, None] + ar)[:, None, :, None]          # b,1,32,1
        cols = (ox[:, None] + ar)[:, None, None, :]          # b,1,1,32
        bi = torch.arange(b, device=x.device)[:, None, None, None]
        ci = torch.arange(3, device=x.device)[None, :, None, None]
        x = x[bi, ci, rows, cols]
        flip = (torch.rand(b, generator=self.gen) < 0.5).to(x.device)[:, None, None, None]
        return torch.where(flip, x.flip(3), x)

    def __iter__(self):
        n = len(self.y)
        order = torch.randperm(n, generator=self.gen).to(self.device) if self.shuffle else \
            torch.arange(n, device=self.device)
        for i in range(len(self)):
            idx = order[i * self.bs:(i + 1) * self.bs]
            x = self.x[idx].float().div_(255)
            if self.augment:
                x = self._augment(x)
            yield (x - self.mean) / self.std, self.y[idx]


def get_loaders(dataset="cifar10", batch_size=128, augment=True, val_size=5000, split_seed=0,
                device=None, fast=True, raw=None, seed=0, train_subset=None):
    """Main entry point used by training. Returns dict(train, val, test, classes, num_classes, sizes).
    val_size=0 -> train on all 50k (val loader = None)."""
    if not fast:
        return get_torch_loaders(dataset, batch_size, augment, val_size, split_seed, raw=raw)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    raw = raw or load_raw(dataset)
    n = len(raw["train_y"])
    if val_size:
        tr_idx, va_idx = split_indices(n, val_size, split_seed)
    else:
        tr_idx, va_idx = np.arange(n), np.array([], dtype=int)
    if train_subset:
        tr_idx = tr_idx[:train_subset]
    mk = lambda x, y, **k: GPULoader(x, y, dataset, batch_size, device=device, seed=seed, **k)
    out = dict(train=mk(raw["train_x"][tr_idx], raw["train_y"][tr_idx], shuffle=True, augment=augment),
               val=mk(raw["train_x"][va_idx], raw["train_y"][va_idx]) if len(va_idx) else None,
               test=mk(raw["test_x"], raw["test_y"]),
               classes=raw["classes"], num_classes=len(raw["classes"]))
    out["sizes"] = dict(train=len(tr_idx), val=len(va_idx), test=len(raw["test_y"]))
    return out


def check_batch(x, y, num_classes, batch_size=None):
    """Assertions shown in the lab: shapes, dtypes, label range, normalisation."""
    assert x.ndim == 4 and tuple(x.shape[1:]) == (3, 32, 32), f"bad image shape {tuple(x.shape)}"
    assert x.dtype == torch.float32, x.dtype
    assert y.dtype == torch.int64 and y.ndim == 1 and len(y) == len(x)
    assert int(y.min()) >= 0 and int(y.max()) < num_classes
    if batch_size:
        assert len(x) <= batch_size
    assert torch.isfinite(x).all()
    return dict(x_shape=tuple(x.shape), y_shape=tuple(y.shape), x_dtype=str(x.dtype),
                x_mean=round(float(x.mean()), 3), x_std=round(float(x.std()), 3),
                y_min=int(y.min()), y_max=int(y.max()))


def denormalize(x, dataset):
    mean, std = STATS[dataset]
    m = torch.tensor(mean, device=x.device).view(-1, 3, 1, 1) if x.ndim == 4 else torch.tensor(mean).view(3, 1, 1)
    s = torch.tensor(std, device=x.device).view(-1, 3, 1, 1) if x.ndim == 4 else torch.tensor(std).view(3, 1, 1)
    return (x * s.to(x.device) + m.to(x.device)).clamp(0, 1)
