"""Training with the paper's recipe: SGD(momentum 0.9, wd 1e-4), batch 128, lr 0.1 divided by 10 at
50% and 75% of training (paper: 32k/48k of 64k iterations = same fractions), He init.

Every run is identified by a run_name and saved as
    results/runs/<run_name>.json       final metrics + config + time
    results/histories/<run_name>.csv   per-epoch train/val/test loss & error (learning curves)
    checkpoints/<run_name>.pt          final weights (fp32, ~1-7 MB)
If the JSON already exists the run is SKIPPED, so a notebook can be re-run after a Colab disconnect
and it continues where it stopped.
Owner: Yusra Khosa.
"""
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

import pandas as pd
import torch
import torch.nn as nn

from .data import get_loaders, load_raw, NUM_CLASSES
from .evaluate import compute_metrics, predict
from .models import build_model, count_params
from .utils import SMOKE, CKPT_DIR, HIST_DIR, RUNS_DIR, describe_env, get_device, load_json, save_json, set_seed


@dataclass
class Config:
    dataset: str = "cifar10"        # cifar10 | cifar100 | fake
    arch: str = "resnet"            # resnet | plain
    depth: int = 20                 # 20, 32, 44, 56, 110
    shortcut: str = "A"             # A (zero-pad, paper) | B (projection)
    augment: bool = True
    epochs: int = 50                # paper = 182 epochs (64k iters on 45k images)
    batch_size: int = 128
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 1e-4
    milestones: tuple = (0.5, 0.75)  # fractions of training where lr /= 10
    warmup_epochs: float = 0.0      # paper uses ~1 epoch at lr 0.01 for ResNet-110
    val_size: int = 5000
    seed: int = 0
    amp: bool = True
    train_subset: Optional[int] = None
    tag: str = ""

    @property
    def run_name(self):
        return (f"{self.dataset}_{self.arch}{self.depth}_sc{self.shortcut}_aug{int(self.augment)}"
                f"_e{self.epochs}_s{self.seed}{('_' + self.tag) if self.tag else ''}")


_RAW_CACHE = {}


def _raw(dataset):
    if dataset not in _RAW_CACHE:
        _RAW_CACHE[dataset] = load_raw(dataset)
    return _RAW_CACHE[dataset]


@torch.no_grad()
def _eval_loss_err(model, loader, crit, device, amp):
    model.eval()
    tot, loss, wrong = 0, 0.0, 0
    for x, y in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            out = model(x)
            loss += crit(out.float(), y).item() * len(y)
        wrong += (out.argmax(1) != y).sum().item()
        tot += len(y)
    return loss / tot, 100 * wrong / tot


def make_scheduler(opt, cfg, steps_per_epoch):
    total = cfg.epochs * steps_per_epoch
    drops = [int(m * total) for m in cfg.milestones]
    warm = int(cfg.warmup_epochs * steps_per_epoch)

    def factor(step):
        if step < warm:
            return 0.1
        return 0.1 ** sum(step >= d for d in drops)
    return torch.optim.lr_scheduler.LambdaLR(opt, factor)


def train_run(cfg: Config, overwrite=False, verbose=True, print_every=5):
    """Train one configuration end-to-end (or load its saved summary if already done)."""
    out_json = RUNS_DIR / f"{cfg.run_name}.json"
    if out_json.exists() and not overwrite:
        if verbose:
            print(f"✓ {cfg.run_name} already done - skipping (overwrite=True to retrain)")
        return load_json(out_json)

    device = get_device()
    amp = cfg.amp and device.type == "cuda"
    set_seed(cfg.seed)
    L = get_loaders(cfg.dataset, cfg.batch_size, cfg.augment, cfg.val_size, split_seed=0,
                    device=device, raw=_raw(cfg.dataset), seed=cfg.seed, train_subset=cfg.train_subset)
    model = build_model(cfg.arch, cfg.depth, L["num_classes"], cfg.shortcut).to(device)
    model = model.to(memory_format=torch.channels_last) if device.type == "cuda" else model
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum,
                          weight_decay=cfg.weight_decay, nesterov=False)
    sched = make_scheduler(opt, cfg, len(L["train"]))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    crit = nn.CrossEntropyLoss()
    hist = []
    n_epochs = min(cfg.epochs, 2) if SMOKE else cfg.epochs
    if verbose:
        print(f"▶ {cfg.run_name} | params {count_params(model):,} | {L['sizes']} | {device} amp={amp}")
    t_start = time.time()
    for ep in range(1, n_epochs + 1):
        model.train()
        t0, n, loss_sum, wrong = time.time(), 0, 0.0, 0
        lr_now = opt.param_groups[0]["lr"]
        for x, y in L["train"]:
            if device.type == "cuda":
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                out = model(x)
                loss = crit(out.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item() * len(y)
            wrong += (out.argmax(1) != y).sum().item()
            n += len(y)
        if not math.isfinite(loss_sum):
            raise RuntimeError(f"loss became NaN/inf at epoch {ep}")
        row = dict(epoch=ep, lr=lr_now, train_loss=loss_sum / n,
                   train_err=100 * wrong / n, epoch_time_s=time.time() - t0)
        if L["val"] is not None:
            row["val_loss"], row["val_err"] = _eval_loss_err(model, L["val"], crit, device, amp)
        row["test_loss"], row["test_err"] = _eval_loss_err(model, L["test"], crit, device, amp)
        hist.append(row)
        if verbose and (ep % print_every == 0 or ep in (1, n_epochs)):
            print(f"  ep {ep:3d}/{n_epochs} lr {row['lr']:.4f} | train err {row['train_err']:5.2f} "
                  f"| val err {row.get('val_err', float('nan')):5.2f} | test err {row['test_err']:5.2f} "
                  f"| {row['epoch_time_s']:.1f}s/ep")
    train_time = time.time() - t_start

    model = model.to(memory_format=torch.contiguous_format)
    summary = dict(run_name=cfg.run_name, config=asdict(cfg), params=count_params(model),
                   train_time_s=train_time, env=describe_env(),
                   test=compute_metrics(*predict(model, L["test"], device, amp)),
                   val=compute_metrics(*predict(model, L["val"], device, amp)) if L["val"] is not None else None,
                   final_train_err=hist[-1]["train_err"])
    pd.DataFrame(hist).to_csv(HIST_DIR / f"{cfg.run_name}.csv", index=False)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, CKPT_DIR / f"{cfg.run_name}.pt")
    save_json(summary, out_json)
    if verbose:
        t = summary["test"]
        print(f"■ {cfg.run_name}: test err {t['top1_err']:.2f}% | top-5 err {t['top5_err']:.2f}% | "
              f"macro-F1 {t['f1_macro']:.2f} | {train_time / 60:.1f} min")
    return summary


def load_trained(cfg: Config, device=None, train_if_missing=False):
    """Load the checkpoint for cfg (optionally training it first if nobody has produced it yet)."""
    path = CKPT_DIR / f"{cfg.run_name}.pt"
    if not path.exists():
        if not train_if_missing:
            raise FileNotFoundError(f"{path.name} not found - run sync_from_github() or train it.")
        train_run(cfg)
    device = device or get_device()
    model = build_model(cfg.arch, cfg.depth, NUM_CLASSES[cfg.dataset], cfg.shortcut)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.to(device).eval()


def overfit_one_batch(model, x, y, steps=300, lr=0.05, device=None, log_every=25):
    """Sanity test: a correct model + loop must drive the loss on ONE fixed batch to ~0 (100% acc).
    No augmentation, no weight decay. Returns list of (step, loss, acc)."""
    device = device or get_device()
    model = model.to(device).train()
    x, y = x.to(device), y.to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    crit, log = nn.CrossEntropyLoss(), []
    for s in range(1, steps + 1):
        out = model(x)
        loss = crit(out, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if s % log_every == 0 or s == 1:
            acc = 100 * (out.argmax(1) == y).float().mean().item()
            log.append((s, loss.item(), acc))
            print(f"  step {s:4d}  loss {loss.item():.4f}  batch acc {acc:5.1f}%")
    return log


def config_from_run(run_name) -> Config:
    """Rebuild the exact Config of a finished run from its saved JSON."""
    c = load_json(RUNS_DIR / f"{run_name}.json")["config"]
    c["milestones"] = tuple(c["milestones"])
    return Config(**c)
