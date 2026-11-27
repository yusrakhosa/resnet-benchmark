"""
yusra_models_training.py  --  OWNER: Yusra Khosa (team lead)
=================================================================
Plain + residual CIFAR networks (He et al. 2016, Sec. 4.2), the training loop
that follows the paper's recipe, and the results schema everybody else reads.

Milestones covered
  M1-2 (30 Oct)  describe_architecture(), draw_architecture(), hand_param_count(),
                 overfit_one_batch(), baseline run (--mode baseline)
  M3   (20 Nov)  run_cifar10_grid()  -> reproduction of ResNet-20/32/44/56 vs plain
  M5   (18 Dec)  integration of everyone's work, final repo cleanup

Contract with teammates (do not change without telling them)
  * Zafeer's file provides   get_loaders(...) -> (train, val, test, meta)
  * This file provides       TrainConfig, build_model, train_model, load_checkpoint,
                             load_results, result_path
  * Every run writes         results/<dataset>/<run_name>.json   (small, push to git)
                             checkpoints/<run_name>_{final,best}.pt (keep on Drive, NOT git)

JSON schema of a run
  {run_name, config{...TrainConfig...}, params, train_time_s, device,
   history{epoch, lr, train_loss, train_err, val_loss, val_err, test_err},
   final{train_err, val_err, test_loss, test_err, test_top5_err},
   best_val{epoch, val_err, test_err}, ckpt_final, ckpt_best}

Quick start (Colab)
  !pip -q install torch torchvision scikit-learn pandas matplotlib
  !python yusra_models_training.py --mode arch --depth 20
  !python yusra_models_training.py --mode overfit --kind resnet --depth 20
  !python yusra_models_training.py --mode grid --preset short --seeds 0
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import random
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- #
# Architecture: 6n+2 layer CIFAR networks, plain or residual
# --------------------------------------------------------------------------- #


class ShortcutA(nn.Module):
    """Option A of the paper: parameter-free. Subsample by `stride` and zero-pad channels."""

    def __init__(self, in_c: int, out_c: int, stride: int):
        super().__init__()
        self.stride = stride
        self.pad = out_c - in_c

    def forward(self, x):
        x = x[:, :, :: self.stride, :: self.stride]
        # F.pad order for 4D: (W_left, W_right, H_top, H_bottom, C_front, C_back)
        return F.pad(x, (0, 0, 0, 0, self.pad // 2, self.pad - self.pad // 2))


def make_shortcut(in_c: int, out_c: int, stride: int, kind: str) -> nn.Module:
    if stride == 1 and in_c == out_c:
        return nn.Identity()
    if kind == "A":
        return ShortcutA(in_c, out_c, stride)
    if kind == "B":  # 1x1 projection only where dimensions change
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False), nn.BatchNorm2d(out_c)
        )
    raise ValueError(f"shortcut must be 'A' or 'B', got {kind!r}")


class BasicBlock(nn.Module):
    """conv3x3-BN-ReLU-conv3x3-BN (+ shortcut if residual) -> ReLU."""

    def __init__(self, in_c, out_c, stride, residual=True, shortcut="A"):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.shortcut = make_shortcut(in_c, out_c, stride, shortcut) if residual else None

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.shortcut is not None:
            out = out + self.shortcut(x)
        return F.relu(out)


class CifarNet(nn.Module):
    """3x3 conv(16) -> 3 stages of n blocks (16, 32, 64 filters; 32x32, 16x16, 8x8) -> GAP -> FC.
    Depth = 6n + 2. residual=False gives the matching *plain* network (same layers, no shortcuts)."""

    def __init__(self, depth=20, num_classes=10, residual=True, shortcut="A"):
        super().__init__()
        assert (depth - 2) % 6 == 0, "depth must be 6n+2 (20, 32, 44, 56, 110, ...)"
        n = (depth - 2) // 6
        self.depth, self.residual, self.shortcut_kind = depth, residual, shortcut
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        layers, in_c = [], 16
        for stage, out_c in enumerate((16, 32, 64)):
            for b in range(n):
                stride = 2 if (stage > 0 and b == 0) else 1
                layers.append(BasicBlock(in_c, out_c, stride, residual, shortcut))
                in_c = out_c
        self.layers = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layers(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


def build_model(kind="resnet", depth=20, num_classes=10, shortcut="A") -> CifarNet:
    if kind not in ("plain", "resnet"):
        raise ValueError("kind must be 'plain' or 'resnet'")
    return CifarNet(depth, num_classes, residual=(kind == "resnet"), shortcut=shortcut)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def hand_param_count(depth=20, num_classes=10, residual=True, shortcut="A") -> int:
    """Pencil-and-paper parameter count (M1-2 'hand parameter count'). Must equal count_params().
    conv: in*out*3*3 (no bias) | BN: 2*channels (gamma, beta) | FC: 64*classes + classes."""
    n = (depth - 2) // 6
    total = 3 * 16 * 9 + 2 * 16  # stem conv + BN
    in_c = 16
    for out_c in (16, 32, 64):
        for b in range(n):
            ic = in_c if b == 0 else out_c
            total += ic * out_c * 9 + 2 * out_c  # conv a + BN
            total += out_c * out_c * 9 + 2 * out_c  # conv b + BN
            if residual and shortcut == "B" and b == 0 and ic != out_c:
                total += ic * out_c + 2 * out_c  # 1x1 projection + BN
        in_c = out_c
    total += 64 * num_classes + num_classes
    return total


def describe_architecture(model: nn.Module, input_size=(1, 3, 32, 32), print_table=True):
    """Layer-by-layer output shapes + parameter counts (for the M1-2 architecture slide)."""
    rows, hooks = [], []

    def hook(name):
        def _h(mod, inp, out):
            n_p = sum(p.numel() for p in mod.parameters(recurse=False))
            rows.append((name, mod.__class__.__name__, tuple(out.shape[1:]), n_p))

        return _h

    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear, nn.AdaptiveAvgPool2d)):
            hooks.append(mod.register_forward_hook(hook(name)))
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(*input_size))
    model.train(was_training)
    for h in hooks:
        h.remove()
    if print_table:
        print(f"{'layer':32s}{'type':20s}{'output (C,H,W)':20s}{'direct params':>14s}")
        for name, typ, shp, n_p in rows:
            print(f"{name:32s}{typ:20s}{str(shp):20s}{n_p:>14,d}")
        print(f"TOTAL trainable parameters (incl. BN): {count_params(model):,d}")
    return rows


def draw_architecture(depth=20, num_classes=10, residual=True, save_path="figures/architecture.png"):
    """Block diagram with tensor shapes for the slide (matplotlib only)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    n = (depth - 2) // 6
    boxes = [
        ("Input", "3x32x32"),
        ("conv3x3, 16\nBN, ReLU", "16x32x32"),
        (f"Stage 1\n{n} blocks, 16 ch", "16x32x32"),
        (f"Stage 2\n{n} blocks, 32 ch\n(first stride 2)", "32x16x16"),
        (f"Stage 3\n{n} blocks, 64 ch\n(first stride 2)", "64x8x8"),
        ("Global avg\npool", "64"),
        (f"FC {num_classes}", str(num_classes)),
    ]
    fig, ax = plt.subplots(figsize=(14, 3.2))
    ax.set_xlim(0, len(boxes) * 2)
    ax.set_ylim(-0.6, 2.2)
    ax.axis("off")
    for i, (label, shape) in enumerate(boxes):
        x = i * 2 + 0.1
        ax.add_patch(FancyBboxPatch((x, 0.3), 1.5, 1.2, boxstyle="round,pad=0.05",
                                    fc="#dbe7f5" if 0 < i < 5 else "#eeeeee", ec="#1f3b66"))
        ax.text(x + 0.75, 0.9, label, ha="center", va="center", fontsize=9)
        ax.text(x + 0.75, 0.05, shape, ha="center", va="center", fontsize=9, color="#7a1f1f")
        if i < len(boxes) - 1:
            ax.annotate("", xy=(x + 2.0, 0.9), xytext=(x + 1.6, 0.9),
                        arrowprops=dict(arrowstyle="->", color="#1f3b66"))
    if residual:
        ax.text(len(boxes), 1.95, "each block: out = ReLU(F(x) + shortcut(x))  [identity, or option A/B when shape changes]",
                ha="center", fontsize=9, color="#1f3b66")
    ax.set_title(f"{'ResNet' if residual else 'Plain'}-{depth} for CIFAR (6n+2, n={n})")
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return save_path


# --------------------------------------------------------------------------- #
# Config, presets, naming
# --------------------------------------------------------------------------- #

# Paper recipe: 64k iterations, lr 0.1 divided by 10 at 32k and 48k, bs 128, 45k/5k split
# -> ~182 epochs with drops at 50% and 75%. Colab usually cannot afford "paper" for every run;
# "short" keeps the same shape of schedule. ALWAYS state the preset in the report.
PRESETS = {"paper": 182, "short": 60, "quick": 3}


@dataclass
class TrainConfig:
    dataset: str = "cifar10"
    kind: str = "resnet"  # "plain" | "resnet"
    depth: int = 20
    shortcut: str = "A"  # only used when kind == "resnet"
    augment: str = "paper"  # see Zafeer's AUGMENTATIONS
    seed: int = 0
    epochs: int = 60
    batch_size: int = 128
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 1e-4
    lr_milestones: tuple = (0.5, 0.75)  # fractions of total epochs (paper: 32k, 48k of 64k)
    warmup_epochs: int = 0  # paper: lr 0.01 warm-up for ResNet-110 only -> set 1 for depth 110
    amp: bool = True
    num_workers: int = 2
    out_dir: str = "results"
    ckpt_dir: str = "checkpoints"
    tag: str = ""  # optional free-text suffix for one-off experiments


def cfg_from_preset(preset="short", **overrides) -> TrainConfig:
    cfg = TrainConfig(epochs=PRESETS[preset])
    for k, v in overrides.items():
        setattr(cfg, k, v)
    if cfg.depth >= 110 and cfg.warmup_epochs == 0:
        cfg.warmup_epochs = 1
    return cfg


def make_run_name(cfg: TrainConfig) -> str:
    parts = [cfg.dataset, f"{cfg.kind}{cfg.depth}"]
    if cfg.kind == "resnet":
        parts.append(f"sc{cfg.shortcut}")
    parts += [f"aug-{cfg.augment}", f"e{cfg.epochs}", f"s{cfg.seed}"]
    if cfg.tag:
        parts.append(cfg.tag)
    return "_".join(parts)


def result_path(cfg: TrainConfig) -> str:
    return os.path.join(cfg.out_dir, cfg.dataset, make_run_name(cfg) + ".json")


# --------------------------------------------------------------------------- #
# Train / evaluate
# --------------------------------------------------------------------------- #


@torch.no_grad()
def evaluate(model, loader, device):
    """Returns (loss, top-1 error %, top-5 error %)."""
    model.eval()
    tot_loss, wrong1, wrong5, n = 0.0, 0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        out = model(x)
        tot_loss += F.cross_entropy(out, y, reduction="sum").item()
        k = min(5, out.shape[1])
        top = out.topk(k, dim=1).indices
        wrong1 += (top[:, 0] != y).sum().item()
        wrong5 += (~(top == y[:, None]).any(dim=1)).sum().item()
        n += y.numel()
    return tot_loss / n, 100.0 * wrong1 / n, 100.0 * wrong5 / n


def lr_at(cfg: TrainConfig, epoch: int) -> float:
    if epoch < cfg.warmup_epochs:
        return cfg.lr * 0.1
    drops = sum(epoch >= int(f * cfg.epochs) for f in cfg.lr_milestones)
    return cfg.lr * (0.1 ** drops)


def save_checkpoint(model, cfg: TrainConfig, num_classes: int, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"model_state": model.state_dict(), "config": asdict(cfg),
                "num_classes": num_classes}, path)


def load_checkpoint(path: str, device="cpu"):
    """Rebuild the model from a checkpoint. Returns (model_in_eval_mode, config_dict)."""
    ck = torch.load(path, map_location=device)
    c = ck["config"]
    model = build_model(c["kind"], c["depth"], ck["num_classes"], c["shortcut"])
    model.load_state_dict(ck["model_state"])
    return model.to(device).eval(), c


def train_model(cfg: TrainConfig, loaders=None, device=None, verbose=True) -> dict:
    """Train one run end-to-end, write JSON + checkpoints, return the result dict.
    `loaders` = (train, val, test, meta) from Zafeer's get_loaders; built automatically if None."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(cfg.seed)
    if loaders is None:
        from zafeer_data_ablations import get_loaders  # lazy import: avoids circular import

        loaders = get_loaders(cfg.dataset, cfg.batch_size, cfg.seed, cfg.augment, cfg.num_workers)
    train_loader, val_loader, test_loader, meta = loaders
    model = build_model(cfg.kind, cfg.depth, meta["num_classes"], cfg.shortcut).to(device)
    n_params = count_params(model)
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum,
                          weight_decay=cfg.weight_decay)
    use_amp = cfg.amp and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    name = make_run_name(cfg)
    hist = {k: [] for k in ("epoch", "lr", "train_loss", "train_err", "val_loss", "val_err", "test_err")}
    best = {"epoch": -1, "val_err": 1e9, "test_err": None}
    best_state = None
    t0 = time.time()

    for epoch in range(cfg.epochs):
        lr = lr_at(cfg, epoch)
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        run_loss, wrong, seen = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda" if use_amp else "cpu", dtype=torch.float16,
                                enabled=use_amp):
                out = model(x)
                loss = F.cross_entropy(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run_loss += loss.item() * y.numel()
            wrong += (out.argmax(1) != y).sum().item()
            seen += y.numel()
        v_loss, v_err, _ = evaluate(model, val_loader, device)
        _, t_err, _ = evaluate(model, test_loader, device)
        for k, v in zip(hist, (epoch + 1, lr, run_loss / seen, 100.0 * wrong / seen, v_loss, v_err, t_err)):
            hist[k].append(v)
        if v_err < best["val_err"]:
            best = {"epoch": epoch + 1, "val_err": v_err, "test_err": t_err}
            best_state = copy.deepcopy(model.state_dict())
        if verbose:
            print(f"[{name}] ep {epoch + 1:3d}/{cfg.epochs} lr {lr:.4f} "
                  f"train_err {hist['train_err'][-1]:5.2f} val_err {v_err:5.2f} test_err {t_err:5.2f}")

    t_loss, t_err, t_top5 = evaluate(model, test_loader, device)
    ckpt_final = os.path.join(cfg.ckpt_dir, name + "_final.pt")
    ckpt_best = os.path.join(cfg.ckpt_dir, name + "_best.pt")
    save_checkpoint(model, cfg, meta["num_classes"], ckpt_final)
    if best_state is not None:
        model.load_state_dict(best_state)
        save_checkpoint(model, cfg, meta["num_classes"], ckpt_best)
    result = {
        "run_name": name,
        "config": asdict(cfg),
        "params": n_params,
        "train_time_s": round(time.time() - t0, 1),
        "device": device,
        "history": hist,
        "final": {"train_err": hist["train_err"][-1], "val_err": hist["val_err"][-1],
                  "test_loss": t_loss, "test_err": t_err, "test_top5_err": t_top5},
        "best_val": best,
        "ckpt_final": ckpt_final,
        "ckpt_best": ckpt_best,
    }
    path = result_path(cfg)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(result, f)
    if verbose:
        print(f"[{name}] DONE  test_err {t_err:.2f}%  params {n_params:,}  time {result['train_time_s']}s -> {path}")
    return result


# --------------------------------------------------------------------------- #
# Reading results back (used by Zafeer's ablation table and Faizan's evaluation)
# --------------------------------------------------------------------------- #


def load_run(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def load_results(results_dir="results"):
    """All run JSONs flattened into a pandas DataFrame (one row per run)."""
    import pandas as pd

    rows = []
    for p in sorted(glob.glob(os.path.join(results_dir, "**", "*.json"), recursive=True)):
        try:
            r = load_run(p)
        except json.JSONDecodeError:
            continue
        if "config" not in r or "final" not in r:
            continue
        row = dict(r["config"])
        row.update({f"final_{k}": v for k, v in r["final"].items()})
        row.update({"best_val_epoch": r["best_val"]["epoch"], "best_val_err": r["best_val"]["val_err"],
                    "best_val_test_err": r["best_val"]["test_err"], "params": r["params"],
                    "train_time_s": r["train_time_s"], "run_name": r["run_name"], "json_path": p})
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# M1-2 checks and M3 grid
# --------------------------------------------------------------------------- #


def overfit_one_batch(kind="resnet", depth=20, dataset="cifar10", batch=64, steps=300,
                      lr=0.05, device=None, seed=0):
    """Sanity test: a correct model + loop must drive loss to ~0 and accuracy to 100% on ONE batch."""
    from zafeer_data_ablations import get_loaders

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    train_loader, _, _, meta = get_loaders(dataset, batch_size=batch, seed=seed, augment="none", num_workers=0)
    x, y = next(iter(train_loader))
    x, y = x.to(device), y.to(device)
    model = build_model(kind, depth, meta["num_classes"]).to(device).train()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    for step in range(1, steps + 1):
        out = model(x)
        loss = F.cross_entropy(out, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0 or step == 1:
            acc = (out.argmax(1) == y).float().mean().item() * 100
            print(f"step {step:4d}  loss {loss.item():.4f}  acc {acc:5.1f}%")
    with torch.no_grad():
        out = model(x)
        final_loss = F.cross_entropy(out, y).item()
        final_acc = (out.argmax(1) == y).float().mean().item() * 100
    passed = final_loss < 0.05 and final_acc >= 99.0
    print(f"overfit-one-batch {'PASSED' if passed else 'FAILED'}: loss {final_loss:.4f}, acc {final_acc:.1f}%")
    return {"passed": passed, "loss": final_loss, "acc": final_acc}


def run_cifar10_grid(preset="short", depths=(20, 32, 44, 56), kinds=("plain", "resnet"),
                     seeds=(0,), out_dir="results", ckpt_dir="checkpoints", skip_existing=True):
    """M3: plain + residual nets at each depth on CIFAR-10 (Q1 + Q2). Resume-safe for Colab."""
    results = []
    for seed in seeds:
        for depth in depths:
            for kind in kinds:
                cfg = cfg_from_preset(preset, dataset="cifar10", kind=kind, depth=depth, seed=seed,
                                      out_dir=out_dir, ckpt_dir=ckpt_dir)
                if skip_existing and os.path.exists(result_path(cfg)):
                    print(f"skip (exists): {make_run_name(cfg)}")
                    continue
                results.append(train_model(cfg))
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["arch", "overfit", "baseline", "train", "grid"], default="arch")
    ap.add_argument("--kind", default="resnet", choices=["plain", "resnet"])
    ap.add_argument("--depth", type=int, default=20)
    ap.add_argument("--shortcut", default="A", choices=["A", "B"])
    ap.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100"])
    ap.add_argument("--preset", default="short", choices=list(PRESETS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--depths", type=int, nargs="+", default=[20, 32, 44, 56])
    a = ap.parse_args()
    nc = 10 if a.dataset == "cifar10" else 100

    if a.mode == "arch":
        for kind in ("plain", "resnet"):
            m = build_model(kind, a.depth, nc, a.shortcut)
            hand = hand_param_count(a.depth, nc, kind == "resnet", a.shortcut)
            assert hand == count_params(m), (hand, count_params(m))
            print(f"\n=== {kind}-{a.depth}: hand count {hand:,} == code count {count_params(m):,} ===")
            describe_architecture(m)
            print("saved", draw_architecture(a.depth, nc, kind == "resnet", f"figures/arch_{kind}{a.depth}.png"))
    elif a.mode == "overfit":
        overfit_one_batch(a.kind, a.depth, a.dataset)
    elif a.mode == "baseline":  # baseline curves for M1-2: plain-20, short run
        train_model(cfg_from_preset("short", dataset=a.dataset, kind="plain", depth=20, epochs=15, tag="baseline"))
    elif a.mode == "train":
        train_model(cfg_from_preset(a.preset, dataset=a.dataset, kind=a.kind, depth=a.depth,
                                    shortcut=a.shortcut, seed=a.seeds[0]))
    elif a.mode == "grid":
        run_cifar10_grid(a.preset, tuple(a.depths), seeds=tuple(a.seeds))


if __name__ == "__main__":
    main()
