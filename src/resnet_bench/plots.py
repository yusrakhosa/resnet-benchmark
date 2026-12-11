"""Figures: learning curves (paper Fig. 6 style), ours-vs-paper bars, depth trends, confusion matrices,
image grids. All functions save to results/figures/ when `save` is given. Owner: Faizan Bukhari."""
import matplotlib.pyplot as plt
import numpy as np
import torch

from .data import denormalize
from .evaluate import load_history
from .paper import CIFAR10_TEST_ERR
from .utils import FIG_DIR


def _save(fig, save):
    if save:
        fig.savefig(FIG_DIR / save, dpi=150, bbox_inches="tight")
        print("saved", FIG_DIR / save)


def plot_curves(run_names, labels=None, title="", save=None, show_val=False, ylim=None):
    """Paper style: dashed = training error, solid = test error, one colour per run."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for i, rn in enumerate(run_names):
        h = load_history(rn)
        lab = labels[i] if labels else rn
        c = colors[i % 10]
        ax.plot(h.epoch, h.train_err, "--", color=c, lw=1, alpha=0.8)
        ax.plot(h.epoch, h.test_err, "-", color=c, lw=2, label=lab)
        if show_val and "val_err" in h:
            ax.plot(h.epoch, h.val_err, ":", color=c, lw=1)
    ax.set_xlabel("epoch")
    ax.set_ylabel("error (%)")
    ax.set_title(title + "\n(dashed: training error, bold: test error)")
    ax.set_ylim(*(ylim or (0, 40)))
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, save)
    return fig


def plot_vs_paper(df, save=None):
    """df: rows of CIFAR-10 ResNet runs with columns depth, test_top1_err (several seeds allowed)."""
    g = df.groupby("depth")["test_top1_err"].agg(["mean", "std", "min"]).reset_index()
    x = np.arange(len(g))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - 0.2, g["mean"], 0.4, yerr=g["std"].fillna(0), capsize=4, label="ours (mean ± std)")
    ax.bar(x + 0.2, [CIFAR10_TEST_ERR.get(d, np.nan) for d in g.depth], 0.4, label="paper (Table 6)")
    for xi, m in zip(x, g["mean"]):
        ax.text(xi - 0.2, m + 0.15, f"{m:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x, [f"ResNet-{d}" for d in g.depth])
    ax.set_ylabel("CIFAR-10 test error (%)")
    ax.set_title("Reproduction: our test error vs the paper")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    _save(fig, save)
    return fig


def plot_depth_trend(df, metric="test_top1_err", title="", save=None):
    """Error vs depth for plain and residual nets (degradation plot)."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for arch, mk in (("plain", "s--"), ("resnet", "o-")):
        d = df[df.arch == arch].groupby("depth")[metric].mean()
        if len(d):
            ax.plot(d.index, d.values, mk, label=arch, lw=2)
    ax.set_xlabel("depth (layers)")
    ax.set_ylabel(metric.replace("_", " ") + " (%)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, save)
    return fig


def plot_confusion(cm, classes, normalize=True, save=None, title="Confusion matrix"):
    k = len(classes)
    m = cm / np.maximum(cm.sum(1, keepdims=True), 1) if normalize else cm
    fig, ax = plt.subplots(figsize=(7, 6) if k <= 10 else (14, 12))
    im = ax.imshow(m, cmap="Blues")
    if k <= 10:
        ax.set_xticks(range(k), classes, rotation=45, ha="right")
        ax.set_yticks(range(k), classes)
        for i in range(k):
            for j in range(k):
                ax.text(j, i, f"{m[i, j]:.2f}" if normalize else int(m[i, j]), ha="center", va="center",
                        fontsize=7, color="white" if m[i, j] > m.max() / 2 else "black")
    else:
        ax.set_xlabel("predicted class index")
        ax.set_ylabel("true class index")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    _save(fig, save)
    return fig


def show_images(images, titles, dataset, ncols=8, save=None, suptitle=""):
    """images: normalised tensor [N,3,32,32] (or uint8 HWC numpy)."""
    n = len(images)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.6, nrows * 1.9))
    axes = np.array(axes).reshape(-1)
    for ax in axes:
        ax.axis("off")
    for i in range(n):
        im = images[i]
        if isinstance(im, torch.Tensor):
            im = denormalize(im.cpu().float(), dataset).permute(1, 2, 0).numpy()
        axes[i].imshow(im)
        axes[i].set_title(titles[i], fontsize=7)
    fig.suptitle(suptitle)
    fig.tight_layout()
    _save(fig, save)
    return fig


def plot_class_distribution(counts, classes, title="", save=None):
    fig, ax = plt.subplots(figsize=(10 if len(classes) <= 10 else 16, 3.5))
    ax.bar(range(len(counts)), counts)
    if len(classes) <= 10:
        ax.set_xticks(range(len(classes)), classes, rotation=30)
    else:
        ax.set_xlabel("class index")
    ax.set_ylabel("# images")
    ax.set_title(title)
    _save(fig, save)
    return fig
