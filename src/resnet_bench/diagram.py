"""Architecture diagram with tensor shapes for the CIFAR plain/residual nets. Owner: Yusra Khosa."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from .models import hand_param_count
from .utils import FIG_DIR


def draw_architecture(depth=20, num_classes=10, residual=True, save="architecture_resnet20.png"):
    n = (depth - 2) // 6
    boxes = [("input image", "3 x 32 x 32", "#eeeeee", 0),
             ("conv 3x3, 16  + BN + ReLU", "16 x 32 x 32", "#cfe2f3", 9 * 3 * 16 + 32)]
    in_ch = 16
    for s, (w, hw) in enumerate(((16, 32), (32, 16), (64, 8))):
        stride = "stride 2 (first block)" if s else "stride 1"
        p = 0
        for j in range(n):
            p += 9 * in_ch * w + 9 * w * w + 4 * w
            in_ch = w
        boxes.append((f"stage {s + 1}: {n} x [conv3x3,{w} -> conv3x3,{w}]  ({stride})",
                      f"{w} x {hw} x {hw}", ["#d9ead3", "#fff2cc", "#f4cccc"][s], p))
    boxes += [("global average pool", "64 x 1 x 1", "#eeeeee", 0),
              (f"fully connected 64 -> {num_classes} + softmax", f"{num_classes}", "#d9d2e9",
               64 * num_classes + num_classes)]
    fig, ax = plt.subplots(figsize=(9, 1.05 * len(boxes) + 1))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.5, len(boxes) * 1.2 + 0.3)
    ax.axis("off")
    for i, (txt, shape, col, p) in enumerate(boxes):
        y = (len(boxes) - 1 - i) * 1.2
        ax.add_patch(FancyBboxPatch((0.5, y), 6.2, 0.8, boxstyle="round,pad=0.05", fc=col, ec="k"))
        ax.text(3.6, y + 0.4, txt, ha="center", va="center", fontsize=9)
        ax.text(7.0, y + 0.55, f"out: {shape}", va="center", fontsize=9, family="monospace")
        if p:
            ax.text(7.0, y + 0.2, f"{p:,} params", va="center", fontsize=8, color="#444")
        if i < len(boxes) - 1:
            ax.add_patch(FancyArrowPatch((3.6, y), (3.6, y - 0.4), arrowstyle="-|>", mutation_scale=12))
    kind = "ResNet" if residual else "Plain"
    total = hand_param_count(depth, num_classes, "A", residual)
    note = ("each block: out = ReLU(F(x) + shortcut(x)); shortcut = identity, or option A zero-pad when shape changes"
            if residual else "plain net: same layers, NO shortcut connections")
    ax.set_title(f"{kind}-{depth} for CIFAR ({6 * n} conv layers in stages + first conv + fc = {depth} layers)"
                 f"\nTotal parameters (hand count) = {total:,}\n{note}", fontsize=9)
    if save:
        fig.savefig(FIG_DIR / save, dpi=150, bbox_inches="tight")
        print("saved", FIG_DIR / save)
    return fig
