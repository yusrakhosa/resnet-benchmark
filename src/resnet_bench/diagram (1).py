{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": 9,
   "id": "fd736e3e-58e7-4bd8-9bf3-53d81705de38",
   "metadata": {},
   "outputs": [],
   "source": [
    "import sys\n",
    "\n",
    "sys.path.insert(\n",
    "    0,\n",
    "    r\"C:\\Users\\PC\\Downloads\\resnet-benchmark_yusra\\resnet-benchmark\\src\"\n",
    ")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "1b92610f-00c1-4ed6-8ad8-a954ff83a2d0",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": 10,
   "id": "9dceb935-76a4-4545-abff-738e96634b44",
   "metadata": {},
   "outputs": [],
   "source": [
    "\"\"\"Architecture diagram with tensor shapes for the CIFAR plain/residual nets. Owner: Yusra Khosa.\"\"\"\n",
    "import matplotlib.pyplot as plt\n",
    "from matplotlib.patches import FancyArrowPatch, FancyBboxPatch\n",
    "\n",
    "from resnet_bench.models import hand_param_count\n",
    "from resnet_bench.utils import FIG_DIR\n",
    "\n",
    "\n",
    "def draw_architecture(depth=20, num_classes=10, residual=True, save=\"architecture_resnet20.png\"):\n",
    "    n = (depth - 2) // 6\n",
    "    boxes = [(\"input image\", \"3 x 32 x 32\", \"#eeeeee\", 0),\n",
    "             (\"conv 3x3, 16  + BN + ReLU\", \"16 x 32 x 32\", \"#cfe2f3\", 9 * 3 * 16 + 32)]\n",
    "    in_ch = 16\n",
    "    for s, (w, hw) in enumerate(((16, 32), (32, 16), (64, 8))):\n",
    "        stride = \"stride 2 (first block)\" if s else \"stride 1\"\n",
    "        p = 0\n",
    "        for j in range(n):\n",
    "            p += 9 * in_ch * w + 9 * w * w + 4 * w\n",
    "            in_ch = w\n",
    "        boxes.append((f\"stage {s + 1}: {n} x [conv3x3,{w} -> conv3x3,{w}]  ({stride})\",\n",
    "                      f\"{w} x {hw} x {hw}\", [\"#d9ead3\", \"#fff2cc\", \"#f4cccc\"][s], p))\n",
    "    boxes += [(\"global average pool\", \"64 x 1 x 1\", \"#eeeeee\", 0),\n",
    "              (f\"fully connected 64 -> {num_classes} + softmax\", f\"{num_classes}\", \"#d9d2e9\",\n",
    "               64 * num_classes + num_classes)]\n",
    "    fig, ax = plt.subplots(figsize=(9, 1.05 * len(boxes) + 1))\n",
    "    ax.set_xlim(0, 10)\n",
    "    ax.set_ylim(-0.5, len(boxes) * 1.2 + 0.3)\n",
    "    ax.axis(\"off\")\n",
    "    for i, (txt, shape, col, p) in enumerate(boxes):\n",
    "        y = (len(boxes) - 1 - i) * 1.2\n",
    "        ax.add_patch(FancyBboxPatch((0.5, y), 6.2, 0.8, boxstyle=\"round,pad=0.05\", fc=col, ec=\"k\"))\n",
    "        ax.text(3.6, y + 0.4, txt, ha=\"center\", va=\"center\", fontsize=9)\n",
    "        ax.text(7.0, y + 0.55, f\"out: {shape}\", va=\"center\", fontsize=9, family=\"monospace\")\n",
    "        if p:\n",
    "            ax.text(7.0, y + 0.2, f\"{p:,} params\", va=\"center\", fontsize=8, color=\"#444\")\n",
    "        if i < len(boxes) - 1:\n",
    "            ax.add_patch(FancyArrowPatch((3.6, y), (3.6, y - 0.4), arrowstyle=\"-|>\", mutation_scale=12))\n",
    "    kind = \"ResNet\" if residual else \"Plain\"\n",
    "    total = hand_param_count(depth, num_classes, \"A\", residual)\n",
    "    note = (\"each block: out = ReLU(F(x) + shortcut(x)); shortcut = identity, or option A zero-pad when shape changes\"\n",
    "            if residual else \"plain net: same layers, NO shortcut connections\")\n",
    "    ax.set_title(f\"{kind}-{depth} for CIFAR ({6 * n} conv layers in stages + first conv + fc = {depth} layers)\"\n",
    "                 f\"\\nTotal parameters (hand count) = {total:,}\\n{note}\", fontsize=9)\n",
    "    if save:\n",
    "        fig.savefig(FIG_DIR / save, dpi=150, bbox_inches=\"tight\")\n",
    "        print(\"saved\", FIG_DIR / save)\n",
    "    return fig"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3 (ipykernel)",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.14.3"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
