"""CIFAR plain and residual networks from He et al. (2016), Sec. 4.2.

Architecture (depth = 6n + 2):
    conv3x3(16) -> [stage1: 2n layers, 16 ch, 32x32] -> [stage2: 2n layers, 32 ch, 16x16]
    -> [stage3: 2n layers, 64 ch, 8x8] -> global avg pool -> fc(num_classes)
Downsampling is done by stride-2 convs at the first block of stage 2 and 3.

Shortcut options (paper Sec. 3.3):
    'A' identity; when shape changes: subsample + zero-pad channels (no extra params) <- paper's CIFAR choice
    'B' identity; when shape changes: 1x1 projection conv + BN
Plain network = same layers with the shortcut removed.
Owner: Yusra Khosa.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

STAGE_WIDTHS = (16, 32, 64)


class PadShortcut(nn.Module):
    """Option A: take every 2nd pixel and zero-pad the new channels (parameter-free)."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pad = out_ch - in_ch

    def forward(self, x):
        x = x[:, :, ::2, ::2]
        return F.pad(x, (0, 0, 0, 0, self.pad // 2, self.pad - self.pad // 2))


class BasicBlock(nn.Module):
    """Two 3x3 conv-BN layers. residual=True adds the shortcut before the final ReLU."""

    def __init__(self, in_ch, out_ch, stride=1, residual=True, shortcut="A"):
        super().__init__()
        self.residual = residual
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = nn.Identity()
        if residual and (stride != 1 or in_ch != out_ch):
            if shortcut == "A":
                self.shortcut = PadShortcut(in_ch, out_ch)
            elif shortcut == "B":
                self.shortcut = nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, 1, stride, bias=False), nn.BatchNorm2d(out_ch))
            else:
                raise ValueError("shortcut must be 'A' or 'B'")

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.residual:
            out = out + self.shortcut(x)
        return F.relu(out)


class CifarNet(nn.Module):
    def __init__(self, depth=20, num_classes=10, residual=True, shortcut="A"):
        super().__init__()
        assert (depth - 2) % 6 == 0, "depth must be 6n+2 (20, 32, 44, 56, 110, ...)"
        self.depth, self.n = depth, (depth - 2) // 6
        self.residual, self.shortcut_type = residual, shortcut
        self.conv1 = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        layers, in_ch = [], 16
        for i, w in enumerate(STAGE_WIDTHS):
            blocks = []
            for j in range(self.n):
                stride = 2 if (i > 0 and j == 0) else 1
                blocks.append(BasicBlock(in_ch, w, stride, residual, shortcut))
                in_ch = w
            layers.append(nn.Sequential(*blocks))
        self.stage1, self.stage2, self.stage3 = layers
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, num_classes)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out" if isinstance(m, nn.Conv2d) else "fan_in",
                                        nonlinearity="relu")
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def features(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.stage3(self.stage2(self.stage1(x)))
        return torch.flatten(self.pool(x), 1)

    def forward(self, x):
        return self.fc(self.features(x))


def build_model(arch="resnet", depth=20, num_classes=10, shortcut="A") -> CifarNet:
    """arch: 'resnet' or 'plain'."""
    assert arch in ("resnet", "plain")
    return CifarNet(depth, num_classes, residual=(arch == "resnet"), shortcut=shortcut)


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def hand_param_count(depth=20, num_classes=10, shortcut="A", residual=True, verbose=False) -> int:
    """Closed-form parameter count, written out by hand (no PyTorch).
    conv kxk (no bias): k*k*C_in*C_out   |   BatchNorm: 2*C (gamma, beta)   |   FC: 64*K + K
    """
    n = (depth - 2) // 6
    rows = [("conv1 3x3, 3->16", 9 * 3 * 16), ("bn1", 2 * 16)]
    in_ch = 16
    for i, w in enumerate(STAGE_WIDTHS):
        stage_total = 0
        for j in range(n):
            p = 9 * in_ch * w + 2 * w + 9 * w * w + 2 * w
            if residual and shortcut == "B" and in_ch != w:
                p += in_ch * w + 2 * w  # 1x1 projection + BN
            stage_total += p
            in_ch = w
        rows.append((f"stage{i + 1}: {n} blocks x 2 conv3x3, {w} ch", stage_total))
    rows.append((f"fc 64->{num_classes}", 64 * num_classes + num_classes))
    total = sum(r[1] for r in rows)
    if verbose:
        for name, p in rows:
            print(f"{name:<38}{p:>10,}")
        print(f"{'TOTAL':<38}{total:>10,}")
    return total


def trace_shapes(model, input_size=(1, 3, 32, 32)):
    """Return [(layer_name, output_shape, n_params)] for every conv/bn/pool/fc/block via forward hooks."""
    rows, hooks = [], []
    keep = (nn.Conv2d, nn.Linear, nn.AdaptiveAvgPool2d, BasicBlock)
    for name, m in model.named_modules():
        if isinstance(m, keep):
            def hook(mod, inp, out, name=name):
                rows.append((name, tuple(out.shape), sum(p.numel() for p in mod.parameters(recurse=False))))
            hooks.append(m.register_forward_hook(hook))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(input_size))
    for h in hooks:
        h.remove()
    return rows


PAPER_PARAMS = {20: 0.27e6, 32: 0.46e6, 44: 0.66e6, 56: 0.85e6, 110: 1.7e6}  # Table 6
