"""Command-line training, e.g.
    python scripts/train.py --dataset cifar10 --arch resnet --depth 56 --epochs 50 --seed 0
    python scripts/train.py --dataset cifar100 --arch plain --depth 20 --shortcut A --no-augment
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from resnet_bench.train import Config, train_run  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dataset", default="cifar10")
p.add_argument("--arch", default="resnet", choices=["resnet", "plain"])
p.add_argument("--depth", type=int, default=20)
p.add_argument("--shortcut", default="A", choices=["A", "B"])
p.add_argument("--epochs", type=int, default=50)
p.add_argument("--seed", type=int, nargs="+", default=[0])
p.add_argument("--no-augment", action="store_true")
p.add_argument("--warmup-epochs", type=float, default=0.0)
p.add_argument("--val-size", type=int, default=5000)
p.add_argument("--train-subset", type=int, default=None)
p.add_argument("--overwrite", action="store_true")
a = p.parse_args()
for s in a.seed:
    train_run(Config(dataset=a.dataset, arch=a.arch, depth=a.depth, shortcut=a.shortcut, epochs=a.epochs,
                     seed=s, augment=not a.no_augment, warmup_epochs=a.warmup_epochs, val_size=a.val_size,
                     train_subset=a.train_subset), overwrite=a.overwrite)
