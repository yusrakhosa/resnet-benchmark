"""Single source of truth for every experiment in the project (used by notebooks AND the tables script).
Owner: Yusra Khosa (team lead / integration).

Compute budget (Colab T4, AMP + GPU data loader, approx.):
    ResNet-20 ~15 s/epoch, ResNet-56 ~35 s/epoch  ->  50 epochs of ResNet-20/32/44/56 ~ 1.5-2 h total.
The paper trains 182 epochs (64k iterations). Set epochs=182 to match it exactly if you have time.
"""
from .train import Config

CIFAR10_EPOCHS = 50     # reproduction (Yusra)
CIFAR100_EPOCHS = 40    # new dataset + ablations (Zafeer)
BASELINE_EPOCHS = 15    # M2 baseline curves (Zafeer)
DEPTHS = (20, 32, 44, 56)


def reproduction(epochs=CIFAR10_EPOCHS, seeds=(0,), depths=DEPTHS):
    """Q1: ResNet-20/32/44/56 on CIFAR-10 with the paper's recipe."""
    return [(f"ResNet-{d} (seed {s})", Config("cifar10", "resnet", d, epochs=epochs, seed=s))
            for d in depths for s in seeds]


def plain_vs_residual(dataset="cifar10", epochs=CIFAR10_EPOCHS, seeds=(0,), depths=(20, 56)):
    """Q2: degradation - plain and residual nets of equal depth."""
    return [(f"{a}-{d} (seed {s})", Config(dataset, a, d, epochs=epochs, seed=s))
            for a in ("plain", "resnet") for d in depths for s in seeds]


def cifar100_main(epochs=CIFAR100_EPOCHS, seeds=(0,), depths=DEPTHS, plain_depths=(20, 56)):
    """Q3a: same architectures + recipe on CIFAR-100."""
    return ([(f"ResNet-{d}", Config("cifar100", "resnet", d, epochs=epochs, seed=s)) for d in depths for s in seeds]
            + [(f"Plain-{d}", Config("cifar100", "plain", d, epochs=epochs, seed=s))
               for d in plain_depths for s in seeds])


def ablations(epochs=CIFAR100_EPOCHS, seeds=(0,), include_110=False):
    """Q3b: change ONE factor at a time from the baseline (CIFAR-100, ResNet-20, shortcut A, augmentation on)."""
    rows = []
    for s in seeds:
        rows += [("baseline: ResNet-20, shortcut A, aug", Config("cifar100", "resnet", 20, "A", True, epochs, seed=s)),
                 ("shortcut B (1x1 projection)", Config("cifar100", "resnet", 20, "B", True, epochs, seed=s)),
                 ("no data augmentation", Config("cifar100", "resnet", 20, "A", False, epochs, seed=s)),
                 ("no shortcuts (plain-20)", Config("cifar100", "plain", 20, "A", True, epochs, seed=s)),
                 ("deeper: ResNet-56", Config("cifar100", "resnet", 56, "A", True, epochs, seed=s))]
        if include_110:
            rows.append(("deeper: ResNet-110", Config("cifar100", "resnet", 110, "A", True, epochs, seed=s,
                                                      warmup_epochs=1)))
    return rows


def run_all(experiments, overwrite=False):
    from .train import train_run
    out = []
    for label, cfg in experiments:
        print(f"\n=== {label} ===")
        out.append(train_run(cfg, overwrite=overwrite))
    return out
