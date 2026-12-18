"""1-minute end-to-end test of the code on tiny random data (no download, CPU is fine).
    python scripts/smoke_test.py
Checks: model shapes + parameter counts, both data loaders, overfit-one-batch, a short training run,
evaluation metrics, checkpoint reload. Writes only to /tmp. Owner: Muhammad Zafeer."""
import os
import sys
import tempfile
from pathlib import Path

os.environ["RB_SMOKE"] = "1"
os.environ["RB_OUTPUT_ROOT"] = tempfile.mkdtemp(prefix="rb_smoke_")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402
from resnet_bench.data import check_batch, get_loaders, get_torch_loaders  # noqa: E402
from resnet_bench.models import build_model, count_params, hand_param_count  # noqa: E402
from resnet_bench.train import Config, load_trained, overfit_one_batch, train_run  # noqa: E402

for d in (20, 32, 44, 56, 110):
    assert count_params(build_model("resnet", d)) == hand_param_count(d)
print("✔ parameter counts")
for ds in ("cifar10", "cifar100"):
    L, T = get_loaders(ds, 64), get_torch_loaders(ds, 64, num_workers=0)
    for split in ("train", "val", "test"):
        check_batch(*next(iter(L[split])), L["num_classes"], 64)
        check_batch(*next(iter(T[split])), T["num_classes"], 64)
print("✔ data loaders")
x, y = next(iter(get_loaders("cifar10", 32, augment=False)["train"]))
log = overfit_one_batch(build_model("resnet", 20), x, y, steps=150, lr=0.05, log_every=50)
assert log[-1][2] == 100.0, "overfit-one-batch failed"
print("✔ overfit one batch")
cfg = Config("cifar100", "resnet", 20, epochs=2)
s = train_run(cfg)
m = load_trained(cfg)
assert m(torch.zeros(2, 3, 32, 32, device=next(m.parameters()).device)).shape == (2, 100)
print("✔ training + checkpoint reload:", {k: round(v, 2) for k, v in s["test"].items()})
print("\nALL SMOKE TESTS PASSED (outputs in", os.environ["RB_OUTPUT_ROOT"], ")")
