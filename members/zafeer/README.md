# Muhammad Zafeer — Data & pipeline lead: data, CIFAR-100, ablations
**Run in this order** (Colab, T4 GPU, Runtime ▸ Run all). Upload `resnet-benchmark_zafeer.zip` to My Drive first.

| Notebook | Milestone | Time | Show in the lab |
|---|---|---|---|
| `Z0_M0_data_loading.ipynb` | M0 | 3 min | Data loading in Colab: sizes, class balance, sample images, statistics, quality checks, split |
| `Z1_M2_dataloader_overfit_baseline.ipynb` | M1-2 | 15 min | DataLoader shape-check table, overfit-one-batch plot (100 %), baseline curves |
| `Z2_M4_cifar100.ipynb` | M4 | ~1 h 45 | Models running on CIFAR-100: top-1/top-5/macro-F1 table, curves |
| `Z3_M4_ablation_study.ipynb` | M4 | ~20 min (after Z2) | Ablation table + Δ-error chart |

**Start `Z2` as soon as `Z0`/`Z1` are done.** Push after each notebook (last cell, `PUSH = True`).
Quick code check without a GPU: `python scripts/smoke_test.py`.
Files you own: `src/resnet_bench/data.py`, `scripts/smoke_test.py`.
