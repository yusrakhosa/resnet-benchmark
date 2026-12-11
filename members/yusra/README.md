# Yusra Khosa — Team lead: models, CIFAR-10 training, integration
**Run in this order** (Colab, T4 GPU, Runtime ▸ Run all). Upload `resnet-benchmark_yusra.zip` to My Drive first.

| Notebook | Milestone | Time | Show in the lab |
|---|---|---|---|
| `Y1_M1_architecture_walkthrough.ipynb` | M1-2 | 1 min | Architecture diagram with shapes, layer-shape table, hand parameter count = PyTorch = paper |
| `Y2_M3_cifar10_reproduction.ipynb` | M3 | ~1.5 h | Table: our ResNet-20/32/44/56 error beside the paper's; bar chart; curves |
| `Y3_M3_plain_vs_residual.ipynb` | M3 | ~45 min | Plain-20/56 vs ResNet-20/56 curves (degradation) |
| `Y4_M5_final_report_build.ipynb` | M5 | 2 min | All tables + report/one-pager filled, ✅ checklist of every deliverable |

**Start `Y2` today.** It is the longest run. After each notebook, run its last cell with `PUSH = True` (see `docs/COLAB_AND_GITHUB_GUIDE.md`).
**First:** add Zafeer and Faizan as collaborators on GitHub (Settings ▸ Collaborators).
Files you own: `src/resnet_bench/{utils,models,train,diagram,experiments}.py`, `scripts/train.py`, `README.md`, `docs/` (proposal, milestones, guide, report).
