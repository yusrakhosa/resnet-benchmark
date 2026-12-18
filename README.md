# 🧠 ResNet Residual Learning Benchmark

**Residual network image classification and reproduction study | CS-320 ANN & Deep Learning | Fall 2026**
Yusra Khosa · Muhammad Zafeer · Faizan Bukhari

We reproduce the CIFAR-10 experiments of He et al. (2016), *Deep Residual Learning for Image Recognition*, compare plain and residual networks of increasing depth, and extend the study to CIFAR-100 with an ablation study and error analysis.

| Research question | Where it is answered |
|---|---|
| **Q1.** Can the CIFAR-10 results of the paper be reproduced? | `members/yusra/Y2`, checked independently in `members/faizan/F1` |
| **Q2.** Do residual connections reduce degradation vs plain nets? | `members/yusra/Y3` (CIFAR-10), `members/zafeer/Z2` (CIFAR-100) |
| **Q3.** Do the findings transfer to CIFAR-100, and which design choices matter? | `members/zafeer/Z2`, `Z3` (ablations), `members/faizan/F2` (error analysis) |

## Quick start (Google Colab)
1. Upload your zip (e.g. `resnet-benchmark_yusra.zip`) to Colab's **Files** panel *or* to the top of your Google Drive.
2. **File ▸ Upload notebook** and pick one of your notebooks from `members/<you>/` (unzip once on your laptop to get the `.ipynb` files).
3. **Runtime ▸ Change runtime type ▸ T4 GPU**, then **Runtime ▸ Run all**.
The first cell mounts Drive, extracts the zip to `MyDrive/resnet-benchmark/` and sets everything up. Results and checkpoints are saved in Drive, so after a disconnect just *Run all* again — finished trainings are skipped.
Full guide: [`docs/COLAB_AND_GITHUB_GUIDE.md`](docs/COLAB_AND_GITHUB_GUIDE.md). Code check in 1 minute without a GPU: `python scripts/smoke_test.py`.

## Repository layout
```
src/resnet_bench/      shared library
  models.py            plain / residual CIFAR nets (6n+2), shortcut A & B, hand parameter count   [Yusra]
  train.py             paper recipe, resumable runs, overfit-one-batch test                         [Yusra]
  experiments.py       every experiment grid (single source of truth)                               [Yusra]
  diagram.py, utils.py architecture figure; seeding, paths, GitHub sync/push                        [Yusra]
  data.py              CIFAR-10/100, 45k/5k split, augmentation, torch + fast GPU loaders, checks   [Zafeer]
  evaluate.py          top-1/top-5, precision/recall/macro-F1, confusion, error analysis            [Faizan]
  plots.py, paper.py   figures; the paper's reference numbers                                        [Faizan]
scripts/               train.py (CLI) [Yusra] · smoke_test.py [Zafeer] · build_tables.py [Faizan]
members/yusra/         Y1 architecture · Y2 reproduction · Y3 plain vs residual · Y4 final report build
members/zafeer/        Z0 data loading · Z1 DataLoader/overfit/baseline · Z2 CIFAR-100 · Z3 ablations
members/faizan/        F1 reproduction check · F2 error analysis · F3 demo (+ demo/app.py)
docs/                  proposal, milestone checklist, guide, report, one-pager, slides, viva, demo dry-run
results/               runs/*.json, histories/*.csv, figures/*.png, tables/*.md|csv (generated)
checkpoints/           trained weights *.pt (generated, 1–7 MB each)
```

## Milestones
| Week | Milestone | Deliverable → file |
|---|---|---|
| 6 | M0 Proposal | `docs/M0_PROPOSAL.md`, data loading `Z0`, repo with all members |
| 8 | M1-2 Walkthrough · Data & loop | diagram + shapes + hand count `Y1`; DataLoader checks, overfit-one-batch, baseline curves `Z1` |
| 11 | M3 Reproduction | our number beside the paper's `Y2`, `F1`; degradation `Y3` |
| 13 | M4 New dataset · Ablation | CIFAR-100 `Z2`; ablation table `Z3`; error analysis `F2`; demo skeleton `F3` |
| 15 | M5 | one-pager `docs/ONE_PAGER.md`; demo dry-run `docs/DEMO_DRY_RUN.md`; report `docs/report/REPORT.md` (`Y4`) |
| 16–17 | Demos, vivas, presentations | `F3` live demo, `docs/SLIDES_OUTLINE.md`, `docs/VIVA_PREP.md` |

Detailed tick-list: [`docs/MILESTONES.md`](docs/MILESTONES.md).

## Team and roles
| Member | Lead role | Responsibilities |
|---|---|---|
| **Yusra Khosa** | Team lead | Plain/residual implementation, CIFAR-10 training, integration, milestones, final report build |
| **Muhammad Zafeer** | Data & pipeline lead | Data pipeline, preprocessing/augmentation, CIFAR-100 experiments, ablations |
| **Faizan Bukhari** | Evaluation & demo lead | Reproduction checks, evaluation, comparisons, visualisations, demo |
| **All** | Shared | Read the paper, review results, report and slides, viva preparation |

## Ethics and disclosure
Public datasets (CIFAR-10/100, Krizhevsky 2009) used under their terms. Results are reported only from recorded runs (`results/runs/*.json`). Deviations from the paper (shorter schedule, 45k training images, mixed precision, number of seeds) are documented in the report. Generative-AI assistance used to draft code and documents is disclosed in the report (Section 8).

## References
1. K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016 (arXiv:1512.03385).
2. X. Liu. *ResNet: Enabling Deep Convolutional Neural Networks through Residual Learning* (background reading).
3. A. Krizhevsky. *Learning Multiple Layers of Features from Tiny Images*, 2009. https://www.cs.toronto.edu/~kriz/cifar.html
