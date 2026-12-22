# Presentation outline (12 slides, ~10 min) — figures are in `results/figures/`
| # | Slide | Content | Speaker |
|---|---|---|---|
| 1 | Title | ResNet Residual Learning Benchmark · names · course | Yusra |
| 2 | The problem | Degradation: deeper plain net → higher *training* error (paper Fig. 1 idea) | Yusra |
| 3 | The idea | Residual block y = F(x) + x; why learning F → 0 is easy | Yusra |
| 4 | Architecture | `architecture_resnet20.png` + hand count 269,722 = 0.27 M | Yusra |
| 5 | Data & pipeline | CIFAR-10/100, 45k/5k split, augmentation, shape checks, overfit-one-batch (`overfit_one_batch.png`) | Zafeer |
| 6 | Q1 Reproduction | `reproduction_vs_paper.png` + table: our number beside the paper's | Faizan |
| 7 | Q2 Degradation | `curves_cifar10_plain.png` vs `curves_cifar10_resnet.png` | Yusra |
| 8 | Q3 CIFAR-100 | results table + `curves_cifar100_plain_vs_resnet.png` | Zafeer |
| 9 | Ablations | `ablation_delta.png` + ablation table | Zafeer |
| 10 | Error analysis | `confusion_cifar10.png`, top confusions, confident mistakes, superclass share | Faizan |
| 11 | Live demo | Gradio link from `F3` (screenshot as backup) | Faizan |
| 12 | Conclusions & limitations | answers to Q1–Q3, deviations, what we'd do with more compute | all |
