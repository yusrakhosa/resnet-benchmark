# Faizan Bukhari — Evaluation & demo lead
Upload `resnet-benchmark_faizan.zip` to My Drive first. Your notebooks **download Yusra's and Zafeer's results from GitHub** automatically (`sync_from_github()`). If a checkpoint is not there yet, a short 15-epoch fallback model is trained so the notebook still runs. Re-run once the real results are pushed.

| Notebook | Milestone | Time | Show in the lab |
|---|---|---|---|
| `F3_M4_M5_demo.ipynb` | M4 skeleton / M5 dry-run | 3 min | Live Gradio demo (public link); do this first, it works with any checkpoint |
| `F1_M3_reproduction_check.ipynb` | M3 | 3 min | Our number beside the paper's, independent re-evaluation (all ✔), parameter check |
| `F2_M4_error_analysis.ipynb` | M4 | 3 min | Confusion matrices, hardest classes, top confusions, confident mistakes, CIFAR-100 superclasses |

Also yours: `docs/DEMO_DRY_RUN.md` (M5), `docs/SLIDES_OUTLINE.md`, `docs/VIVA_PREP.md`.
Files you own: `src/resnet_bench/{evaluate,plots,paper}.py`, `scripts/build_tables.py`, `members/faizan/demo/app.py`.
Push after each notebook (last cell, `PUSH = True`).
