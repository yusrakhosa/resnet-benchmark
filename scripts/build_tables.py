"""Collect every finished run (results/runs/*.json) into markdown tables + auto-generated findings, and
paste them into docs/report/REPORT.md and docs/ONE_PAGER.md between <!-- AUTO:name --> markers.
Run any time:  python scripts/build_tables.py        Owner: Faizan Bukhari."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from resnet_bench.evaluate import load_runs  # noqa: E402
from resnet_bench.paper import CIFAR10_TEST_ERR, PARAMS_M  # noqa: E402
from resnet_bench.utils import TABLE_DIR  # noqa: E402

PENDING = "_No finished runs yet - run the notebooks, then re-run `python scripts/build_tables.py`._"


def md(df):
    if df is None or not len(df):
        return PENDING
    return df.to_markdown(index=False, floatfmt=".2f")


def pick(df, **kw):
    """Rows matching kw, using the LONGEST schedule available for that setting (fair comparisons)."""
    m = df.copy()
    for k, v in kw.items():
        m = m[m[k] == v]
    if not len(m):
        return m
    return m[m.epochs == m.epochs.max()]


def agg(rows, col="test_top1_err"):
    if col not in rows:
        return np.nan, np.nan, 0
    v = rows[col].dropna()
    if not len(v):
        return np.nan, np.nan, 0
    return v.mean(), (v.std() if len(v) > 1 else 0.0), len(v)


def fmt(m, s, n):
    return "-" if n == 0 else (f"{m:.2f}" if n == 1 else f"{m:.2f} ± {s:.2f} (n={n})")


def build(df):
    T, F = {}, []
    # ---- Q1 reproduction
    rows = []
    for d in (20, 32, 44, 56, 110):
        r = pick(df, dataset="cifar10", arch="resnet", depth=d, shortcut="A", augment=True)
        if not len(r):
            continue
        m, s, n = agg(r)
        best = r.test_top1_err.min()
        rows.append({"model": f"ResNet-{d}", "params (ours)": f"{int(r.params.iloc[0]) / 1e6:.3f}M",
                     "params (paper)": f"{PARAMS_M[d]}M", "epochs": int(r.epochs.iloc[0]),
                     "our test err %": fmt(m, s, n), "our best %": best,
                     "paper test err %": CIFAR10_TEST_ERR[d], "gap (best - paper)": best - CIFAR10_TEST_ERR[d],
                     "train time (min)": r.train_time_min.mean()})
    T["reproduction"] = pd.DataFrame(rows)
    if rows:
        t = T["reproduction"]
        F.append(f"CIFAR-10 reproduction: our best test errors are "
                 + ", ".join(f"{a} {b:.2f}% (paper {c}%)" for a, b, c in
                             zip(t["model"], t["our best %"], t["paper test err %"]))
                 + f"; mean gap {t['gap (best - paper)'].mean():+.2f} points with "
                 f"{int(t.epochs.iloc[0])} epochs vs the paper's 182.")
        e = t["our best %"].values
        F.append("Deeper ResNets " + ("are monotonically better" if all(np.diff(e) <= 0.05) else
                                       "are not strictly monotonically better") +
                 " on CIFAR-10 in our runs (paper: error falls 8.75 -> 6.97 from 20 to 56 layers).")
    # ---- Q2 plain vs residual (both datasets)
    for ds in ("cifar10", "cifar100"):
        rows = []
        for d in (20, 32, 44, 56, 110):
            p = pick(df, dataset=ds, arch="plain", depth=d, augment=True)
            r = pick(df, dataset=ds, arch="resnet", depth=d, shortcut="A", augment=True)
            if not len(p):
                continue
            rows.append({"depth": d, "plain train err %": fmt(*agg(p, "final_train_err")),
                         "plain test err %": fmt(*agg(p)), "ResNet train err %": fmt(*agg(r, "final_train_err")),
                         "ResNet test err %": fmt(*agg(r)),
                         "ResNet gain (pts)": agg(p)[0] - agg(r)[0] if len(r) else np.nan})
        T[f"plain_vs_resnet_{ds}"] = pd.DataFrame(rows)
        if len(rows) >= 2:
            tt = T[f"plain_vs_resnet_{ds}"]
            p20, p56 = agg(pick(df, dataset=ds, arch="plain", depth=20, augment=True))[0], \
                agg(pick(df, dataset=ds, arch="plain", depth=56, augment=True))[0]
            r20, r56 = agg(pick(df, dataset=ds, arch="resnet", depth=20, shortcut="A", augment=True))[0], \
                agg(pick(df, dataset=ds, arch="resnet", depth=56, shortcut="A", augment=True))[0]
            if not np.isnan(p20 + p56):
                F.append(f"{ds.upper()}: plain-56 test error {p56:.2f}% vs plain-20 {p20:.2f}% -> "
                         + ("degradation reproduced (deeper plain net is worse)." if p56 > p20
                            else "no degradation in test error under our budget.")
                         + (f" ResNet-56 {r56:.2f}% vs ResNet-20 {r20:.2f}%." if not np.isnan(r20 + r56) else ""))
    # ---- Q3 CIFAR-100 main
    rows = []
    for a in ("resnet", "plain"):
        for d in (20, 32, 44, 56, 110):
            r = pick(df, dataset="cifar100", arch=a, depth=d, shortcut="A", augment=True)
            if len(r):
                rows.append({"model": f"{'ResNet' if a == 'resnet' else 'Plain'}-{d}", "epochs": int(r.epochs.iloc[0]),
                             "top-1 err %": fmt(*agg(r)), "top-5 err %": fmt(*agg(r, "test_top5_err")),
                             "macro-F1 %": fmt(*agg(r, "test_f1_macro")),
                             "macro precision %": agg(r, "test_precision_macro")[0],
                             "macro recall %": agg(r, "test_recall_macro")[0],
                             "train time (min)": r.train_time_min.mean()})
    T["cifar100"] = pd.DataFrame(rows)
    # ---- Q3 ablations
    base = pick(df, dataset="cifar100", arch="resnet", depth=20, shortcut="A", augment=True)
    variants = [("baseline: ResNet-20, shortcut A, aug", base),
                ("shortcut B (1x1 projection)", pick(df, dataset="cifar100", arch="resnet", depth=20, shortcut="B", augment=True)),
                ("no data augmentation", pick(df, dataset="cifar100", arch="resnet", depth=20, shortcut="A", augment=False)),
                ("no shortcuts (plain-20)", pick(df, dataset="cifar100", arch="plain", depth=20, augment=True)),
                ("deeper: ResNet-56", pick(df, dataset="cifar100", arch="resnet", depth=56, shortcut="A", augment=True)),
                ("deeper: ResNet-110", pick(df, dataset="cifar100", arch="resnet", depth=110, shortcut="A", augment=True))]
    b = agg(base)[0]
    rows = []
    for name, r in variants:
        if len(r):
            m = agg(r)
            rows.append({"variant (one change vs baseline)": name, "top-1 err %": fmt(*m),
                         "top-5 err %": fmt(*agg(r, "test_top5_err")), "macro-F1 %": fmt(*agg(r, "test_f1_macro")),
                         "Δ top-1 vs baseline": m[0] - b if not np.isnan(b) else np.nan,
                         "params": int(r.params.iloc[0])})
    T["ablation"] = pd.DataFrame(rows)
    for row in rows[1:]:
        dlt = row["Δ top-1 vs baseline"]
        if not np.isnan(dlt):
            F.append(f"Ablation - {row['variant (one change vs baseline)']}: top-1 error "
                     f"{'+' if dlt >= 0 else ''}{dlt:.2f} points vs baseline "
                     f"({'worse' if dlt > 0 else 'better'}).")
    T["all_runs"] = df[["run_name", "test_top1_err", "test_top5_err", "test_f1_macro", "final_train_err",
                        "params", "train_time_min", "gpu"]].sort_values("run_name") if len(df) else None
    return T, F


def inject(path, blocks):
    if not path.exists():
        return
    s = path.read_text()
    for name, content in blocks.items():
        s = re.sub(rf"(<!-- AUTO:{name} -->)(.*?)(<!-- /AUTO:{name} -->)",
                   lambda m: f"{m.group(1)}\n{content}\n{m.group(3)}", s, flags=re.S)
    path.write_text(s)
    print("updated", path.relative_to(ROOT))


def main():
    df = load_runs()
    df = df[df.dataset != "fake"] if len(df) else df
    T, F = build(df) if len(df) else ({}, [])
    blocks = {k: md(v) for k, v in T.items()}
    for k in ("reproduction", "plain_vs_resnet_cifar10", "plain_vs_resnet_cifar100", "cifar100", "ablation",
              "all_runs"):
        blocks.setdefault(k, PENDING)
    blocks["findings"] = "\n".join(f"- {f}" for f in F) if F else PENDING
    for k, v in blocks.items():
        (TABLE_DIR / f"{k}.md").write_text(v + "\n")
        print(f"\n### {k}\n{v}")
    inject(ROOT / "docs" / "report" / "REPORT.md", blocks)
    inject(ROOT / "docs" / "ONE_PAGER.md", blocks)


if __name__ == "__main__":
    main()
