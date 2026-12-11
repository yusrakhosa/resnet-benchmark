"""Evaluation: predictions, accuracy/top-5/macro-F1, confusion matrix, error analysis, run tables.
Owner: Faizan Bukhari."""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from .utils import HIST_DIR, RUNS_DIR, load_json


@torch.no_grad()
def predict(model, loader, device=None, amp=True):
    """Return (probs [N,K] float32 numpy, labels [N] numpy) for a whole loader."""
    device = device or next(model.parameters()).device
    model.eval()
    P, Y = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            logits = model(x)
        P.append(torch.softmax(logits.float(), 1).cpu())
        Y.append(torch.as_tensor(y).cpu())
    return torch.cat(P).numpy(), torch.cat(Y).numpy()


def compute_metrics(probs, labels):
    pred = probs.argmax(1)
    k = min(5, probs.shape[1])
    top5 = np.argsort(-probs, 1)[:, :k]
    p, r, f1, _ = precision_recall_fscore_support(labels, pred, average="macro", zero_division=0)
    acc = float((pred == labels).mean())
    return dict(top1_acc=100 * acc, top1_err=100 * (1 - acc),
                top5_err=100 * (1 - float((top5 == labels[:, None]).any(1).mean())),
                precision_macro=100 * p, recall_macro=100 * r, f1_macro=100 * f1, n=int(len(labels)))


def confusion(probs, labels, num_classes):
    return confusion_matrix(labels, probs.argmax(1), labels=list(range(num_classes)))


def per_class_accuracy(cm, classes):
    acc = np.diag(cm) / np.maximum(cm.sum(1), 1)
    return pd.DataFrame({"class": classes, "accuracy_%": 100 * acc, "support": cm.sum(1)}) \
        .sort_values("accuracy_%").reset_index(drop=True)


def top_confusions(cm, classes, k=10):
    """Most frequent (true -> predicted) mistakes."""
    off = cm.copy()
    np.fill_diagonal(off, 0)
    idx = np.dstack(np.unravel_index(np.argsort(-off.ravel()), off.shape))[0][:k]
    return pd.DataFrame([{"true": classes[i], "predicted": classes[j], "count": int(off[i, j]),
                          "% of true class": round(100 * off[i, j] / max(cm[i].sum(), 1), 2)} for i, j in idx])


def confident_mistakes(probs, labels, k=16):
    """Indices of wrong predictions with the highest confidence."""
    pred = probs.argmax(1)
    wrong = np.where(pred != labels)[0]
    return wrong[np.argsort(-probs[wrong, pred[wrong]])][:k]


def coarse_error_breakdown(probs, labels, fine_to_coarse):
    """CIFAR-100: of the fine-label errors, how many still land in the right superclass?"""
    pred = probs.argmax(1)
    wrong = pred != labels
    same_super = fine_to_coarse[pred] == fine_to_coarse[labels]
    return dict(fine_err=100 * wrong.mean(),
                coarse_err=100 * (fine_to_coarse[pred] != fine_to_coarse[labels]).mean(),
                errors_within_same_superclass_pct=100 * (wrong & same_super).sum() / max(wrong.sum(), 1))


# ----------------------------------------------------------------------------- run bookkeeping
def load_runs(runs_dir=RUNS_DIR) -> pd.DataFrame:
    rows = []
    for f in sorted(runs_dir.glob("*.json")):
        d = load_json(f)
        row = {**d["config"], **{f"test_{k}": v for k, v in d["test"].items()},
               **({f"val_{k}": v for k, v in d["val"].items()} if d.get("val") else {}),
               "params": d["params"], "final_train_err": d.get("final_train_err"), "train_time_min": d["train_time_s"] / 60, "run_name": d["run_name"],
               "gpu": d.get("env", {}).get("gpu", "cpu")}
        rows.append(row)
    return pd.DataFrame(rows)


def load_history(run_name, hist_dir=HIST_DIR) -> pd.DataFrame:
    return pd.read_csv(hist_dir / f"{run_name}.csv")


def mean_std(df, by, cols=("test_top1_err",)):
    """Aggregate over seeds -> 'mean ± std (n)' strings plus numeric columns."""
    g = df.groupby(list(by))
    out = g[list(cols)].agg(["mean", "std", "count"])
    out.columns = [f"{c}_{s}" for c, s in out.columns]
    out = out.reset_index()
    for c in cols:
        out[c] = [f"{m:.2f} ± {0 if np.isnan(s) else s:.2f} (n={int(n)})"
                  for m, s, n in zip(out[f"{c}_mean"], out[f"{c}_std"], out[f"{c}_count"])]
    return out
