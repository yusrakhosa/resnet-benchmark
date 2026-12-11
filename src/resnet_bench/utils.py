"""Shared helpers: seeding, device, paths, JSON I/O, GitHub sync/push from Colab.
Owner: Yusra Khosa (team lead)."""
import json
import os
import random
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

REPO_URL = "https://github.com/yusrakhosa/resnet-benchmark.git"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# RB_SMOKE=1 -> every dataset is replaced by tiny random data and training is capped at 1 short epoch,
# so the WHOLE pipeline (all notebooks) can be tested in minutes. Never set it for real experiments.
SMOKE = os.environ.get("RB_SMOKE") == "1"
OUTPUT_ROOT = Path(os.environ.get("RB_OUTPUT_ROOT", PROJECT_ROOT))
RESULTS_DIR = OUTPUT_ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"          # one JSON summary per training run
HIST_DIR = RESULTS_DIR / "histories"     # one CSV (per-epoch curves) per run
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"
CKPT_DIR = OUTPUT_ROOT / "checkpoints"
DATA_DIR = Path(os.environ.get("RB_DATA_DIR", "/content/data" if Path("/content").exists() else PROJECT_ROOT / "data"))

for _d in (RUNS_DIR, HIST_DIR, FIG_DIR, TABLE_DIR, CKPT_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 0, deterministic: bool = False) -> None:
    """Seed python, numpy and torch. deterministic=True is slower but bit-reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def describe_env() -> dict:
    info = {"torch": torch.__version__, "cuda": torch.cuda.is_available()}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def save_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def load_json(path):
    with open(path) as f:
        return json.load(f)


class Timer:
    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        self.seconds = time.time() - self.t0


def _run(cmd, cwd=None):
    print("$", " ".join(cmd) if isinstance(cmd, list) else cmd)
    return subprocess.run(cmd, cwd=cwd, check=True, text=True, capture_output=False)


def sync_from_github(repo_url: str = REPO_URL, what=("results", "checkpoints")) -> None:
    """Copy teammates' results/checkpoints from the (public) GitHub repo into this project.
    Files that already exist locally are kept. Safe to call any time."""
    tmp = Path("/tmp/rb_sync")
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        _run(["git", "clone", "--depth", "1", "-q", repo_url, str(tmp)])
    except Exception as e:  # no internet / repo private
        print("sync_from_github skipped:", e)
        return
    n = 0
    for sub in what:
        src = tmp / sub
        if not src.exists():
            continue
        for f in src.rglob("*"):
            if f.is_file():
                dst = PROJECT_ROOT / sub / f.relative_to(src)
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, dst)
                    n += 1
    print(f"sync_from_github: copied {n} new file(s) from {repo_url}")


def push_to_github(paths, message: str, user_name: str, user_email: str,
                   token: str, repo_url: str = REPO_URL, branch: str = "main") -> None:
    """Commit the given project-relative paths to GitHub *as you* (name/email = your GitHub account).
    token: a GitHub personal access token with 'repo' (or 'contents: write') permission.
    Works even if this project folder came from a zip and is not itself a git repo."""
    tmp = Path("/tmp/rb_push")
    shutil.rmtree(tmp, ignore_errors=True)
    authed = repo_url.replace("https://", f"https://{token}@")
    _run(["git", "clone", "-q", authed, str(tmp)])
    _run(["git", "config", "user.name", user_name], cwd=tmp)
    _run(["git", "config", "user.email", user_email], cwd=tmp)
    for p in paths:
        src = PROJECT_ROOT / p
        dst = tmp / p
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("__pycache__", ".ipynb_checkpoints", "*.pyc"))
        elif src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        else:
            print("  (missing, skipped)", p)
    _run(["git", "add", "-A"], cwd=tmp)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=tmp, text=True, capture_output=True).stdout
    if not status.strip():
        print("Nothing new to push - GitHub already has these files.")
        return
    _run(["git", "commit", "-q", "-m", message], cwd=tmp)
    for attempt in range(3):
        try:
            _run(["git", "push", "-q", "origin", branch], cwd=tmp)
            print("Pushed to GitHub ✔")
            return
        except subprocess.CalledProcessError:
            _run(["git", "pull", "--rebase", "-q", "origin", branch], cwd=tmp)
    raise RuntimeError("Push failed 3 times - check token permissions.")
