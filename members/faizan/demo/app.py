"""Gradio demo: classify an image with our trained CIFAR plain/residual networks.
Tabs: (1) Classify  (2) Plain vs ResNet side-by-side  (3) Results (tables + figures).
Run in Colab:  !python members/faizan/demo/app.py   (prints a public *.gradio.live link)
Owner: Faizan Bukhari."""
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from resnet_bench.data import STATS, load_raw  # noqa: E402
from resnet_bench.evaluate import load_runs  # noqa: E402
from resnet_bench.train import config_from_run, load_trained  # noqa: E402
from resnet_bench.utils import FIG_DIR, TABLE_DIR, get_device  # noqa: E402

DEVICE = get_device()
NICE = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}


def model_catalog():
    """{display label: config dict} - best (longest-trained) checkpoint per setting."""
    df = load_runs()
    if not len(df):
        return {}
    df = df[df.dataset.isin(["cifar10", "cifar100"])]
    df = df.sort_values(["epochs", "test_top1_err"], ascending=[False, True])
    df = df.drop_duplicates(["dataset", "arch", "depth", "shortcut", "augment"])
    cat = {}
    for _, r in df.sort_values(["dataset", "arch", "depth"]).iterrows():
        name = f"{NICE[r.dataset]} · {'ResNet' if r.arch == 'resnet' else 'Plain'}-{r.depth}" \
               f"{'' if r.shortcut == 'A' else ' (shortcut B)'}{'' if r.augment else ' (no aug)'}" \
               f" · test err {r.test_top1_err:.1f}%"
        cat[name] = r.run_name
    return cat


@lru_cache(maxsize=8)
def get_model(run_name):
    cfg = config_from_run(run_name)
    return load_trained(cfg, DEVICE), cfg.dataset


@lru_cache(maxsize=2)
def get_test(dataset):
    raw = load_raw(dataset)
    return raw["test_x"], raw["test_y"], raw["classes"]


def preprocess(img, dataset):
    img = Image.fromarray(img) if isinstance(img, np.ndarray) else img
    img = img.convert("RGB")
    w, h = img.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    img = img.crop((left, top, left + s, top + s)).resize((32, 32), Image.LANCZOS)
    x = torch.tensor(np.asarray(img), dtype=torch.float32).permute(2, 0, 1) / 255
    mean, std = STATS[dataset]
    x = (x - torch.tensor(mean).view(3, 1, 1)) / torch.tensor(std).view(3, 1, 1)
    return x.unsqueeze(0).to(DEVICE), img


@torch.no_grad()
def classify(img, model_label, catalog):
    if img is None or model_label not in catalog:
        return {}
    model, dataset = get_model(catalog[model_label])
    x, _ = preprocess(img, dataset)
    p = torch.softmax(model(x), 1)[0].cpu().numpy()
    classes = get_test(dataset)[2]
    top = np.argsort(-p)[:5]
    return {classes[i]: float(p[i]) for i in top}


def random_test_image(model_label, catalog, seed=None):
    dataset = get_model(catalog[model_label])[1]
    X, Y, classes = get_test(dataset)
    i = np.random.default_rng(seed).integers(len(Y))
    big = Image.fromarray(X[i]).resize((160, 160), Image.NEAREST)
    return big, f"True label: **{classes[Y[i]]}** (test image #{i})"


def results_markdown():
    parts = []
    for name, title in [("findings", "Key findings"), ("reproduction", "CIFAR-10 reproduction vs paper"),
                        ("plain_vs_resnet_cifar10", "Plain vs ResNet (CIFAR-10)"), ("cifar100", "CIFAR-100"),
                        ("ablation", "Ablation study (CIFAR-100)")]:
        f = TABLE_DIR / f"{name}.md"
        if f.exists():
            parts.append(f"### {title}\n{f.read_text()}")
    return "\n\n".join(parts) or "Run `python scripts/build_tables.py` first."


def build_ui():
    import gradio as gr
    cat = model_catalog()
    labels = list(cat)
    if not labels:
        raise SystemExit("No trained checkpoints found. Run the training notebooks or sync_from_github() first.")
    res = [l for l in labels if "ResNet" in l]
    pla = [l for l in labels if "Plain" in l]
    with gr.Blocks(title="ResNet vs Plain - CS-320") as demo:
        gr.Markdown("# Residual vs Plain networks on CIFAR\nCS-320 ANN & Deep Learning · Yusra Khosa · "
                    "Muhammad Zafeer · Faizan Bukhari\n\nReproduction of He et al. (2016). Upload any photo "
                    "(it is resized to 32×32, like CIFAR) or draw a random test image.")
        with gr.Tab("Classify"):
            with gr.Row():
                with gr.Column():
                    m = gr.Dropdown(labels, value=res[-1] if res else labels[0], label="Model")
                    img = gr.Image(type="pil", label="Image")
                    truth = gr.Markdown()
                    with gr.Row():
                        b_rand = gr.Button("🎲 Random test image")
                        b_go = gr.Button("Classify", variant="primary")
                out = gr.Label(num_top_classes=5, label="Top-5 prediction")
            b_go.click(lambda i, l: classify(i, l, cat), [img, m], out)
            b_rand.click(lambda l: random_test_image(l, cat), m, [img, truth]).then(
                lambda i, l: classify(i, l, cat), [img, m], out)
        with gr.Tab("Plain vs ResNet"):
            gr.Markdown("Same image, two models of equal depth - the only difference is the shortcut connections.")
            with gr.Row():
                ma = gr.Dropdown(pla or labels, value=(pla or labels)[-1], label="Model A")
                mb = gr.Dropdown(res or labels, value=(res or labels)[-1], label="Model B")
            img2 = gr.Image(type="pil", label="Image")
            truth2 = gr.Markdown()
            with gr.Row():
                b_r2 = gr.Button("🎲 Random test image")
                b_c2 = gr.Button("Compare", variant="primary")
            with gr.Row():
                oa, ob = gr.Label(num_top_classes=5, label="Model A"), gr.Label(num_top_classes=5, label="Model B")
            cmp = lambda i, a, b: (classify(i, a, cat), classify(i, b, cat))
            b_c2.click(cmp, [img2, ma, mb], [oa, ob])
            b_r2.click(lambda l: random_test_image(l, cat), mb, [img2, truth2]).then(cmp, [img2, ma, mb], [oa, ob])
        with gr.Tab("Results"):
            gr.Markdown(results_markdown())
            figs = sorted(str(p) for p in FIG_DIR.glob("*.png"))
            if figs:
                gr.Gallery(figs, label="Figures", columns=3, height="auto")
    return demo


if __name__ == "__main__":
    build_ui().launch(share=True, debug="--debug" in sys.argv)
