"""Experiment B scatter plots: posterior means of validation images, colored by class.

    python -m src.latent_plots configs/latent3.yaml

For a model with latent size 3, plots z1-z2, z1-z3 and z2-z3 side by side.
Writes results/<name>/latent_scatter.png.
"""
import argparse
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from .config import load_config
from .data import load_datasets
from .device import pick_device
from .figures import load_model

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


@torch.no_grad()
def posterior_means(model, dataset, device):
    mus, labels = [], []
    for x, y in DataLoader(dataset, batch_size=1000):
        mu, _ = model.encoder(x.to(device))
        mus.append(mu.cpu())
        labels.append(y)
    return torch.cat(mus), torch.cat(labels)


def scatter(cfg, device=None, data_dir="data", results_dir="results"):
    device = pick_device(device)
    model = load_model(cfg, device)
    _, val, _ = load_datasets(data_dir)
    mu, y = posterior_means(model, val, device)
    pairs = list(combinations(range(cfg.latent_dim), 2))[:3]
    fig, axes = plt.subplots(1, len(pairs), figsize=(5 * len(pairs), 4.6))
    cmap = plt.get_cmap("tab10")
    for ax, (i, j) in zip(axes, pairs):
        for c in range(10):
            m = y == c
            ax.scatter(mu[m, i], mu[m, j], s=3, alpha=0.5, color=cmap(c), label=CLASSES[c])
        ax.set_xlabel(f"z{i + 1} (posterior mean)")
        ax.set_ylabel(f"z{j + 1} (posterior mean)")
        ax.set_title(f"z{i + 1} vs z{j + 1}", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=10, markerscale=4, fontsize=8, frameon=False)
    fig.suptitle(f"{cfg.name}: 5,000 validation images, d={cfg.latent_dim}, beta={cfg.beta}, seed={cfg.seed}", fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out = Path(results_dir) / cfg.name / "latent_scatter.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[{cfg.name}] scatter written to {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("--device")
    args = p.parse_args()
    cfg = load_config(args.config)
    if cfg.latent_dim < 3:
        p.error("needs a latent size of at least 3")
    scatter(cfg, args.device)


if __name__ == "__main__":
    main()
