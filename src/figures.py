"""Figures for one trained run: reconstruction grid, prior sample grid, loss curves.

    python -m src.figures configs/baseline.yaml

Reads checkpoints/<name>.pt and results/<name>/log.csv, writes PNGs into
results/<name>/. Uses validation images only.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torchvision.utils import make_grid

from .config import load_config
from .data import load_datasets
from .device import pick_device
from .model import VAE

N_IMAGES = 16
FIGURE_SEED = 0          # fixes which prior samples are drawn, so grids are comparable


def load_model(cfg, device, checkpoint_dir="checkpoints"):
    model = VAE(cfg.latent_dim).to(device)
    state = torch.load(Path(checkpoint_dir) / f"{cfg.name}.pt", map_location=device)
    model.load_state_dict(state)
    return model.eval()


def _show_grid(images, path, title, nrow):
    grid = make_grid(images.cpu(), nrow=nrow, padding=2, pad_value=1.0)
    plt.figure(figsize=(nrow * 0.6, grid.shape[1] / grid.shape[2] * nrow * 0.6 + 0.4))
    plt.imshow(grid.permute(1, 2, 0).numpy(), cmap="gray", vmin=0, vmax=1)
    plt.title(title, fontsize=9)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


@torch.no_grad()
def reconstruction_grid(model, images, path, title):
    """Top row: validation inputs. Bottom row: decoder output at the posterior mean."""
    mu, _ = model.encoder(images)
    recon = model.decoder(mu)
    _show_grid(torch.cat([images, recon]), path, title, nrow=len(images))


@torch.no_grad()
def sample_grid(model, path, title, n=64, device="cpu"):
    """Decoder outputs for z ~ N(0, I)."""
    g = torch.Generator(device="cpu").manual_seed(FIGURE_SEED)
    z = torch.randn(n, model.latent_dim, generator=g).to(device)
    _show_grid(model.decoder(z), path, title, nrow=8)


def loss_curves(log_path, path, title):
    rows = list(csv.DictReader(open(log_path, newline="")))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3))
    for ax, key in zip(axes, ("total", "recon", "kl")):
        for split in ("train", "val"):
            pts = [(int(r["epoch"]), float(r[key])) for r in rows if r["split"] == split]
            ax.plot(*zip(*pts), marker="o", ms=3, label=split)
        ax.set_title(key + " (nats per image)", fontsize=9)
        ax.set_xlabel("epoch")
        ax.legend(fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_figures(cfg, device=None, data_dir="data", results_dir="results"):
    device = pick_device(device)
    model = load_model(cfg, device)
    out = Path(results_dir) / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    _, val, _ = load_datasets(data_dir)
    images = torch.stack([val[i][0] for i in range(N_IMAGES)]).to(device)
    label = f"{cfg.name}: d={cfg.latent_dim}, beta={cfg.beta}, seed={cfg.seed}"
    reconstruction_grid(model, images, out / "reconstructions.png", f"Validation inputs (top) and reconstructions (bottom) | {label}")
    sample_grid(model, out / "samples.png", f"Samples from the prior | {label}", device=device)
    if (out / "log.csv").exists():
        loss_curves(out / "log.csv", out / "loss_curves.png", label)
    print(f"[{cfg.name}] figures written to {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("--device")
    args = p.parse_args()
    make_figures(load_config(args.config), device=args.device)


if __name__ == "__main__":
    main()
