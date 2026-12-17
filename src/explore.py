"""Experiments C and D: latent traversals, interpolation and KL per latent dimension.

    python -m src.explore traverse configs/baseline.yaml       # C
    python -m src.explore interpolate configs/baseline.yaml    # C
    python -m src.explore collapse configs/baseline.yaml configs/collapse_beta10.yaml   # D

Writes PNGs into results/<name>/ (traversal, interpolation) or
results/collapse/ (KL per dimension). Uses validation images only.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision.utils import make_grid

from .config import load_config
from .data import load_datasets
from .device import pick_device
from .evaluate import evaluate
from .figures import load_model
from .latent_plots import CLASSES

STEPS = torch.linspace(-3, 3, 9)


def _save_grid(images, nrow, path, title, ylabels=None):
    grid = make_grid(images.cpu(), nrow=nrow, padding=2, pad_value=1.0)
    rows = (len(images) + nrow - 1) // nrow
    fig, ax = plt.subplots(figsize=(nrow * 0.75 + 1.2, rows * 0.75 + 0.8))
    ax.imshow(grid.permute(1, 2, 0).numpy(), cmap="gray", vmin=0, vmax=1)
    ax.set_title(title, fontsize=9)
    cell = grid.shape[2] / nrow
    ax.set_xticks([(i + 0.5) * cell for i in range(nrow)])
    ax.set_xticklabels([f"{v:.2g}" for v in STEPS] if nrow == len(STEPS) else [""] * nrow, fontsize=7)
    ax.set_yticks([(i + 0.5) * cell for i in range(rows)])
    ax.set_yticklabels(ylabels or [""] * rows, fontsize=8)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def kl_per_dim(cfg, device, data_dir="data"):
    model = load_model(cfg, device)
    _, val, _ = load_datasets(data_dir)
    torch.manual_seed(0)
    return evaluate(model, DataLoader(val, batch_size=500), cfg.beta, device)["kl_per_dim"]


@torch.no_grad()
def traverse(cfg, device, data_dir="data", n_dims=None):
    """One row per latent dimension: that dimension goes from -3 to 3, the rest stay at 0.

    Rows are ordered by validation KL (most informative first), so the active
    dimensions come first. Shows every dimension unless n_dims is given.
    """
    model = load_model(cfg, device)
    kl = torch.tensor(kl_per_dim(cfg, device, data_dir))
    order = torch.argsort(kl, descending=True)[: n_dims or cfg.latent_dim]
    z = torch.zeros(len(order), len(STEPS), cfg.latent_dim)
    for row, d in enumerate(order):
        z[row, :, d] = STEPS
    images = model.decoder(z.view(-1, cfg.latent_dim).to(device))
    labels = [f"z{d + 1} (KL {kl[d]:.2f})" for d in order]
    out = Path("results") / cfg.name / "traversal.png"
    _save_grid(images, len(STEPS), out, f"{cfg.name}: each row moves one latent from -3 to 3, others fixed at 0", labels)
    print(f"[{cfg.name}] traversal written to {out}")


@torch.no_grad()
def interpolate(cfg, device, data_dir="data", pairs=((7, 1), (5, 4), (8, 3))):
    """Linear paths between posterior means of two validation images of different classes.

    pairs are (class a, class b): Sneaker->Trouser, Sandal->Coat, Bag->Dress.
    """
    model = load_model(cfg, device)
    _, val, _ = load_datasets(data_dir)
    labels = torch.tensor([val[i][1] for i in range(500)])
    rows, names = [], []
    for a, b in pairs:
        ia = int((labels == a).nonzero()[0])
        ib = int((labels == b).nonzero()[0])
        x = torch.stack([val[ia][0], val[ib][0]]).to(device)
        mu, _ = model.encoder(x)
        t = torch.linspace(0, 1, 9, device=device).unsqueeze(1)
        path = model.decoder((1 - t) * mu[0] + t * mu[1])
        rows.append(torch.cat([x[:1], path, x[1:]]))
        names.append(f"{CLASSES[a]} -> {CLASSES[b]}")
    out = Path("results") / cfg.name / "interpolation.png"
    _save_grid(torch.cat(rows), 11, out,
               f"{cfg.name}: input, 9 decoded steps between posterior means, input", names)
    print(f"[{cfg.name}] interpolation written to {out}")


def collapse(cfg_normal, cfg_collapsed, device, data_dir="data"):
    """Bar chart of validation KL for each latent dimension, normal vs collapsed run."""
    a = kl_per_dim(cfg_normal, device, data_dir)
    b = kl_per_dim(cfg_collapsed, device, data_dir)
    d = torch.arange(1, len(a) + 1)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(d - 0.2, a, 0.4, label=f"{cfg_normal.name} (beta={cfg_normal.beta})")
    ax.bar(d + 0.2, b, 0.4, label=f"{cfg_collapsed.name} (beta={cfg_collapsed.beta})")
    ax.axhline(0.01, color="gray", lw=0.8, ls="--")
    ax.set_xticks(d)
    ax.set_xticklabels([f"z{i}" for i in d.tolist()])
    ax.set_ylabel("KL per dimension (nats, validation)")
    ax.set_title("Posterior collapse: latent dimensions with KL near 0 carry no information", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = Path("results") / "collapse"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "kl_per_dim.png", dpi=150)
    plt.close(fig)
    lines = ["| Dimension | " + " | ".join(f"z{i}" for i in d.tolist()) + " | Active (KL > 0.01) |",
             "|---|" + "---|" * len(a) + "---|"]
    for cfg, v in ((cfg_normal, a), (cfg_collapsed, b)):
        lines.append(f"| {cfg.name} | " + " | ".join(f"{x:.3f}" for x in v) + f" | {sum(x > 0.01 for x in v)} of {len(v)} |")
    (out / "kl_per_dim.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["traverse", "interpolate", "collapse"])
    p.add_argument("configs", nargs="+")
    p.add_argument("--device")
    args = p.parse_args()
    device = pick_device(args.device)
    cfgs = [load_config(c) for c in args.configs]
    if args.what == "traverse":
        traverse(cfgs[0], device)
    elif args.what == "interpolate":
        interpolate(cfgs[0], device)
    else:
        if len(cfgs) != 2:
            p.error("collapse needs two configs: normal, collapsed")
        collapse(cfgs[0], cfgs[1], device)


if __name__ == "__main__":
    main()
