"""Train one VAE from a config file.

    python -m src.train configs/baseline.yaml
    python -m src.train configs/baseline.yaml --quick     # small subset, 2 epochs

Writes checkpoints/<name>.pt (ignored by git) and results/<name>/ with the
per-epoch log (log.csv) and a summary (summary.json).
"""
import argparse
import csv
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch

from .config import load_config
from .data import make_loaders
from .device import device_name, pick_device, synchronize, xpu_available
from .evaluate import evaluate
from .loss import vae_loss
from .model import VAE

QUICK_EPOCHS = 2


def set_seed(seed):
    """Seed Python, NumPy and PyTorch so a run can be repeated exactly."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if xpu_available():
        torch.xpu.manual_seed_all(seed)


def train_one_epoch(model, loader, optimizer, beta, device):
    """One pass over loader with Adam. Returns image-weighted training averages."""
    model.train()
    sums = {"total": 0.0, "recon": 0.0, "kl": 0.0}
    kl_dims = torch.zeros(model.latent_dim)
    n = 0
    for x, _ in loader:
        x = x.to(device)
        x_hat, mu, logvar = model(x)
        total, recon, kl, dims = vae_loss(x_hat, x, mu, logvar, beta)
        optimizer.zero_grad()
        total.backward()
        optimizer.step()
        b = x.size(0)
        sums["total"] += total.item() * b
        sums["recon"] += recon.item() * b
        sums["kl"] += kl.item() * b
        kl_dims += dims.detach().cpu() * b
        n += b
    out = {k: v / n for k, v in sums.items()}
    out["kl_per_dim"] = (kl_dims / n).tolist()
    return out


def run(cfg, quick=False, data_dir="data", checkpoint_dir="checkpoints", results_dir="results", device=None):
    set_seed(cfg.seed)
    device = pick_device(device)
    epochs = QUICK_EPOCHS if quick else cfg.epochs
    train_loader, val_loader, _ = make_loaders(cfg.batch_size, cfg.seed, data_dir, quick)
    model = VAE(cfg.latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    out_dir = Path(results_dir) / (cfg.name + ("_quick" if quick else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    dims = [f"kl_z{j + 1}" for j in range(cfg.latent_dim)]
    header = ["epoch", "split", "total", "recon", "kl"] + dims
    print(f"[{cfg.name}] device={device} ({device_name(device)}) epochs={epochs} beta={cfg.beta} d={cfg.latent_dim} seed={cfg.seed}")

    start = time.perf_counter()
    with open(out_dir / "log.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for epoch in range(1, epochs + 1):
            tr = train_one_epoch(model, train_loader, optimizer, cfg.beta, device)
            va = evaluate(model, val_loader, cfg.beta, device)
            for split, m in (("train", tr), ("val", va)):
                writer.writerow([epoch, split, m["total"], m["recon"], m["kl"]] + m["kl_per_dim"])
            f.flush()
            print(f"  epoch {epoch:2d}  train {tr['total']:.2f} (rec {tr['recon']:.2f}, kl {tr['kl']:.2f})"
                  f"  val {va['total']:.2f} (rec {va['recon']:.2f}, kl {va['kl']:.2f})")
    synchronize(device)
    seconds = time.perf_counter() - start

    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), Path(checkpoint_dir) / f"{out_dir.name}.pt")
    summary = {
        "config": cfg.to_dict(), "quick": quick, "epochs_run": epochs,
        "device": str(device), "hardware": device_name(device),
        "cpu": platform.processor() or platform.machine(),
        "torch": torch.__version__, "train_seconds": round(seconds, 1),
        "final_val": va,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[{cfg.name}] done in {seconds:.1f}s on {device}")
    return model, summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("--quick", action="store_true", help=f"5,000 training images, {QUICK_EPOCHS} epochs")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--device", help="cpu, cuda, xpu or xpu:N (default: best available)")
    args = p.parse_args()
    run(load_config(args.config), quick=args.quick, data_dir=args.data_dir, device=args.device)


if __name__ == "__main__":
    main()
