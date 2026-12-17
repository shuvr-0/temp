"""Evaluation: average negative ELBO, reconstruction and KL over a data split.

Experiments are compared on the validation split. The test split is only used
for the final numbers, once all settings are fixed (pass --split test --final).
"""
import argparse
import json
from pathlib import Path

import torch

from .config import load_config
from .data import make_loaders
from .device import pick_device
from .loss import vae_loss
from .model import VAE


@torch.no_grad()
def evaluate(model, loader, beta, device):
    """Image-weighted averages over the whole loader, in nats per image."""
    model.eval()
    sums = {"total": 0.0, "recon": 0.0, "kl": 0.0, "neg_elbo": 0.0}
    kl_dims = torch.zeros(model.latent_dim)
    n = 0
    for x, _ in loader:
        x = x.to(device)
        x_hat, mu, logvar = model(x)
        total, recon, kl, dims = vae_loss(x_hat, x, mu, logvar, beta)
        b = x.size(0)
        sums["total"] += total.item() * b
        sums["recon"] += recon.item() * b
        sums["kl"] += kl.item() * b
        sums["neg_elbo"] += (recon + kl).item() * b      # beta = 1, the true bound
        kl_dims += dims.cpu() * b
        n += b
    out = {k: v / n for k, v in sums.items()}
    out["kl_per_dim"] = (kl_dims / n).tolist()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--final", action="store_true", help="required to touch the test set")
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--device", help="cpu, cuda, xpu or xpu:N (default: best available)")
    args = p.parse_args()
    if args.split == "test" and not args.final:
        p.error("the test set is for final numbers only: add --final")

    cfg = load_config(args.config)
    device = pick_device(args.device)
    model = VAE(cfg.latent_dim).to(device)
    model.load_state_dict(torch.load(Path(args.checkpoint_dir) / f"{cfg.name}.pt", map_location=device))
    _, val_loader, test_loader = make_loaders(cfg.batch_size, cfg.seed, args.data_dir)
    loader = test_loader if args.split == "test" else val_loader
    metrics = evaluate(model, loader, cfg.beta, device)
    out = Path("results") / cfg.name / f"{args.split}_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "kl_per_dim"}, indent=2))


if __name__ == "__main__":
    main()
