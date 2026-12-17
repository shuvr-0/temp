"""Final test-set numbers, computed once after every setting was fixed.

    python -m src.final_test

All model choices were made on the validation split. This evaluates each
trained run on the 10,000 test images with a fixed sampling seed and writes
results/tables/test.md and test.csv. Because the sampling seed is fixed,
re-running it reproduces the same numbers; it does not feed back into any choice.
"""
import argparse
import csv
import sys
from pathlib import Path

import torch

from .config import load_config
from .data import make_loaders
from .device import pick_device
from .evaluate import evaluate
from .figures import load_model

EVAL_SEED = 0
RUNS = ["baseline", "baseline_s1346", "beta0.25", "beta0.25_s1346", "beta2", "beta2_s1346",
        "latent3", "latent3_s1346", "beta0", "collapse_beta10"]


def final_test(device=None, data_dir="data", out_dir="results/tables"):
    device = pick_device(device)
    rows = []
    for name in RUNS:
        cfg = load_config(f"configs/{name}.yaml")
        model = load_model(cfg, device)
        _, _, test_loader = make_loaders(cfg.batch_size, cfg.seed, data_dir)
        torch.manual_seed(EVAL_SEED)
        m = evaluate(model, test_loader, beta=1.0, device=device)
        rows.append([name, cfg.beta, cfg.latent_dim, cfg.seed, m["recon"], m["kl"], m["neg_elbo"]])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "test.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "beta", "latent_dim", "seed", "test_recon", "test_kl", "test_neg_elbo"])
        w.writerows([r[:4] + [round(v, 3) for v in r[4:]] for r in rows])
    lines = ["### Final test-set results (10,000 images, nats per image)", "",
             "| Run | β | d | Seed | Reconstruction | KL | Negative ELBO |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]:.2f} | {r[5]:.2f} | {r[6]:.2f} |" for r in rows]
    lines += ["", "Negative ELBO uses beta = 1 for every run. Settings were fixed on validation data before this was run."]
    (out / "test.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    final_test(args.device)


if __name__ == "__main__":
    main()
