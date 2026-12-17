"""Results tables: validation reconstruction, KL and negative ELBO for groups of runs.

    python -m src.compare A      # beta 0.25 / 1 / 2, latent 12
    python -m src.compare B      # latent 3 / 12, beta 1
    python -m src.compare F      # baseline, seed 1345 vs 1346

Each run is re-evaluated from its checkpoint on the validation split with a
fixed sampling seed, so the numbers can be regenerated exactly. The negative
ELBO is always reported with beta = 1 (the true bound), whatever beta the run
was trained with. Writes results/tables/<experiment>.csv and .md.
"""
import argparse
import csv
import statistics
import sys
from pathlib import Path

import torch

from .config import load_config
from .data import make_loaders
from .device import pick_device
from .evaluate import evaluate
from .figures import load_model

EVAL_SEED = 0

# experiment -> list of (setting label, [config names, one per seed])
EXPERIMENTS = {
    "A": [("beta=0.25", ["beta0.25", "beta0.25_s1346"]),
          ("beta=1", ["baseline", "baseline_s1346"]),
          ("beta=2", ["beta2", "beta2_s1346"])],
    "B": [("d=3", ["latent3", "latent3_s1346"]),
          ("d=12", ["baseline", "baseline_s1346"])],
    "F": [("seed=1345", ["baseline"]),
          ("seed=1346", ["baseline_s1346"])],
    "E": [("beta=0", ["beta0"]),
          ("beta=1", ["baseline"])],
}
METRICS = ("recon", "kl", "neg_elbo")


def evaluate_run(name, device, data_dir="data"):
    cfg = load_config(f"configs/{name}.yaml")
    model = load_model(cfg, device)
    _, val_loader, _ = make_loaders(cfg.batch_size, cfg.seed, data_dir)
    torch.manual_seed(EVAL_SEED)
    m = evaluate(model, val_loader, beta=1.0, device=device)
    return cfg, m


def fmt(values):
    if len(values) == 1:
        return f"{values[0]:.2f}"
    return f"{statistics.mean(values):.2f} ± {statistics.stdev(values):.2f}"


def make_table(experiment, device=None, out_dir="results/tables"):
    device = pick_device(device)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    per_run, summary = [], []
    for label, names in EXPERIMENTS[experiment]:
        vals = {k: [] for k in METRICS}
        for name in names:
            cfg, m = evaluate_run(name, device)
            per_run.append([label, name, cfg.beta, cfg.latent_dim, cfg.seed] + [round(m[k], 3) for k in METRICS])
            for k in METRICS:
                vals[k].append(m[k])
        summary.append((label, len(names), vals))

    with open(out / f"{experiment}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["setting", "run", "beta", "latent_dim", "seed", "val_recon", "val_kl", "val_neg_elbo"])
        w.writerows(per_run)

    lines = [f"### Experiment {experiment} (validation, nats per image)", "",
             "| Setting | Seeds | Reconstruction | KL | Negative ELBO |", "|---|---|---|---|---|"]
    for label, n, vals in summary:
        lines.append(f"| {label} | {n} | " + " | ".join(fmt(vals[k]) for k in METRICS) + " |")
    lines += ["", "Mean ± standard deviation over seeds 1345 and 1346 where two seeds were run.",
              "Negative ELBO uses beta = 1 for every run.", "",
              "| Run | β | d | Seed | Reconstruction | KL | Negative ELBO |", "|---|---|---|---|---|---|---|"]
    for r in per_run:
        lines.append(f"| {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]:.2f} | {r[6]:.2f} | {r[7]:.2f} |")
    (out / f"{experiment}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiment", choices=sorted(EXPERIMENTS))
    p.add_argument("--device")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows consoles default to cp1252
    make_table(args.experiment, args.device)


if __name__ == "__main__":
    main()
