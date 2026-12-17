"""Run table: every run with its settings, hardware, training time and outcome.

    python -m src.run_table

Built from results/*/summary.json. Runs that started but never wrote a
summary (crashed or stopped) are listed as failed, from their log.csv.
Writes results/tables/runs.md.
"""
import csv
import json
import sys
from pathlib import Path

NOTES = {
    "baseline": "Baseline; also beta=1 for A, d=12 for B, seed 1345 for F",
    "baseline_s1346": "Second seed for A and B; seed 1346 for F",
    "beta0.25": "A", "beta0.25_s1346": "A, second seed",
    "beta2": "A", "beta2_s1346": "A, second seed",
    "latent3": "B", "latent3_s1346": "B, second seed",
    "beta0": "E", "collapse_beta10": "D: collapse caused on purpose",
    "baseline_quick": "--quick smoke test (5,000 images, 2 epochs); not used in the report",
}


def build(results_dir="results", out_dir="results/tables"):
    rows = []
    for d in sorted(Path(results_dir).iterdir()):
        if d.name in ("tables", "collapse") or not d.is_dir():
            continue
        s = d / "summary.json"
        if s.exists():
            j = json.loads(s.read_text())
            c, v = j["config"], j["final_val"]
            rows.append([d.name, c["beta"], c["latent_dim"], c["seed"], j["epochs_run"], c["lr"], c["batch_size"],
                         j["hardware"], f'{j["train_seconds"]:.1f}', f'{v["recon"] + v["kl"]:.2f}', "completed",
                         NOTES.get(d.name, "")])
        elif (d / "log.csv").exists():
            n = sum(1 for r in csv.DictReader(open(d / "log.csv")) if r["split"] == "val")
            rows.append([d.name, "", "", "", n, "", "", "", "", "", f"failed after {n} epochs", NOTES.get(d.name, "")])
    lines = ["### Run table", "",
             "| Run | β | d | Seed | Epochs | LR | Batch | Hardware | Train time (s) | Val negative ELBO (last epoch) | Outcome | Purpose |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    lines += ["", "Val negative ELBO here is the last-epoch log value (one sample of z per image);",
              "the experiment tables re-evaluate each checkpoint with a fixed sampling seed."]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "runs.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    build()
