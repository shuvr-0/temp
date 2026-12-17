"""Regenerate every figure and table in the report with one command.

    python experiments/run_all.py              # train any missing runs, then all figures and tables
    python experiments/run_all.py --retrain    # retrain every run from scratch (about 8 minutes on an Arc B580)
    python experiments/run_all.py --quick      # smoke test: the tests plus a 2-epoch baseline on 5,000 images

Runs that already have a checkpoint in checkpoints/ are not retrained unless
--retrain is given. Everything is written under results/.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import compare, explore, figures, final_test, latent_plots, run_table, train  # noqa: E402
from src.config import load_config  # noqa: E402
from src.device import device_name, pick_device  # noqa: E402

RUNS = final_test.RUNS


def step(title):
    print(f"\n=== {title} ===", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--retrain", action="store_true", help="retrain runs even if a checkpoint exists")
    p.add_argument("--quick", action="store_true", help="tests plus a short baseline run only")
    p.add_argument("--device", help="cpu, cuda, xpu or xpu:N (default: best available)")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    import os
    os.chdir(ROOT)
    device = pick_device(args.device)
    print(f"Device: {device} ({device_name(device)})")
    start = time.perf_counter()

    if args.quick:
        step("Tests")
        subprocess.run([sys.executable, "-m", "pytest", "-q"], check=True)
        step("Quick baseline")
        train.run(load_config("configs/baseline.yaml"), quick=True, device=str(device))
        print(f"\nQuick run finished in {time.perf_counter() - start:.0f}s")
        return

    step("Training")
    for name in RUNS:
        if args.retrain or not (ROOT / "checkpoints" / f"{name}.pt").exists():
            train.run(load_config(f"configs/{name}.yaml"), device=str(device))
        else:
            print(f"[{name}] checkpoint found, not retraining")

    step("Reconstruction and sample grids, loss curves")
    for name in RUNS:
        figures.make_figures(load_config(f"configs/{name}.yaml"), device=str(device))

    step("Experiment B: latent scatter plots")
    for name in ("latent3", "latent3_s1346"):
        latent_plots.scatter(load_config(f"configs/{name}.yaml"), device=str(device))

    step("Experiment C: traversals and interpolation")
    base = load_config("configs/baseline.yaml")
    explore.traverse(base, device)
    explore.interpolate(base, device)

    step("Experiment D: KL per dimension")
    explore.collapse(base, load_config("configs/collapse_beta10.yaml"), device)

    step("Experiment tables A, B, E, F")
    for exp in ("A", "B", "E", "F"):
        compare.make_table(exp, str(device))

    step("Final test-set numbers")
    final_test.final_test(str(device))

    step("Run table")
    run_table.build()

    print(f"\nAll figures and tables regenerated in {time.perf_counter() - start:.0f}s")


if __name__ == "__main__":
    main()
