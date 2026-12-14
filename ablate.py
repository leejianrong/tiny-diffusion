"""Run a grid of denoiser configs x seeds on CPU, evaluate each, append to one results CSV.

    uv run --extra cpu python ablate.py configs/ablation_smoke.json --out runs/ablation_smoke

Grid file: {"base": {"model": {...}, "train": {...}}, "grid": {"model.split_merge_type": [..]},
"seeds": [0, 1], "eval_limit": 256}. Dotted grid keys override `base`; finished runs are skipped.
"""

import argparse
import csv
import itertools
import json
from pathlib import Path

from eval import evaluate_denoiser, load_denoiser, test_loader
from train_denoiser import run


def expand(grid_cfg: dict):
    """Yield (name, config, seed) for every grid point and seed."""
    keys = list(grid_cfg["grid"])
    for values in itertools.product(*grid_cfg["grid"].values()):
        cfg = json.loads(json.dumps(grid_cfg["base"]))
        for key, value in zip(keys, values):
            section, _, param = key.partition(".")
            cfg[section][param] = value
        name = "_".join(f"{k.split('.')[-1]}={v}" for k, v in zip(keys, values))
        for seed in grid_cfg["seeds"]:
            yield f"{name}_seed{seed}", cfg, seed, dict(zip(keys, values))


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("grid", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    grid_cfg = json.loads(args.grid.read_text())
    dataset = grid_cfg["base"]["train"].get("dataset", "FashionMNIST")
    loader = test_loader(
        dataset,
        grid_cfg.get("eval_limit"),
        128,
        root=grid_cfg["base"]["train"].get("root", "./data"),
    )

    results = args.out / "results.csv"
    for name, cfg, seed, point in expand(grid_cfg):
        run_dir = args.out / name
        if (run_dir / "metrics.json").exists():
            continue
        ckpt = run(cfg, run_dir, seed)
        rows = evaluate_denoiser(load_denoiser(ckpt), loader, seed=seed)
        (run_dir / "metrics.json").write_text(json.dumps(rows))
        new = not results.exists()
        with results.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["run", "seed", *point, *rows[0]])
            if new:
                writer.writeheader()
            writer.writerows({"run": name, "seed": seed, **point, **r} for r in rows)
    return results


if __name__ == "__main__":
    main()
