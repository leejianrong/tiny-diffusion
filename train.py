"""Train a LiftingDenoiser diffusion model from a JSON config.

    uv run --extra cpu python train.py configs/smoke.json --set Trainer.folder=data/images

The config has the sections LiftingDenoiser, GaussianDiffusion and Trainer; each is passed
as keyword arguments to the class of the same name (see configs/).
"""

import argparse
import json
from pathlib import Path

import torch

from diffusion.denoising_diffusion_pytorch import GaussianDiffusion, Trainer
from models.lifting_denoiser import LiftingDenoiser


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    """Apply `Section.key=json_value` overrides, e.g. `Trainer.train_num_steps=10`."""
    for item in overrides:
        path, _, raw = item.partition("=")
        section, _, key = path.partition(".")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        cfg[section][key] = value
    return cfg


def build_trainer(cfg: dict) -> Trainer:
    model = LiftingDenoiser(**cfg["LiftingDenoiser"])
    diffusion = GaussianDiffusion(model, **cfg["GaussianDiffusion"])
    return Trainer(diffusion, **cfg["Trainer"])


def main(argv: list[str] | None = None) -> Trainer:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="S.key=value")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    cfg = apply_overrides(json.loads(args.config.read_text()), args.overrides)
    torch.manual_seed(args.seed)
    trainer = build_trainer(cfg)

    results = Path(cfg["Trainer"].get("results_folder", "./results"))
    results.mkdir(parents=True, exist_ok=True)
    (results / "config.json").write_text(json.dumps({**cfg, "seed": args.seed}, indent=2))
    trainer.train()
    return trainer


if __name__ == "__main__":
    main()
