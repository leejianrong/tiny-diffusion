"""Train a plain denoiser (no diffusion wrapper) and save a checkpoint eval.py can load.

uv run --extra cpu python train_denoiser.py configs/denoise_smoke.json --out runs/x --seed 0
"""

import argparse
import json
import random
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset

from denoising.dataset import NoisyImageDataset
from denoising.loss import LiftingDenoiserLoss
from denoising.train import train_denoiser
from denoising.utils import sigmoid_noise_level
from eval import T_STEPS
from models.lifting_denoiser import LiftingDenoiser


def run(cfg: dict, out: Path, seed: int = 0) -> Path:
    """cfg: {"model": LiftingDenoiser kwargs, "train": {...}}; returns the checkpoint path."""
    random.seed(seed)
    torch.manual_seed(seed)
    t = cfg["train"]

    def loader(train: bool, n: int | None):
        ds = NoisyImageDataset(
            t.get("dataset", "FashionMNIST"),
            root=t.get("root", "./data"),
            train=train,
            replicate_chan=True,
            T=T_STEPS,
        )
        if n:
            ds = Subset(ds, range(n))
        return DataLoader(ds, batch_size=t.get("batch_size", 64), shuffle=train)

    model = LiftingDenoiser(**cfg["model"])
    if model.do_convert_t_to_sigma:
        sigmas = sigmoid_noise_level(torch.linspace(0, 1, T_STEPS), T_STEPS).sqrt()
        model.update_sigmas_t(sigmas)
    crit = LiftingDenoiserLoss(**t.get("loss_weights", {}))
    train_denoiser(
        model,
        "cpu",
        crit,
        AdamW(model.parameters(), lr=t.get("lr", 1e-4)),
        loader(True, t.get("n_train")),
        loader(False, t.get("n_val")),
        num_epochs=t.get("epochs", 1),
        is_custom_loss_fn=True,
    )

    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "model.pt"
    torch.save(
        {"model_state_dict": model.state_dict(), "init_params": cfg["model"]}, ckpt
    )
    (out / "config.json").write_text(json.dumps({**cfg, "seed": seed}, indent=2))
    return ckpt


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    return run(json.loads(args.config.read_text()), args.out, args.seed)


if __name__ == "__main__":
    main()
