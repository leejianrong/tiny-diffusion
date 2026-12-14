"""Evaluate a trained denoiser checkpoint: PSNR / SSIM / MSE at several noise levels.

    uv run --extra cpu python eval.py path/to/model.pt --dataset FashionMNIST --out metrics.csv

The checkpoint is a dict with `init_params` (model kwargs) and `model_state_dict`, as saved by
the notebooks; an optional `model_type` ("lifting" default, or "unet") picks the class.
"""

import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from denoising.evaluate import calculate_mse, calculate_psnr, calculate_ssim
from denoising.utils import sigmoid_noise_level
from models.lifting_denoiser import LiftingDenoiser
from models.unet import UNet

LEVELS = (0, 50, 100, 250, 500, 750, 999)  # diffusion steps, out of T
T_STEPS = 1_000


def load_denoiser(path: str | Path, device: str = "cpu") -> torch.nn.Module:
    ckpt = torch.load(path, map_location=device)
    cls = UNet if ckpt.get("model_type") == "unet" else LiftingDenoiser
    model = cls(**ckpt["init_params"]).to(device)
    if hasattr(model, "update_sigmas_t"):
        sigmas = sigmoid_noise_level(torch.linspace(0, 1, T_STEPS), T_STEPS).sqrt()
        model.update_sigmas_t(sigmas.to(device))
    model.load_state_dict(ckpt["model_state_dict"])
    return model.eval()


@torch.no_grad()
def evaluate_denoiser(model, loader, levels=LEVELS, device="cpu", seed=0) -> list[dict]:
    """Mean per-batch metrics at each noise level; loader yields (clean, label) batches."""
    gen = torch.Generator(device=device).manual_seed(seed)
    rows = []
    for t in levels:
        sigma = sigmoid_noise_level(torch.tensor(float(t)), T_STEPS).sqrt().item()
        psnr = ssim = mse = 0.0
        for clean, _ in loader:
            clean = clean.to(device)
            noise = torch.randn(clean.shape, generator=gen, device=device)
            noisy = torch.clamp(clean + noise * sigma, 0.0, 1.0)
            pred = model(
                noisy, torch.full((clean.size(0),), t, dtype=torch.long, device=device)
            )
            psnr += calculate_psnr(pred, clean).item()
            ssim += calculate_ssim(pred, clean).item()
            mse += calculate_mse(pred, clean).item()
        n = len(loader)
        rows.append(
            {"t": t, "sigma": sigma, "PSNR": psnr / n, "SSIM": ssim / n, "MSE": mse / n}
        )
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_loader(
    dataset: str, limit: int | None, batch_size: int, root: str = "./data"
) -> DataLoader:
    from torchvision import datasets, transforms

    chain = [transforms.Resize((32, 32)), transforms.ToTensor()]
    if dataset == "FashionMNIST":
        chain.append(
            transforms.Lambda(lambda x: x.repeat(3, 1, 1))
        )  # models expect 3 channels
    ds = getattr(datasets, dataset)(
        root=root, train=False, download=True, transform=transforms.Compose(chain)
    )
    if limit:
        ds = torch.utils.data.Subset(ds, range(limit))
    return DataLoader(ds, batch_size=batch_size)


def main(argv: list[str] | None = None) -> list[dict]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--dataset", choices=["FashionMNIST", "CIFAR10"], default="FashionMNIST"
    )
    parser.add_argument(
        "--limit", type=int, help="evaluate only the first N test images"
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out", type=Path, help="metrics CSV (default: next to the checkpoint)"
    )
    args = parser.parse_args(argv)

    model = load_denoiser(args.checkpoint)
    rows = evaluate_denoiser(
        model, test_loader(args.dataset, args.limit, args.batch_size), seed=args.seed
    )
    write_csv(rows, args.out or args.checkpoint.with_suffix(".csv"))
    for r in rows:
        print(
            f"t={r['t']:4d} sigma={r['sigma']:.3f} PSNR {r['PSNR']:.2f} dB "
            f"SSIM {r['SSIM']:.4f} MSE {r['MSE']:.4f}"
        )
    return rows


if __name__ == "__main__":
    main()
