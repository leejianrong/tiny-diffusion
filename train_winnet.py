"""Train and evaluate a WINNet (or DnCNN baseline) grayscale denoiser at one noise level on CPU.

    uv run --extra cpu python train_winnet.py --out runs/winnet_s25 --sigma 25 --steps 3000
    uv run --extra cpu python train_winnet.py --out runs/winnet_s25 --eval-only

Data (not in git): data/denoise/{train400,set12,bsd68}/*.png, see README. Images are kept in
[0, 255], as in the paper; sigma is in the same units.
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from denoising.evaluate import calculate_psnr
from models.winnet.winnet import WINNet

DATA = Path("data/denoise")


def load_gray(folder: Path) -> list[torch.Tensor]:
    return [
        torch.from_numpy(np.array(Image.open(f).convert("L"), dtype=np.float32))[None]
        for f in sorted(folder.glob("*.png"))
    ]


def sample_patches(images, batch, size, rng):
    out = []
    for _ in range(batch):
        img = images[rng.randrange(len(images))]
        i = rng.randrange(img.shape[1] - size + 1)
        j = rng.randrange(img.shape[2] - size + 1)
        patch = img[:, i : i + size, j : j + size]
        if rng.random() < 0.5:
            patch = patch.flip(-1)
        out.append(patch)
    return torch.stack(out)


class DnCNN(nn.Module):
    """DnCNN-S baseline (Zhang et al. 2017): residual CNN, 17 layers, 64 channels, BatchNorm."""

    def __init__(self, layers=17, width=64):
        super().__init__()
        body = [nn.Conv2d(1, width, 3, padding=1), nn.ReLU()]
        for _ in range(layers - 2):
            body += [
                nn.Conv2d(width, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(),
            ]
        body.append(nn.Conv2d(width, 1, 3, padding=1))
        self.body = nn.Sequential(*body)

    def forward(self, y, sigma=None):
        return y - self.body(y)


def build(args):
    if args.model == "dncnn":
        return DnCNN(args.dncnn_layers, args.width)
    return WINNet(
        args.scales,
        pairs=args.pairs,
        width=args.width,
        blocks=args.blocks,
        clista_channels=args.clista_channels,
    )


@torch.no_grad()
def evaluate(model, images, sigma, seed=0):
    """Mean PSNR (dB) over full images, noise drawn from a fixed seed."""
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    total = 0.0
    for img in images:
        x = img[None]
        y = x + torch.randn(x.shape, generator=gen) * sigma
        pred = model(y, torch.full((1,), sigma)).clamp(0, 255)
        total += calculate_psnr(pred, x, max_val=255.0).item()
    return total / len(images)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", choices=["winnet", "dncnn"], default="winnet")
    ap.add_argument("--scales", type=int, default=1)
    ap.add_argument(
        "--pairs", type=int, default=4, help="WINNet lifting pairs M (paper: 4)"
    )
    ap.add_argument(
        "--blocks", type=int, default=4, help="PUNet residual blocks J (paper: 4)"
    )
    ap.add_argument(
        "--width", type=int, default=32, help="PUNet channels (paper: 32); DnCNN width"
    )
    ap.add_argument(
        "--clista-channels", type=int, default=64, help="CLISTA channels (paper: 64)"
    )
    ap.add_argument("--dncnn-layers", type=int, default=17)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--sigma", type=float, default=25.0)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patch", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument(
        "--lambda-o",
        type=float,
        default=10.0,
        help="orthogonal loss weight (paper: 10)",
    )
    ap.add_argument(
        "--lambda-s",
        type=float,
        default=0.0,
        help="spectral norm loss weight (paper: 0.1)",
    )
    ap.add_argument(
        "--sn-every",
        type=int,
        default=10,
        help="add the spectral norm loss every N steps",
    )
    ap.add_argument(
        "--zero-init-lifting", action="store_true", help="PUNet output convs start at 0"
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--max-test-images", type=int, default=None)
    args = ap.parse_args(argv)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.threads:
        torch.set_num_threads(args.threads)
    model = build(args)
    if args.zero_init_lifting:
        for linn in model.linns:
            for net in (*linn.predict, *linn.update):
                torch.nn.init.zeros_(net.conv_out.weight)
                torch.nn.init.zeros_(net.conv_out.bias)
    n_params = sum(p.numel() for p in model.parameters())
    ckpt = args.out / "model.pt"

    if args.eval_only:
        model.load_state_dict(torch.load(ckpt))
    else:
        train = load_gray(DATA / "train400")
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
        # paper: lr 1e-3 -> 1e-4 at epoch 30 of 50, i.e. after 60% of training
        sched = torch.optim.lr_scheduler.MultiStepLR(
            opt, [int(0.6 * args.steps)], gamma=0.1
        )
        model.train()
        t0 = time.time()
        for step in range(1, args.steps + 1):
            x = sample_patches(train, args.batch, args.patch, rng)
            y = x + torch.randn_like(x) * args.sigma
            pred = model(y, torch.full((args.batch,), args.sigma))
            loss = ((pred - x) ** 2).sum() / (2 * args.batch)  # paper eq. 19
            if args.model == "winnet" and args.lambda_o:
                loss = loss + args.lambda_o * model.orthogonality_loss()
            if args.model == "winnet" and args.lambda_s and step % args.sn_every == 0:
                loss = loss + args.lambda_s * model.spectral_norm_loss()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if step % 50 == 0 or step == args.steps:
                print(
                    f"step {step}/{args.steps} loss {loss.item():.1f} "
                    f"{step * args.batch / (time.time() - t0):.1f} patches/s",
                    flush=True,
                )
        torch.save(model.state_dict(), ckpt)

    results = {"args": {k: str(v) for k, v in vars(args).items()}, "params": n_params}
    for name in ("set12", "bsd68"):
        images = load_gray(DATA / name)[: args.max_test_images]
        results[f"{name}_psnr"] = evaluate(model, images, args.sigma)
        noisy = sum(
            calculate_psnr(
                i[None] + torch.randn(1, *i.shape) * args.sigma, i[None], 255.0
            ).item()
            for i in images
        ) / len(images)
        results[f"{name}_noisy_psnr"] = noisy
    (args.out / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
