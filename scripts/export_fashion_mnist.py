"""Write the Fashion-MNIST training set as 32x32 PNGs: python scripts/export_fashion_mnist.py data/fashion_mnist"""

import sys
from pathlib import Path

from torchvision import datasets

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
for i, (img, _) in enumerate(datasets.FashionMNIST("data/raw", train=True, download=True)):
    img.resize((32, 32)).save(out / f"{i:05d}.png")
