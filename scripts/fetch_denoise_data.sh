#!/bin/sh
# Fetch the denoising datasets used by train_winnet.py into data/denoise/ (or $1):
# Train400 and Set12 from SaoYan/DnCNN-PyTorch, BSD68 from cszn/DnCNN (public GitHub repos).
set -e
dest="${1:-data/denoise}"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
git clone -q --depth 1 https://github.com/SaoYan/DnCNN-PyTorch "$tmp/saoyan"
git clone -q --depth 1 --filter=blob:none --sparse https://github.com/cszn/DnCNN "$tmp/cszn"
git -C "$tmp/cszn" sparse-checkout set testsets/BSD68
mkdir -p "$dest"
cp -r "$tmp/saoyan/data/train" "$dest/train400"
cp -r "$tmp/saoyan/data/Set12" "$dest/set12"
cp -r "$tmp/cszn/testsets/BSD68" "$dest/bsd68"
ls "$dest/train400" | wc -l | xargs echo "train400 images:"
