# tiny-diffusion

Master's-thesis code: diffusion models with a lifting/wavelet-domain denoiser
(`models/lifting_denoiser.py`). Public repo; torch code, CPU is enough for tests.
Trust the code over the docs where they disagree, and fix the docs.

## Commands
- Install: `uv sync --extra cpu` (or `--extra gpu`). Always pass `--extra cpu` to `uv run`
  too: a bare `uv run` re-syncs the env and drops torch.
- Test: `uv run --extra cpu pytest -q` (CPU, about 10 s)
- Train: `uv run --extra cpu python train.py configs/smoke.json --set Trainer.folder=<dir of >=100 images>`
- Lint: `uvx ruff check .` (rules E9 and F only)
- Notebook outputs must be stripped: `uvx nbstripout notebooks/*.ipynb` (CI runs `--verify`)
- `scripts/pre-push` runs all three and mirrors CI; install per the README.

## Gotchas
- `diffusion/` is vendored lucidrains v2.1.1; keep edits minimal and listed in
  `diffusion/UPSTREAM.md`. Ruff ignores F there.
- All split-merge operators are exact tight frames and round-trip (tests in
  `tests/test_models.py`, `docs/splitmerge-invertibility.md`). Changing one invalidates
  trained checkpoints: ask before changing operators. Checkpoints trained before PR #19
  (`haar_redundant`, `learnable`, `dct`) are invalid.
- Loss terms in `denoising/loss.py` are skipped when the model lacks them (no CLISTA, no lifting steps).
- `train_winnet.py` needs `sh scripts/fetch_denoise_data.sh` first (`data/` is git-ignored). Paper
  numbers are not reproduced (`docs/winnet-reproduction.md`); GPU runs need a go-ahead.
- `lifting_type="fixed"` only works with 3 coarse / 9 detail channels (plain Haar RGB).
- Notebooks import from the repo root; run them from there. Some are stale (see
  `notebooks/modified_lucidrains.ipynb`).

## Workflow
- Branch per change, PR to `main`, merge when CI (lint, test) is green. Squash merge.
- Public repo: no force-push, no history rewrite. Never commit data, checkpoints or `.env`.
- No GPU/cloud spend without a go-ahead.
- Work is tracked on the Pandan board `TDF` (`pandan list --board 54`).
