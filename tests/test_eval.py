import csv
import math

import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from eval import evaluate_denoiser, load_denoiser, write_csv  # noqa: E402
from models.lifting_denoiser import LiftingDenoiser  # noqa: E402

INIT = {
    "input_channels": 3,
    "hidden_channels": 8,
    "num_lifting_steps": 1,
    "latent_channels": 8,
    "do_convert_t_to_sigma": True,
}


def _checkpoint(tmp_path):
    path = tmp_path / "model.pt"
    model = LiftingDenoiser(**INIT)
    model.update_sigmas_t(
        torch.linspace(0.01, 1, 1000)
    )  # training saves sigmas in the state dict
    torch.save({"init_params": INIT, "model_state_dict": model.state_dict()}, path)
    return path


def test_evaluate_checkpoint_writes_metrics_csv(tmp_path):
    model = load_denoiser(_checkpoint(tmp_path))
    clean = torch.rand(8, 3, 32, 32)
    loader = DataLoader(TensorDataset(clean, torch.zeros(8)), batch_size=4)

    rows = evaluate_denoiser(model, loader, levels=(0, 999))
    write_csv(rows, tmp_path / "metrics.csv")

    out = list(csv.DictReader((tmp_path / "metrics.csv").open()))
    assert [r["t"] for r in out] == ["0", "999"]
    # random weights at sigma ~ 1 can legitimately score below 0 dB, so only check it is a number
    assert all(math.isfinite(float(r["PSNR"])) for r in out)
    assert rows[0]["sigma"] < rows[1]["sigma"]


def test_evaluation_is_seeded(tmp_path):
    model = load_denoiser(_checkpoint(tmp_path))
    loader = DataLoader(
        TensorDataset(torch.rand(4, 3, 32, 32), torch.zeros(4)), batch_size=4
    )
    assert evaluate_denoiser(model, loader, levels=(500,)) == evaluate_denoiser(
        model, loader, levels=(500,)
    )
