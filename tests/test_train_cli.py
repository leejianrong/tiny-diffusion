import json
from pathlib import Path

import pytest

pytest.importorskip("torch")
Image = pytest.importorskip("PIL.Image")

from train import apply_overrides, main  # noqa: E402

SMOKE = Path(__file__).parent.parent / "configs" / "smoke.json"


def test_apply_overrides_parses_json_values():
    cfg = {"Trainer": {"train_num_steps": 1, "folder": "a"}}
    apply_overrides(cfg, ["Trainer.train_num_steps=5", "Trainer.folder=data/x"])
    assert cfg["Trainer"] == {"train_num_steps": 5, "folder": "data/x"}


def test_smoke_config_trains_on_cpu(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    for i in range(100):  # Trainer refuses folders with fewer than 100 images
        Image.effect_noise((32, 32), 50).save(images / f"{i}.png")
    results = tmp_path / "results"

    main([
        str(SMOKE),
        "--set", f"Trainer.folder={images}",
        "--set", f"Trainer.results_folder={results}",
    ])

    assert list(results.glob("model-*.pt"))
    assert json.loads((results / "config.json").read_text())["seed"] == 0
