import csv
import json

import ablate


def _grid(tmp_path):
    path = tmp_path / "grid.json"
    path.write_text(
        json.dumps(
            {
                "base": {"model": {"split_merge_type": "haar"}, "train": {}},
                "grid": {"model.lifting_type": ["revnet", "fixed"]},
                "seeds": [0, 1],
            }
        )
    )
    return path


def test_expand_overrides_base_and_crosses_seeds(tmp_path):
    runs = list(ablate.expand(json.loads(_grid(tmp_path).read_text())))
    assert [r[0] for r in runs] == [
        "lifting_type=revnet_seed0",
        "lifting_type=revnet_seed1",
        "lifting_type=fixed_seed0",
        "lifting_type=fixed_seed1",
    ]
    assert runs[2][1]["model"] == {"split_merge_type": "haar", "lifting_type": "fixed"}


def test_runner_writes_one_csv_and_skips_finished_runs(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(ablate, "test_loader", lambda *a, **k: None)
    monkeypatch.setattr(ablate, "load_denoiser", lambda ckpt: None)
    monkeypatch.setattr(
        ablate, "evaluate_denoiser", lambda *a, **k: [{"t": 0, "PSNR": 1.0}]
    )

    def fake_run(cfg, run_dir, seed):
        run_dir.mkdir(parents=True)
        calls.append(run_dir.name)
        return run_dir / "model.pt"

    monkeypatch.setattr(ablate, "run", fake_run)
    out = tmp_path / "out"

    ablate.main([str(_grid(tmp_path)), "--out", str(out)])
    ablate.main([str(_grid(tmp_path)), "--out", str(out)])

    assert len(calls) == 4  # the second invocation skipped everything
    rows = list(csv.DictReader((out / "results.csv").open()))
    assert len(rows) == 4 and {r["model.lifting_type"] for r in rows} == {
        "revnet",
        "fixed",
    }
