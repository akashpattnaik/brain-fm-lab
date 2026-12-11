import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from brainfm.eval import run, settings
from omegaconf import OmegaConf
from safetensors.numpy import save_file


def make_derived(root, n_patients=6, n=12):
    """Synthetic tables and caches in the layout of data/derived/hup."""
    rng = np.random.default_rng(0)
    derived = root / "derived"
    for sub in ("tables", "spikes/janca", "bandpower"):
        (derived / sub).mkdir(parents=True)
    contacts, recordings, regions, patients, split = [], [], [], [], {}
    for p in range(n_patients):
        subject, names = f"s{p}", [f"c{i}" for i in range(n)]
        xyz = rng.uniform(-0.05, 0.05, (n, 3))
        contacts.append(
            pd.DataFrame(xyz, columns=["x", "y", "z"]).assign(
                subject=subject, contact=names, order=range(n), included=True, soz=np.arange(n) < 3
            )
        )
        regions.append(pd.DataFrame({"subject": subject, "contact": names, "region": "other"}))
        patients.append({"subject": subject, "implant": "SEEG" if p % 2 else "ECOG"})
        split[subject] = {"inner_fold": p % 3}
        for r in (1, 2):
            name = f"{subject}_run-0{r}"
            recordings.append({"subject": subject, "recording": name, "duration_s": 320.0})
            channel = rng.choice(names, 50, p=np.r_[[0.2] * 3, [0.4 / 9] * 9])
            pd.DataFrame({"channel": channel, "time_s": rng.uniform(0, 320, 50)}).to_parquet(
                derived / "spikes" / "janca" / f"{name}.parquet"
            )
            power = rng.normal(size=(40, n, 6)).astype("float32")
            save_file(
                {"power": power},
                derived / "bandpower" / f"{name}.safetensors",
                metadata={"contacts": json.dumps(names)},
            )
    pd.concat(contacts).to_parquet(derived / "tables" / "contacts.parquet")
    pd.DataFrame(recordings).to_parquet(derived / "tables" / "recordings.parquet")
    pd.DataFrame(patients).to_parquet(derived / "tables" / "patients.parquet")
    pd.concat(regions).to_parquet(derived / "regions.parquet")
    (root / "split.json").write_text(json.dumps({"patients": split}))


def test_run_end_to_end(tmp_path, monkeypatch, pytestconfig):
    make_derived(tmp_path)
    conf = pytestconfig.rootpath / "conf"
    cfg = OmegaConf.create(
        {
            "seed": 0,
            "dataset": OmegaConf.load(conf / "dataset" / "hup.yaml"),
            "preprocess": OmegaConf.load(conf / "preprocess" / "car.yaml"),
            "detector": OmegaConf.load(conf / "detector" / "janca.yaml"),
            "experiment": OmegaConf.load(conf / "experiment" / "smoke.yaml"),
        }
    )
    cfg.dataset.derived, cfg.dataset.split = "derived", "split.json"
    cfg.experiment.out, cfg.experiment.wandb = "out", "disabled"
    monkeypatch.setattr(run.tracking, "provenance", lambda root: {})
    settings.write_settings(cfg, tmp_path / "derived")
    saved = tmp_path / "conf" / "experiment" / "smoke.yaml"
    saved.parent.mkdir(parents=True)
    OmegaConf.save(cfg.experiment, saved)
    summary = run.run(cfg, tmp_path)
    assert set(run.MODELS) <= set(summary.model)
    spikes = summary.query("model == 'spikes' and implant == 'all' and metric == 'auroc'")
    assert (spikes["mean"] > 0.7).all()
    assert (tmp_path / "out" / "smoke-per-patient.csv").exists()
    seeds = pd.read_csv(tmp_path / "out" / "smoke-seeds.csv").set_index(["pooling", "model"])
    assert seeds.loc[("all", "null_position"), "size"] == 2
    assert seeds.loc[("all", "bandpower"), "size"] == 1


@pytest.mark.parametrize("change", [{"max_patients": 3}, {"cs": [1.0]}, None])
def test_changed_or_stale_runs_stay_out_of_committed_results(tmp_path, monkeypatch, change):
    saved = {"name": "baselines", "max_patients": 0, "cs": [0.1], "wandb": "online"}
    (tmp_path / "conf" / "experiment").mkdir(parents=True)
    OmegaConf.save(OmegaConf.create(saved), tmp_path / "conf" / "experiment" / "baselines.yaml")
    fake = SimpleNamespace(run=SimpleNamespace(dir="run-folder"))
    monkeypatch.setattr(run.hydra.core.hydra_config.HydraConfig, "get", lambda: fake)
    exp = SimpleNamespace(name="baselines", out="out")
    cfg = OmegaConf.create({"experiment": {**saved, **(change or {})}})
    record = {} if change else {"stale_stages": ["hup_features"]}
    assert run.output_dir(tmp_path, cfg, exp, record) == Path("run-folder")
    clean = OmegaConf.create({"experiment": saved})
    assert run.output_dir(tmp_path, clean, exp, {}) == tmp_path / "out"
