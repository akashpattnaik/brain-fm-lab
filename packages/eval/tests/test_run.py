import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from brainfm.eval import run, settings
from omegaconf import OmegaConf
from omegaconf.errors import ConfigKeyError
from safetensors.numpy import save_file


def make_derived(root, n_patients=6, n=12):
    """Synthetic tables and caches in the layout of data/derived/hup."""
    rng = np.random.default_rng(0)
    derived = root / "derived"
    variants = ["pretrained", "blank_position", "shuffled_position"]
    variants += [f"untrained_{s}" for s in (0, 1, 2)]
    for sub in ("tables", "spikes/janca", "bandpower", *[f"embeddings/{v}" for v in variants]):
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
        split[subject] = {"folds": [p % 3, (p + 1) % 3, (p // 2) % 3]}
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
            for variant in variants:
                values = rng.normal(size=(40, n, 4)).astype("float16")
                if variant == "pretrained":  # carries the label
                    values[:, :3] += 3
                save_file(
                    {"embedding": values},
                    derived / "embeddings" / variant / f"{name}.safetensors",
                    metadata={"contacts": json.dumps(names)},
                )
    pd.concat(contacts).to_parquet(derived / "tables" / "contacts.parquet")
    pd.DataFrame(recordings).to_parquet(derived / "tables" / "recordings.parquet")
    pd.DataFrame(patients).to_parquet(derived / "tables" / "patients.parquet")
    pd.concat(regions).to_parquet(derived / "regions.parquet")
    model = OmegaConf.load(Path(__file__).parents[3] / "conf" / "model" / "ubm_base.yaml")
    built = {"revision": model.revision, "variants": variants, "window_s": 8.0}
    (derived / "embeddings" / "settings.json").write_text(json.dumps(built))
    (root / "split.json").write_text(json.dumps({"patients": split}))


def set_hydra(monkeypatch, typed):
    fake = SimpleNamespace(
        run=SimpleNamespace(dir="run-folder"), overrides=SimpleNamespace(task=typed)
    )
    monkeypatch.setattr(run.hydra.core.hydra_config.HydraConfig, "get", lambda: fake)


def test_an_experiment_cannot_set_its_own_seeds(pytestconfig):
    experiment = OmegaConf.load(pytestconfig.rootpath / "conf" / "experiment" / "baselines.yaml")
    experiment.seeds = [7, 8, 9]
    with pytest.raises(ConfigKeyError):
        OmegaConf.merge(OmegaConf.structured(run.ExperimentConfig), experiment)


def test_run_end_to_end(tmp_path, monkeypatch, pytestconfig):
    make_derived(tmp_path)
    conf = pytestconfig.rootpath / "conf"
    cfg = OmegaConf.create(
        {
            "seeds": OmegaConf.load(conf / "config.yaml").seeds,
            "dataset": OmegaConf.load(conf / "dataset" / "hup.yaml"),
            "preprocess": OmegaConf.load(conf / "preprocess" / "car.yaml"),
            "detector": OmegaConf.load(conf / "detector" / "janca.yaml"),
            "experiment": OmegaConf.load(conf / "experiment" / "smoke.yaml"),
        }
    )
    cfg.dataset.derived, cfg.dataset.split = "derived", "split.json"
    cfg.experiment.out, cfg.experiment.wandb = "out", "disabled"
    monkeypatch.setattr(run.tracking, "provenance", lambda root, results: {})
    set_hydra(monkeypatch, [])
    settings.write_settings(cfg, tmp_path / "derived")
    summary = run.run(cfg, tmp_path)
    assert set(run.MODELS) <= set(summary.model)
    spikes = summary.query("model == 'spikes' and implant == 'all' and metric == 'auroc'")
    assert (spikes["mean"] > 0.7).all()
    assert (tmp_path / "out" / "smoke-per-patient.csv").exists()
    ranges = pd.read_csv(tmp_path / "out" / "smoke-repeats.csv").set_index(["pooling", "model"])
    assert ranges.loc[("all", "null_position"), "size"] == 3
    assert ranges.loc[("all", "bandpower"), "size"] == 3


@pytest.mark.parametrize(
    ("typed", "record"),
    [
        (["experiment=baselines", "dataset.label=resected"], {}),
        (["experiment=baselines", "experiment.name=other"], {}),
        (["experiment=baselines", "+detector.threshold=5"], {}),
        (["experiment=baselines"], {"git_dirty": True}),
        (["experiment=baselines"], {"stale_stages": ["hup_features"]}),
    ],
)
def test_other_runs_stay_out_of_committed_results(tmp_path, monkeypatch, typed, record):
    set_hydra(monkeypatch, typed)
    exp = SimpleNamespace(out="out")
    assert run.output_dir(tmp_path, exp, record) == Path("run-folder")


def test_committed_experiment_writes_to_the_results_folder(tmp_path, monkeypatch):
    set_hydra(monkeypatch, ["experiment=baselines", "compute=colab", "experiment.wandb=offline"])
    assert run.output_dir(tmp_path, SimpleNamespace(out="out"), {}) == tmp_path / "out"


def test_model_experiment_end_to_end(tmp_path, monkeypatch, pytestconfig):
    make_derived(tmp_path)
    conf = pytestconfig.rootpath / "conf"
    cfg = OmegaConf.create(
        {
            "seeds": [0, 1, 2],
            "dataset": OmegaConf.load(conf / "dataset" / "hup.yaml"),
            "preprocess": OmegaConf.load(conf / "preprocess" / "car.yaml"),
            "detector": OmegaConf.load(conf / "detector" / "janca.yaml"),
            "model": OmegaConf.load(conf / "model" / "ubm_base.yaml"),
            "experiment": OmegaConf.load(conf / "experiment" / "model.yaml"),
        }
    )
    cfg.dataset.derived, cfg.dataset.split = "derived", "split.json"
    exp = cfg.experiment
    exp.out, exp.wandb, exp.bootstrap, exp.n_jobs = "out", "disabled", 100, 1
    exp.cs, exp.gammas = [0.1], [0.5]
    monkeypatch.setattr(run.tracking, "provenance", lambda root, results: {})
    set_hydra(monkeypatch, [])
    settings.write_settings(cfg, tmp_path / "derived")
    summary = run.run(cfg, tmp_path)
    rows = summary.query("implant == 'all' and metric == 'auroc'").set_index(["pooling", "model"])
    for pooling in ("all", "first5", "meanstd"):
        assert rows.loc[(pooling, "null_position+model - null_position"), "mean"] > 0.1
    assert rows.loc[("all", "model - model@untrained"), "mean"] > 0.1
    assert ("first5", "model@untrained") not in rows.index


def test_conventional_baseline_combines_the_classical_features():
    columns = [c for _, names in run.MODELS["conventional"] for c in names]
    assert columns[:3] == ["region", "density", "spike_z"]
    assert len(columns) == 3 + 6  # region becomes 3 inputs: 11 in all


def test_readout_experiment_end_to_end(tmp_path, monkeypatch, pytestconfig):
    make_derived(tmp_path)
    conf = pytestconfig.rootpath / "conf"
    cfg = OmegaConf.create(
        {
            "seeds": [0, 1, 2],
            "dataset": OmegaConf.load(conf / "dataset" / "hup.yaml"),
            "preprocess": OmegaConf.load(conf / "preprocess" / "car.yaml"),
            "detector": OmegaConf.load(conf / "detector" / "janca.yaml"),
            "model": OmegaConf.load(conf / "model" / "ubm_base.yaml"),
            "experiment": OmegaConf.load(conf / "experiment" / "readout.yaml"),
        }
    )
    cfg.dataset.derived, cfg.dataset.split = "derived", "split.json"
    exp = cfg.experiment
    exp.out, exp.wandb, exp.bootstrap, exp.n_jobs = "out", "disabled", 100, 1
    exp.cs = [0.1]
    exp.readout = {"hidden": [4], "decays": [0.1], "epochs": 20, "lr": 0.02, "device": "cpu"}
    monkeypatch.setattr(run.tracking, "provenance", lambda root, results: {})
    set_hydra(monkeypatch, [])
    settings.write_settings(cfg, tmp_path / "derived")
    summary = run.run(cfg, tmp_path)
    rows = summary.query("implant == 'all' and metric == 'auroc'").set_index("model")
    for name in run.READOUTS:
        assert name in rows.index
    assert rows.loc["model_attention", "mean"] > 0.8


def test_shuffled_labels_keep_each_patients_count():
    frame = pd.DataFrame({"subject": ["a"] * 50 + ["b"] * 50, "soz": [True] * 5 + [False] * 95})
    out = run.shuffle_within_patient(frame, "soz", seed=0)
    assert out.groupby("subject")["soz"].sum().to_dict() == {"a": 5, "b": 0}
    assert not out["soz"].equals(frame["soz"])
    assert frame["soz"][:5].all()  # the input is left alone
