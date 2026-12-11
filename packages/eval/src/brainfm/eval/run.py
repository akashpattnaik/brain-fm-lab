"""Run an experiment: `python -m brainfm.eval.run experiment=smoke|baselines`."""

import json
from dataclasses import dataclass
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf
from scipy.stats import spearmanr

from brainfm.data.config import dataset_config
from brainfm.eval import metrics, tracking
from brainfm.eval.features import (
    BAND_COLUMNS,
    WINDOW_S,
    contact_features,
    embedding_columns,
    events_in_windows,
)
from brainfm.eval.probe import cross_validate
from brainfm.eval.settings import check_embeddings, check_settings
from brainfm.eval.spikes.rate import spike_rate

POSITION = ("rbf", ["x", "y", "z"])
SPIKES = ("linear", ["spike_z"])
POWER = ("linear", BAND_COLUMNS)
CONRAD = [("region", ["region"]), ("linear", ["density"])]
MODELS = {
    "null_conrad": CONRAD,
    "null_conrad_l2": CONRAD,
    "null_position": [POSITION],
    "spikes": [SPIKES],
    "bandpower": [POWER],
    "null_position+spikes": [POSITION, SPIKES],
    "null_position+bandpower": [POSITION, POWER],
    "conventional": [*CONRAD, SPIKES, POWER],  # ADR 0013
}
COMPARISONS = (
    ("null_position+spikes", "null_position"),
    ("null_position+bandpower", "null_position"),
    ("null_position", "null_conrad"),
    ("null_conrad_l2", "null_conrad"),
    # ADR 0012, in order: primary, required with it, key secondary
    ("null_position+model", "null_position"),
    ("null_conrad+model", "null_conrad"),
    ("null_conrad+model", "null_conrad_l2"),
    ("null_position+spikes+model", "null_position+spikes"),
    # exploratory: the controls
    ("model", "model@blank_position"),
    ("model", "model@shuffled_position"),
    ("model", "model@untrained"),
    ("null_position+model", "null_position+model@blank_position"),
    ("null_position+model", "null_position+model@shuffled_position"),
    ("null_position+model", "null_position+model@untrained"),
    # ADR 0013, exploratory: head to head
    ("model", "conventional"),
    ("model", "null_conrad"),
    ("model", "spikes"),
    ("model", "bandpower"),
    ("model", "null_position"),
    ("conventional", "null_conrad"),
)


@dataclass
class ExperimentConfig:
    name: str
    models: list[str]  # run with every pooling
    extra_models: list[str]  # run with "all" pooling only (controls)
    poolings: list[str]
    cs: list[float]
    gammas: list[float]
    n_jobs: int  # folds fitted in parallel; does not change results
    max_patients: int  # 0 means every eligible patient
    bootstrap: int
    wandb: str
    out: str  # folder for the result tables; empty keeps them in the run folder


def variant_of(part: str, seed: int) -> str:
    """The embedding cache a "model[@control]" part uses in the repeat with this seed."""
    variant = part.partition("@")[2] or "pretrained"
    return f"untrained_{seed}" if variant == "untrained" else variant


def blocks_for(name: str, frame: pd.DataFrame, seed: int) -> list:
    """Feature blocks of a model name such as "null_position+spikes+model@untrained"."""
    blocks = []
    for part in name.split("+"):
        if part.startswith("model"):
            columns = embedding_columns(frame, variant_of(part, seed))
            if not columns:
                raise ValueError(f"no embeddings loaded for {part}")
            blocks.append(("linear", columns))
        else:
            blocks.extend(MODELS[part])
    return blocks


def variants_needed(names: list[str], seeds: list[int]) -> tuple[str, ...]:
    parts = [p for name in names for p in name.split("+") if p.startswith("model")]
    return tuple(dict.fromkeys(variant_of(p, s) for p in parts for s in seeds))


def evaluate(
    frame: pd.DataFrame, name: str, folds: dict, label: str, exp, seeds: list[int]
) -> pd.DataFrame:
    """Per-patient metrics, one set per split repeat. `folds` maps patient to a fold per repeat."""
    # The Conrad null alone is unpenalised, as published.
    cs = [np.inf] if name == "null_conrad" else exp.cs
    repeats = len(next(iter(folds.values())))
    if len(seeds) < repeats:
        raise ValueError("need one seed per split repeat")
    tables = []
    for r in range(repeats):
        fold = {s: f[r] for s, f in folds.items()}
        blocks = blocks_for(name, frame, seeds[r])
        scores = cross_validate(
            frame, blocks, label, fold, cs, exp.gammas, seeds[r], n_jobs=exp.n_jobs
        )
        tables.append(metrics.per_patient(frame, scores, label).assign(repeat=r))
    return pd.concat(tables, ignore_index=True)


def over_repeats(results: pd.DataFrame) -> pd.DataFrame:
    """A patient's metric is the mean over split repeats."""
    keys = ["pooling", "model", "subject"]
    return results.groupby(keys, sort=False, as_index=False)[
        ["auroc", "average_precision", "prevalence"]
    ].mean()


def summarise(results: pd.DataFrame, patients: pd.DataFrame, n: int) -> pd.DataFrame:
    """Mean and interval per model, pooling and implant, then the paired comparisons."""
    results = over_repeats(results).merge(patients[["subject", "implant"]], on="subject")
    rows = []
    for implant in ("all", "SEEG", "ECOG"):
        part = results if implant == "all" else results[results["implant"] == implant]
        for (pooling, model), group in part.groupby(["pooling", "model"], sort=False):
            for metric in ("auroc", "average_precision"):
                mean, low, high = metrics.bootstrap_mean(group[metric], n)
                rows.append((pooling, implant, model, metric, len(group), mean, low, high, np.nan))
        for pooling, group in part.groupby("pooling", sort=False):
            wide = group.pivot(index="subject", columns="model", values="auroc")
            for a, b in COMPARISONS:
                if {a, b} <= set(wide):
                    diff = (wide[a] - wide[b]).to_numpy()
                    mean, low, high = metrics.bootstrap_mean(diff, n)
                    gain = metrics.smallest_detectable_gain(diff)
                    rows.append(
                        (pooling, implant, f"{a} - {b}", "auroc", len(diff), mean, low, high, gain)
                    )
    columns = ["pooling", "implant", "model", "metric", "patients", "mean", "low", "high"]
    return pd.DataFrame(rows, columns=[*columns, "detectable_gain"])


def repeat_ranges(results: pd.DataFrame) -> pd.DataFrame:
    """Lowest and highest cohort-mean AUROC across split repeats."""
    means = results.groupby(["pooling", "model", "repeat"], sort=False)["auroc"].mean()
    return means.groupby(["pooling", "model"], sort=False).agg(["min", "max", "size"]).reset_index()


def rate_stability(derived: Path, subjects: list[str]) -> pd.DataFrame:
    """Spearman correlation of contact spike rates between a patient's first two recordings."""
    contacts = pd.read_parquet(derived / "tables" / "contacts.parquet")
    recordings = pd.read_parquet(derived / "tables" / "recordings.parquet")
    rows = []
    for subject in subjects:
        runs = recordings[recordings["subject"] == subject].sort_values("recording").iloc[:2]
        if len(runs) < 2:
            continue
        names = list(contacts[(contacts["subject"] == subject) & contacts["included"]]["contact"])
        rates = []
        for r in runs.itertuples():
            windows = int(r.duration_s // WINDOW_S)
            found = events_in_windows(derived, r.recording, windows)
            rates.append(spike_rate(found, names, windows * WINDOW_S))
        if min(r.nunique() for r in rates) > 1:
            rows.append({"subject": subject, "spearman": spearmanr(*rates).statistic})
    return pd.DataFrame(rows, columns=["subject", "spearman"])


ALLOWED_OVERRIDES = {"experiment", "compute", "experiment.wandb"}


def output_dir(root: Path, exp: ExperimentConfig, record: dict) -> Path:
    """The committed results folder, only for a committed configuration on current data.

    Any other command-line override, uncommitted code or stale data sends results to the run
    folder instead.
    """
    hydra_cfg = hydra.core.hydra_config.HydraConfig.get()
    if exp.out:
        typed = [o for o in hydra_cfg.overrides.task if o.split("=")[0] not in ALLOWED_OVERRIDES]
        reasons = [f"overrides {typed}"] if typed else []
        if record.get("git_dirty"):
            reasons.append("uncommitted changes")
        if record.get("stale_stages"):
            reasons.append(f"stale data {record['stale_stages']}")
        if not reasons:
            return root / exp.out
        print(f"not writing to {exp.out}: {'; '.join(reasons)}")
    return Path(hydra_cfg.run.dir)


def run(cfg: DictConfig, root: Path) -> pd.DataFrame:
    # before any result file changes the work tree
    record = tracking.provenance(root, results="docs/benchmarks")
    data = dataset_config(cfg.dataset)
    exp = OmegaConf.to_object(
        OmegaConf.merge(OmegaConf.structured(ExperimentConfig), cfg.experiment)
    )
    derived = root / data.derived
    check_settings(cfg, derived)
    out = output_dir(root, exp, record)  # fail early, not after fitting
    manifest = json.loads((root / data.split).read_text())
    subjects = sorted(manifest["patients"])
    if exp.max_patients:
        subjects = subjects[: exp.max_patients]
    folds = {s: manifest["patients"][s]["folds"] for s in subjects}
    patients = pd.read_parquet(derived / "tables" / "patients.parquet")

    results = []
    seeds = list(cfg.seeds)
    for pooling in exp.poolings:
        names = exp.models + (exp.extra_models if pooling == "all" else [])
        variants = variants_needed(names, seeds)
        if variants:
            check_embeddings(cfg, derived)
        frame = contact_features(derived, pooling, subjects, variants)
        # raw ranking by spike rate, with no classifier
        raw = metrics.per_patient(frame, frame["spike_rate"].to_numpy(), data.label)
        results.append(raw.assign(model="spike_rate_raw", pooling=pooling, repeat=0))
        for name in names:
            table = evaluate(frame, name, folds, data.label, exp, seeds)
            results.append(table.assign(model=name, pooling=pooling))
            print(f"{pooling} {name}: AUROC {table.auroc.mean():.3f}", flush=True)
    results = pd.concat(results, ignore_index=True)
    summary = summarise(results, patients, exp.bootstrap)
    ranges = repeat_ranges(results)
    stability = rate_stability(derived, subjects)

    out.mkdir(parents=True, exist_ok=True)
    results.to_csv(out / f"{exp.name}-per-patient.csv", index=False, float_format="%.4f")
    summary.to_csv(out / f"{exp.name}-summary.csv", index=False, float_format="%.4f")
    ranges.to_csv(out / f"{exp.name}-repeats.csv", index=False, float_format="%.4f")

    overall = summary[(summary["implant"] == "all") & (summary["metric"] == "auroc")]
    flat = {f"{r.pooling}/{r.model}/auroc": r.mean for r in overall.itertuples(index=False)}
    if len(stability):
        flat["spike_rate_stability_median"] = float(stability["spearman"].median())
    config = {
        **OmegaConf.to_container(cfg, resolve=True),
        **record,
        "n_patients": len(subjects),
    }
    url = tracking.log_run(
        config,
        flat,
        {"summary": summary, "per_patient": results, "repeats": ranges, "stability": stability},
        exp.wandb,
    )
    print(overall.drop(columns=["implant", "metric"]).round(3).to_string(index=False))
    print("spike rate stability (median Spearman):", flat.get("spike_rate_stability_median"))
    print("run:", url)
    return summary


@hydra.main(version_base=None, config_path="../../../../../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    run(cfg, Path(hydra.utils.get_original_cwd()))


if __name__ == "__main__":
    main()
