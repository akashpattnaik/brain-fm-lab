"""Feasibility check: Universal Brain Model on a few HUP patients (plan v3, step 3).

Checks that names and coordinates line up, that the model receives the positions we meant to
give it, that output tokens map back to contacts, and how long embedding takes. It produces no
scientific result and does not look at onset-zone labels.

Usage: uv run python scripts/ubm_feasibility.py [--device cpu mps]
"""

import argparse
import time
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import torch
from universal_brain import load_encoder, load_processor

ROOT = Path("data/hup/ds004100")
REVISION = "dacd78fe5461a94a094c3fbba84858eff74de3a7"  # facebook/universal-brain-base
WINDOW_S = 8.0
PATCHES = 16  # 0.5 s patches per window
POSITION_FACTOR = 4.348  # the tokenizer config scales MNI metres by this


def read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", encoding="utf-8-sig")


def load_recording(edf: Path) -> tuple[mne.io.RawArray, np.ndarray, int]:
    """Good contacts with coordinates, common average referenced, with an MNI montage.

    Returns the recording, positions in metres and the number of good contacts dropped for
    lacking coordinates.
    """
    channels = read_tsv(Path(str(edf).replace("_ieeg.edf", "_channels.tsv")))
    (electrodes_file,) = edf.parent.glob("*_electrodes.tsv")
    electrodes = read_tsv(electrodes_file).set_index("name")
    raw = mne.io.read_raw_edf(edf, preload=True, verbose="error")
    if raw.ch_names != list(channels["name"]):
        raise ValueError(f"{edf.name}: channel names differ from channels.tsv")

    xyz = electrodes[["x", "y", "z"]].apply(pd.to_numeric, errors="coerce")
    good = list(channels.loc[channels["status"] == "good", "name"])
    keep = [n for n in good if n in xyz.index and xyz.loc[n].notna().all()]
    # The sidecar says metres; the values are millimetres.
    positions = xyz.loc[keep].to_numpy(float) / 1000
    if np.abs(positions).max() > 0.12:
        raise ValueError(f"{edf.name}: coordinates are not in millimetres")

    data = raw.get_data(picks=keep)
    data -= data.mean(axis=0)
    types = ["ecog" if "acq-ecog" in electrodes_file.name else "seeg"] * len(keep)
    out = mne.io.RawArray(data, mne.create_info(keep, raw.info["sfreq"], types), verbose="error")
    montage = mne.channels.make_dig_montage(
        ch_pos=dict(zip(keep, positions, strict=True)), coord_frame="mni_tal"
    )
    out.set_montage(montage, verbose="error")
    return out, positions, len(good) - len(keep)


def channel_of_largest_change(base: torch.Tensor, changed: torch.Tensor, n: int) -> int:
    """Which contact's tokens moved most, assuming (contacts, patches) token order."""
    delta = (changed - base).norm(dim=-1)[0]
    return int(delta.reshape(n, PATCHES).mean(1).argmax())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", nargs="+", default=["cpu", "mps"])
    args = parser.parse_args()

    processor = load_processor("base", device="ieeg", revision=REVISION)
    encoder = load_encoder("base", device="ieeg", revision=REVISION, progress=False).eval()
    print("parameters (M):", round(sum(p.numel() for p in encoder.parameters()) / 1e6, 1))

    recordings = sorted(ROOT.glob("sub-*/**/*task-interictal*_ieeg.edf"))
    prepared = {}
    for edf in recordings:
        raw, positions, dropped = load_recording(edf)
        starts = list(np.arange(0, int(raw.times[-1] + 1 / raw.info["sfreq"]) // 8 * 8, 8.0))
        t0 = time.perf_counter()
        inputs = processor(raw, starts=starts, duration=WINDOW_S)
        seconds = time.perf_counter() - t0
        sent = inputs["channel_positions"][0, :, :3].numpy() / POSITION_FACTOR
        error_mm = float(np.abs(sent - positions).max() * 1000)
        if error_mm > 0.1:
            raise ValueError(f"{edf.name}: the model received different positions")
        prepared[edf] = inputs
        print(
            f"{edf.name.split('_')[0]} {edf.name.split('_')[-2]}: {len(raw.ch_names)} contacts "
            f"({dropped} good ones without coordinates), {len(starts)} windows, "
            f"x={tuple(inputs['x'].shape)}, position error {error_mm:.2f} mm, "
            f"preprocess {seconds:.1f}s"
        )

    # Token order: perturb one contact and see whose tokens move most.
    inputs = next(iter(prepared.values()))
    one = {k: v[:1].clone() for k, v in inputs.items()}
    n = one["x"].shape[1]
    with torch.no_grad():
        base = encoder(**one)
        print("tokens per window:", tuple(base.shape), "expected contacts x", PATCHES)
        hits = 0
        probes = [0, n // 3, n // 2, n - 1]
        for contact in probes:
            changed = dict(one, x=one["x"].clone())
            changed["x"][0, contact] = torch.randn_like(changed["x"][0, contact]) * 5
            hits += channel_of_largest_change(base, encoder(**changed), n) == contact
    print(f"token order check: {hits}/{len(probes)} perturbed contacts identified")

    reference = {}
    for device in args.device:
        encoder.to(device)
        total_windows, total_seconds = 0, 0.0
        for edf, inputs in prepared.items():
            t0 = time.perf_counter()
            pooled = []
            with torch.no_grad():
                for i in range(0, len(inputs["x"]), 4):
                    batch = {k: v[i : i + 4].to(device) for k, v in inputs.items()}
                    tokens = encoder(**batch)
                    shape = (len(batch["x"]), batch["x"].shape[1], PATCHES, -1)
                    pooled.append(tokens.reshape(shape).mean(2).cpu())
            embedding = torch.cat(pooled).mean(0)  # (contacts, 768)
            elapsed = time.perf_counter() - t0
            total_windows += len(inputs["x"])
            total_seconds += elapsed
            if not torch.isfinite(embedding).all():
                raise ValueError(f"non-finite embedding on {device}")
            if edf in reference:
                gap = (embedding - reference[edf]).norm() / reference[edf].norm()
                note = f", differs from {args.device[0]} by {gap:.1e}"
            else:
                reference[edf], note = embedding, ""
            print(
                f"  {device} {edf.name.split('_')[0]} {edf.name.split('_')[-2]}: "
                f"{elapsed:.1f}s for {len(inputs['x'])} windows{note}",
                flush=True,
            )
        print(f"{device}: {total_seconds:.0f}s total, {total_seconds / total_windows:.2f}s/window")


if __name__ == "__main__":
    main()
