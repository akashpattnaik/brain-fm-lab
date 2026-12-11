import numpy as np
import pandas as pd
from brainfm.eval import probe


def cohort(n_patients=8, n=40, seed=0):
    """Onset contacts sit near the origin in every patient: a purely spatial effect."""
    rng = np.random.default_rng(seed)
    frames = []
    for p in range(n_patients):
        xyz = rng.uniform(-1, 1, (n, 3))
        soz = np.linalg.norm(xyz, axis=1) < 0.8  # not linear in x, y, z
        frames.append(
            pd.DataFrame(xyz, columns=["x", "y", "z"]).assign(
                subject=f"s{p}", soz=soz, region="other", noise=rng.normal(size=n)
            )
        )
    frame = pd.concat(frames, ignore_index=True)
    return frame, {f"s{p}": p % 4 for p in range(n_patients)}  # two patients per fold


def score(blocks):
    frame, inner = cohort()
    scores = probe.cross_validate(frame, blocks, "soz", inner, [0.1, 10.0], [0.5])
    return probe.mean_auroc(frame.soz.to_numpy(), scores, frame.subject.to_numpy())


def test_rbf_position_model_recovers_a_planted_spatial_effect():
    assert score([("rbf", ["x", "y", "z"])]) > 0.95
    assert score([("linear", ["noise"])]) < 0.65


def test_held_out_labels_do_not_change_their_fold_scores():
    frame, inner = cohort()
    blocks = [("rbf", ["x", "y", "z"]), ("region", ["region"])]
    first = probe.cross_validate(frame, blocks, "soz", inner, [0.1, 10.0], [0.5])
    held_out = frame.subject.isin([s for s, f in inner.items() if f == 0])
    flipped = frame.assign(soz=np.where(held_out, ~frame.soz, frame.soz))
    second = probe.cross_validate(flipped, blocks, "soz", inner, [0.1, 10.0], [0.5])
    mine = held_out.to_numpy()
    assert np.allclose(first[mine], second[mine])


def test_parallel_folds_give_the_same_scores():
    frame, inner = cohort()
    blocks = [("rbf", ["x", "y", "z"])]
    one = probe.cross_validate(frame, blocks, "soz", inner, [0.1, 10.0], [0.5])
    two = probe.cross_validate(frame, blocks, "soz", inner, [0.1, 10.0], [0.5], n_jobs=2)
    assert np.allclose(one, two)
