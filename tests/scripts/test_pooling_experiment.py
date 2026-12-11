import numpy as np
import pandas as pd


def cohort(seed=0):
    """Six subjects; onset contacts differ in feature 0."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(6):
        for i in range(10):
            soz = i < 3
            values = rng.normal(0, 0.3, 3) + np.array([2.0 * soz, 0, 0])
            rows.append((f"s{s}", soz, soz * 1.0, *values))
    columns = ["subject", "soz", "spike_z", "pretrained|0", "pretrained|1", "pretrained|2"]
    frame = pd.DataFrame(rows, columns=columns)
    row_fold = np.array([int(s[1]) % 3 for s in frame["subject"]])
    return frame, row_fold


def test_token_score_ranks_a_subject_by_the_upper_tail_of_its_tokens(load_script):
    module = load_script("pooling_experiment")
    frame, row_fold = cohort()
    tokens = {}
    for s, rows in frame.groupby("subject"):
        t = np.zeros((40, 10, 3), dtype=np.float16)
        t[:4, rows["soz"].to_numpy()] = [5, 0, 0]  # a brief burst on onset contacts
        tokens[s] = t
    raw = {s: np.ones(3) for s in tokens}
    scores = module.token_score(frame, "soz", row_fold, [0.1, 1.0], raw, tokens.__getitem__)
    assert np.isfinite(scores).all()
    assert module.mean_auroc(frame["soz"].to_numpy(), scores, frame["subject"].to_numpy()) == 1


def test_stacked_scores_every_contact_from_other_subjects(load_script):
    module = load_script("pooling_experiment")
    frame, row_fold = cohort()
    scores = module.stacked(frame, "soz", row_fold, [0.1, 1.0])
    assert np.isfinite(scores).all()
    assert module.mean_auroc(frame["soz"].to_numpy(), scores, frame["subject"].to_numpy()) > 0.95


def test_summarise_reports_differences_by_implant(load_script):
    module = load_script("pooling_experiment")
    methods = ["mean", "upper", "rare", "event_locked", "token_score", "spikes"]
    methods += ["conventional", "mean+spike_rate"]
    per = pd.DataFrame(
        [(m, s, 0.8 if m == "upper" else 0.7, 0.4) for m in methods for s in "abcd"],
        columns=["method", "subject", "auroc", "average_precision"],
    )
    implant = pd.Series(["seeg", "seeg", "ecog", "ecog"], index=list("abcd"))
    table = module.summarise(per, implant, 100).set_index(["implant", "method", "metric"])
    assert np.isclose(table.loc[("ecog", "upper - mean", "auroc"), "mean"], 0.1)
