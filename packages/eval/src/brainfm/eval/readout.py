"""A small non-linear readout with optional attention over time windows (ADR 0014)."""

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from brainfm.eval.probe import mean_auroc


@dataclass
class ReadoutConfig:
    hidden: list[int] = field(default_factory=lambda: [8, 32])
    decays: list[float] = field(default_factory=lambda: [0.01, 0.1, 1.0])
    epochs: int = 30
    lr: float = 0.001
    device: str = "cpu"


class Readout(nn.Module):
    """Takes (windows, contacts, features) and gives one logit per contact.

    With one window there is nothing to attend to and this is a one-hidden-layer network.
    """

    def __init__(self, features: int, hidden: int):
        super().__init__()
        self.encode = nn.Linear(features, hidden)
        self.attend = nn.Linear(hidden, 1)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.tanh(self.encode(x))
        weights = torch.softmax(self.attend(z), dim=0)
        return self.out((weights * z).sum(0)).squeeze(-1)


def fit_predict(train, test, hidden: int, decay: float, cfg: ReadoutConfig, seed: int):
    """Fit on `train`, a list of (inputs, labels) per patient; score each of `test`'s inputs."""
    torch.manual_seed(seed)
    model = Readout(train[0][0].shape[-1], hidden).to(cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=decay)
    contacts = np.mean([len(y) for _, y in train])
    order = np.random.default_rng(seed)
    for _ in range(cfg.epochs):
        for i in order.permutation(len(train)):
            x, y = train[i]
            loss = nn.functional.binary_cross_entropy_with_logits(model(x.float()), y)
            optimizer.zero_grad()
            (loss * len(y) / contacts).backward()
            optimizer.step()
    with torch.no_grad():
        return [model(x.float()).cpu().numpy() for x in test]


def _auroc(bags, subjects, scores) -> float:
    labels = np.concatenate([bags[s][1].cpu().numpy() for s in subjects]).astype(bool)
    groups = np.repeat(subjects, [len(bags[s][1]) for s in subjects])
    return mean_auroc(labels, np.concatenate(scores), groups)


def cross_validate(
    bags: dict, fold: dict[str, int], cfg: ReadoutConfig, seed: int
) -> dict[str, np.ndarray]:
    """Scores per patient from a readout that never saw that patient.

    `bags` maps patient to (inputs, labels): inputs are (windows, contacts, features) on
    `cfg.device`. The other outer folds are the inner folds, as for the linear probe.
    """
    settings = [(h, d) for h in cfg.hidden for d in cfg.decays]
    found = {}
    for held_out in sorted(set(fold.values())):
        train = [s for s in bags if fold[s] != held_out]
        test = [s for s in bags if fold[s] == held_out]
        best, choice = -np.inf, settings[0]
        if len(settings) > 1:
            for hidden, decay in settings:
                inner = {}
                for k in sorted({fold[s] for s in train}):
                    val = [s for s in train if fold[s] == k]
                    fit = [bags[s] for s in train if fold[s] != k]
                    values = fit_predict(fit, [bags[s][0] for s in val], hidden, decay, cfg, seed)
                    inner.update(zip(val, values, strict=True))
                value = _auroc(bags, train, [inner[s] for s in train])
                if value > best:
                    best, choice = value, (hidden, decay)
        values = fit_predict(
            [bags[s] for s in train], [bags[s][0] for s in test], *choice, cfg, seed
        )
        found.update(zip(test, values, strict=True))
    return found
