"""Ways of pooling a subject's 0.5 s tokens over time (ADR 0017).

`tokens` is (times, contacts, features), in order of recording; each function returns
(contacts, features) unless said otherwise.
"""

import numpy as np

TOKEN_S = 0.5
UPPER = 0.95  # percentile of `upper` and of token scores
RARE = 0.05  # share of tokens kept by `rare`


def time_series(windows: np.ndarray) -> np.ndarray:
    """Cached (windows, contacts, steps, features) as (times, contacts, features), in order."""
    w, contacts, steps, features = windows.shape
    return windows.transpose(0, 2, 1, 3).reshape(w * steps, contacts, features)


def upper(tokens: np.ndarray) -> np.ndarray:
    """Each feature's 95th percentile over time."""
    # one contact at a time: the whole array in float32 does not fit comfortably
    return np.stack(
        [
            np.quantile(tokens[:, c].astype(np.float32), UPPER, axis=0)
            for c in range(tokens.shape[1])
        ]
    )


def rare(tokens: np.ndarray) -> np.ndarray:
    """Average of each contact's tokens furthest from the subject's typical token."""
    typical = tokens.mean(axis=(0, 1), dtype=np.float32)
    keep = int(np.ceil(RARE * len(tokens)))
    out = []
    for c in range(tokens.shape[1]):
        values = tokens[:, c].astype(np.float32)
        distance = np.linalg.norm(values - typical, axis=1)
        out.append(values[np.argsort(distance)[-keep:]].mean(axis=0))
    return np.stack(out)


def event_mask(times_s: np.ndarray, n_tokens: int) -> np.ndarray:
    """Tokens of one recording in which any contact has an event."""
    index = (np.asarray(times_s) // TOKEN_S).astype(int)
    mask = np.zeros(n_tokens, dtype=bool)
    mask[index[(index >= 0) & (index < n_tokens)]] = True
    return mask


def upper_scores(tokens: np.ndarray, weights: np.ndarray, chunk: int = 512) -> np.ndarray:
    """(contacts, k): the 95th percentile over time of each token's score under k weight vectors."""
    weights = np.asarray(weights, dtype=np.float32)
    scores = np.concatenate(
        [tokens[i : i + chunk].astype(np.float32) @ weights for i in range(0, len(tokens), chunk)]
    )
    return np.quantile(scores, UPPER, axis=0)
