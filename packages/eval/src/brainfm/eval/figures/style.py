"""One look for every figure: ink colours, one accent for the foundation model, saving."""

from pathlib import Path

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

SURFACE = "#ffffff"
INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
ACCENT = "#257de0"  # the foundation model
OTHER = "#9c9c9c"  # everything it is compared with
# one hue, light to dark: low to high score
SCORES = LinearSegmentedColormap.from_list("scores", ["#cce3fd", "#519ced", "#0e3d7e"])

LABELS = {
    "model": "Foundation model",
    "conventional": "Combined baseline",
    "null_conrad": "Spatial null\n(region + density)",
    "spikes": "Spike rate",
    "bandpower": "Band power",
    "null_position": "Position only",
}

RC = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.family": "sans-serif",
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
}


def context():
    return mpl.rc_context(RC)


def label(name: str) -> str:
    return LABELS.get(name, name)


def save(figure, path: Path, dpi: int = 160, tight: bool = True) -> Path:
    """`tight` crops to the content; slides pass False to keep their exact 16:9 size."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi, bbox_inches="tight" if tight else None)
    mpl.pyplot.close(figure)
    return path
