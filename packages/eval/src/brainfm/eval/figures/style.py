"""One look for every figure: ink colours, one accent for the foundation model, saving."""

from pathlib import Path

import matplotlib as mpl

SURFACE = "#ffffff"
INK = "#191919"
MUTED = "#555555"
GRID = "#e6e6e6"
# Chosen to differ in lightness as well as hue, so they survive colour blindness and
# greyscale printing; both are at least 3:1 against the surface (tests check this).
ACCENT = "#0b5cad"  # the foundation model
OTHER = "#949494"  # everything it is compared with
# brain maps: a method's top picks. Shape also differs, so colour is never the only cue.
HIT = "#1e7fe0"  # picked, and in the clinicians' onset zone (sphere)
FALSE_PICK = "#c25e00"  # picked, but outside it (cube)

LABELS = {
    "model": "Universal Brain\nModel",
    "conventional": "Combined\nbaseline",
    "null_conrad": "Spatial null\n(region + density)",
    "spikes": "Spike rate",
    "signal": "Spikes +\nband power",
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


def inline(name: str) -> str:
    """The name on one line, for use inside a phrase; proper nouns keep their capitals."""
    text = label(name).replace("\n", " ")
    return text if name == "model" else text[0].lower() + text[1:]


def save(figure, path: Path, dpi: int = 160, tight: bool = True) -> Path:
    """`tight` crops to the content; slides pass False to keep their exact 16:9 size."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi, bbox_inches="tight" if tight else None)
    mpl.pyplot.close(figure)
    return path
