"""Per-patient 3D brain maps: the clinicians' onset contacts beside each method's scores.

Takes a contact table with `subject`, `x`, `y`, `z` (MNI, metres), `soz` and one score
column per method. The surface is fsaverage's pial surface, drawn see-through so that depth
contacts show; contact positions on it are approximate.
"""

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import nibabel as nib
import numpy as np
import pandas as pd
import pyvista as pv
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, to_rgb

from brainfm.eval import metrics
from brainfm.eval.figures import style

BRAIN = "#c9ccd1"
# camera direction and which way is up
CAMERAS = {"left": ((-1, 0, 0), (0, 0, 1)), "right": ((1, 0, 0), (0, 0, 1)),
           "top": ((0, 0, 1), (0, 1, 0))}  # fmt: skip
Surface = list[tuple[np.ndarray, np.ndarray]]  # (vertices in mm, triangles) per hemisphere


def fsaverage_surface() -> Surface:
    folder = Path(mne.datasets.fetch_fsaverage(verbose=False)) / "surf"
    return [nib.freesurfer.read_geometry(folder / f"{side}.pial") for side in ("lh", "rh")]


def percentile_rank(scores) -> np.ndarray:
    """0 for a patient's lowest contact, 1 for the highest. AUROC depends only on this order."""
    ranks = pd.Series(np.asarray(scores, dtype=float)).rank()
    return ((ranks - 1) / max(len(ranks) - 1, 1)).to_numpy()


def render(
    surface: Surface, xyz_mm: np.ndarray, colours: list, radii: np.ndarray, view: str, size=900
) -> np.ndarray:
    """One view of the contacts inside a see-through brain, as an RGB image."""
    plotter = pv.Plotter(off_screen=True, window_size=(size, int(size * 0.85)))
    plotter.set_background(style.SURFACE)
    plotter.enable_depth_peeling(12)
    for vertices, triangles in surface:
        faces = np.column_stack([np.full(len(triangles), 3), triangles]).ravel()
        plotter.add_mesh(
            pv.PolyData(vertices, faces),
            color=BRAIN,
            opacity=0.16,
            smooth_shading=True,
            specular=0.1,
        )
    for centre, colour, radius in zip(xyz_mm, colours, radii, strict=True):
        plotter.add_mesh(
            pv.Sphere(radius=float(radius), center=centre),
            color=to_rgb(colour),
            smooth_shading=True,
            ambient=0.25,
            specular=0.35,
        )
    points = np.vstack([v for v, _ in surface])
    middle = (points.min(axis=0) + points.max(axis=0)) / 2
    direction, up = CAMERAS[view]
    plotter.camera_position = [middle + 600 * np.array(direction), middle, up]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = 100  # mm from the centre to the top edge, in every view
    image = plotter.screenshot(return_img=True)
    plotter.close()
    return image


def side_of_onset(xyz_mm: np.ndarray, soz: np.ndarray) -> str:
    """The hemisphere with most onset contacts, so that the side view faces them."""
    x = xyz_mm[soz, 0] if soz.any() else xyz_mm[:, 0]
    return "left" if (x < 0).sum() >= (x >= 0).sum() else "right"


def patient_figure(
    contacts: pd.DataFrame,
    subject: str,
    methods: Sequence[str],
    title: str | None = None,
    surface: Surface | None = None,
):
    """Columns: the clinical labels, then each method. Rows: side view and top view."""
    rows = contacts[contacts["subject"] == subject]
    if rows.empty:
        raise ValueError(f"no contacts for {subject}")
    surface = surface or fsaverage_surface()
    xyz = rows[["x", "y", "z"]].to_numpy(float) * 1000
    soz = rows["soz"].to_numpy(bool)
    columns = [
        (
            "Clinicians' onset zone",
            f"{soz.sum()} of {len(soz)} contacts",
            [style.INK if s else style.SURFACE for s in soz],
            np.where(soz, 3.4, 1.9),
        )
    ]
    for method in methods:
        rank = percentile_rank(rows[method])
        auroc = metrics.per_patient(rows, rows[method].to_numpy(), "soz")["auroc"].iloc[0]
        columns.append(
            (
                style.label(method).split("\n(")[0].replace("\n", " "),
                f"AUROC {auroc:.2f}",
                list(style.SCORES(rank)),
                1.7 + 1.7 * rank,
            )
        )
    views = [side_of_onset(xyz, soz), "top"]
    with style.context():
        figure, axes = plt.subplots(
            2, len(columns), figsize=(3.5 * len(columns), 7.4), squeeze=False
        )
        figure.subplots_adjust(left=0.01, right=0.99, top=0.82, bottom=0.1, wspace=0, hspace=0)
        for j, (name, note, colours, radii) in enumerate(columns):
            for i, view in enumerate(views):
                axes[i, j].imshow(render(surface, xyz, colours, radii, view))
                axes[i, j].axis("off")
            box = axes[0, j].get_position()
            middle = (box.x0 + box.x1) / 2
            figure.text(middle, 0.865, name, ha="center", fontsize=13.5, fontweight="bold")
            figure.text(middle, 0.825, note, ha="center", fontsize=13, color=style.MUTED)
        bar = figure.colorbar(
            ScalarMappable(Normalize(0, 1), style.SCORES),
            cax=figure.add_axes((0.33, 0.085, 0.34, 0.022)),
            orientation="horizontal",
            ticks=[0, 1],
        )
        bar.ax.set_xticklabels(["least suspicious", "most suspicious"], fontsize=11)
        bar.outline.set_visible(False)
        figure.text(0.015, 0.955, title or subject, fontsize=18, fontweight="bold")
        figure.text(
            0.015,
            0.005,
            f"Top row: {views[0]} side view. Bottom row: from above. "
            "Scores are ranked within the subject.",
            fontsize=10,
            color=style.MUTED,
        )
    return figure


def choose_patients(
    auroc: pd.DataFrame, reference: str = "model", other: str = "spikes"
) -> pd.DataFrame:
    """Examples picked by a stated rule, from a patients-by-models AUROC table.

    High, middle and low are the patients nearest the 90th, 50th and 10th percentile of the
    reference's AUROC, so that no figure shows only the best case.
    """
    values = auroc[[reference, other]].dropna()
    picked: list[tuple[str, str]] = []
    taken: set[str] = set()

    def take(name: str, order: pd.Series) -> None:
        subject = next(s for s in order.index if s not in taken)
        taken.add(subject)
        picked.append((name, subject))

    for name, q in (("works well", 0.9), ("typical", 0.5), ("works poorly", 0.1)):
        take(name, (values[reference] - values[reference].quantile(q)).abs().sort_values())
    gain = values[reference] - values[other]
    take("largest gain over spikes", gain.sort_values(ascending=False))
    take("largest loss to spikes", gain.sort_values())
    return pd.DataFrame(picked, columns=["case", "subject"])
