"""Coarse region of each contact, from the fsaverage aparc+aseg atlas (ADR 0011)."""

from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

# Desikan-Killiany indices, the same in both hemispheres (1000+i left, 2000+i right)
_ENTORHINAL, _PARAHIPPOCAMPAL = 6, 16
_TEMPORAL_NEOCORTEX = (1, 7, 9, 15, 30, 33, 34)  # bankssts ... transverse temporal
_HIPPOCAMPUS_AMYGDALA = (17, 18, 53, 54)
_OTHER_GREY = (8, 10, 11, 12, 13, 26, 28, 47, 49, 50, 51, 52, 58, 60)
CORTEX = tuple(h + i for h in (1000, 2000) for i in range(1, 36) if i != 4)
GREY = CORTEX + _HIPPOCAMPUS_AMYGDALA + _OTHER_GREY
REGIONS = ("mesial_temporal", "temporal_neocortex", "other")


def coarse_region(label: int) -> str:
    cortical = label % 1000 if label >= 1000 else None
    if label in _HIPPOCAMPUS_AMYGDALA or cortical in (_ENTORHINAL, _PARAHIPPOCAMPAL):
        return "mesial_temporal"
    return "temporal_neocortex" if cortical in _TEMPORAL_NEOCORTEX else "other"


def nearest_grey(xyz_mm: np.ndarray, volume: np.ndarray, vox2ras_tkr: np.ndarray):
    """Atlas label of the nearest grey-matter voxel and its distance in mm."""
    voxels = np.argwhere(np.isin(volume, GREY))
    centres = nib.affines.apply_affine(vox2ras_tkr, voxels)
    distance, index = cKDTree(centres).query(xyz_mm)
    return volume[tuple(voxels[index].T)].astype(int), distance


def assign(xyz_m: np.ndarray, aparc_aseg: Path):
    """Region names and distances (mm) for contacts given in fsaverage surface RAS, metres."""
    image = nib.load(aparc_aseg)
    labels, distance = nearest_grey(
        np.asarray(xyz_m) * 1000, np.asarray(image.dataobj), image.header.get_vox2ras_tkr()
    )
    return [coarse_region(int(v)) for v in labels], distance
