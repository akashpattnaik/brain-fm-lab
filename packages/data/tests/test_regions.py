import nibabel as nib
import numpy as np
from brainfm.data import regions


def test_coarse_regions():
    assert regions.coarse_region(17) == "mesial_temporal"  # left hippocampus
    assert regions.coarse_region(2006) == "mesial_temporal"  # right entorhinal
    assert regions.coarse_region(1030) == "temporal_neocortex"
    assert regions.coarse_region(2028) == "other"  # superior frontal
    assert regions.coarse_region(10) == "other"  # thalamus


def test_assign_takes_the_nearest_grey_voxel(tmp_path):
    volume = np.zeros((10, 10, 10), dtype=np.int32)
    volume[2, 2, 2], volume[8, 8, 8], volume[5, 5, 5] = 17, 1030, 2  # 2 is white matter
    path = tmp_path / "aparc+aseg.mgz"
    nib.save(nib.MGHImage(volume, np.eye(4)), path)
    to_ras = nib.load(path).header.get_vox2ras_tkr()
    near_second = nib.affines.apply_affine(to_ras, [8, 8, 7]) / 1000
    names, distance = regions.assign(near_second[None], path)
    assert names == ["temporal_neocortex"]
    assert np.isclose(distance[0], 1.0)
