import numpy as np
import pytest

from src.metrics.topology_and_divergence import (
    compute_cldice,
    compute_iou_and_dice,
    compute_jsd,
    compute_kl_divergence,
    compute_topological_descriptors,
)


def _make_synthetic_crack(height: int = 100, width: int = 100, thickness: int = 3) -> np.ndarray:
    """Create a continuous horizontal synthetic crack mask of fixed thickness."""
    mask = np.zeros((height, width), dtype=np.uint8)
    r_start = height // 2 - thickness // 2
    mask[r_start : r_start + thickness, 10:90] = 1
    return mask


def test_perfect_segmentation():
    gt = _make_synthetic_crack()
    pred = gt.copy()

    iou, dice = compute_iou_and_dice(pred, gt)
    cl_dice = compute_cldice(pred, gt)
    topo = compute_topological_descriptors(pred)

    assert iou == pytest.approx(1.0)
    assert dice == pytest.approx(1.0)
    assert cl_dice == pytest.approx(1.0)
    assert topo["num_components"] == 1


def test_small_overlap_error_without_disconnection():
    gt = _make_synthetic_crack(thickness=4)
    # Thin the crack by 1 pixel without breaking connectivity
    pred = _make_synthetic_crack(thickness=3)

    iou, dice = compute_iou_and_dice(pred, gt)
    cl_dice = compute_cldice(pred, gt)
    topo = compute_topological_descriptors(pred)

    assert iou < 1.0
    assert cl_dice == pytest.approx(1.0)
    assert topo["num_components"] == 1


def test_artificially_broken_crack():
    gt = _make_synthetic_crack(thickness=3)
    pred = gt.copy()
    # Break the crack with a 3-pixel gap in the center (x = 49, 50, 51)
    pred[:, 49:52] = 0

    iou, dice = compute_iou_and_dice(pred, gt)
    cl_dice = compute_cldice(pred, gt)
    topo = compute_topological_descriptors(pred)

    # Standard pixel-overlap metrics remain very high (> 0.94)
    assert iou > 0.94
    assert dice > 0.96
    # Topological metrics capture the disconnection
    assert topo["num_components"] == 2
    assert cl_dice < dice


def test_fragmented_crack_multiple_components():
    gt = _make_synthetic_crack(thickness=3)
    pred = gt.copy()
    # Split the crack into 4 separate components (each gap is 5 pixels wide)
    for cut in [25, 45, 65]:
        pred[:, cut : cut + 5] = 0

    _, dice = compute_iou_and_dice(pred, gt)
    cl_dice = compute_cldice(pred, gt)
    topo = compute_topological_descriptors(pred)

    assert topo["num_components"] == 4
    assert cl_dice < 0.90
    assert cl_dice < dice


def test_jsd_and_kl_properties():
    p = np.full((50, 50), 0.9, dtype=np.float32)
    q_same = p.copy()
    q_diff = np.full((50, 50), 0.1, dtype=np.float32)

    assert compute_jsd(p, q_same) == pytest.approx(0.0, abs=1e-12)
    assert compute_kl_divergence(p, q_same) == pytest.approx(0.0, abs=1e-12)

    jsd_val = compute_jsd(p, q_diff)
    assert 0.0 < jsd_val <= np.log(2.0)
    assert compute_jsd(p, q_diff) == pytest.approx(compute_jsd(q_diff, p))