import numpy as np
from scipy.ndimage import label
from skimage.measure import euler_number
from skimage.morphology import skeletonize


def compute_iou_and_dice(pred_mask: np.ndarray, gt_mask: np.ndarray, eps: float = 1e-8) -> tuple[float, float]:
    """
    Compute IoU and Dice for binary masks (0 and 1).
    Returns (1.0, 1.0) when both masks are completely empty.
    """
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)

    intersection = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    denom_dice = pred.sum() + gt.sum()

    if union == 0:
        return 1.0, 1.0

    iou = float(intersection / (union + eps))
    dice = float((2.0 * intersection) / (denom_dice + eps))
    return iou, dice


def compute_cldice(pred_mask: np.ndarray, gt_mask: np.ndarray, eps: float = 1e-8) -> float:
    """
    Compute clDice (Shit et al., CVPR 2021) using binary skeletonization
    as specified in the Project Charter.
    """
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)

    if pred.sum() == 0 and gt.sum() == 0:
        return 1.0
    if pred.sum() == 0 or gt.sum() == 0:
        return 0.0

    skel_pred = skeletonize(pred)
    skel_gt = skeletonize(gt)

    if skel_pred.sum() == 0 or skel_gt.sum() == 0:
        return 0.0

    # Topology Precision (Tprec): fraction of predicted skeleton inside GT mask
    t_prec = np.logical_and(skel_pred, gt).sum() / (skel_pred.sum() + eps)
    # Topology Sensitivity (Tsens): fraction of GT skeleton inside predicted mask
    t_sens = np.logical_and(skel_gt, pred).sum() / (skel_gt.sum() + eps)

    if (t_prec + t_sens) == 0:
        return 0.0

    cl_dice = float((2.0 * t_prec * t_sens) / (t_prec + t_sens))
    return cl_dice


def compute_topological_descriptors(mask: np.ndarray) -> dict[str, int]:
    """
    Compute the number of connected components (8-connectivity) and 2D Euler number.
    """
    binary_mask = (mask > 0).astype(np.uint8)
    structure_8 = np.ones((3, 3), dtype=int)
    _, num_components = label(binary_mask, structure=structure_8)
    euler_2d = int(euler_number(binary_mask, connectivity=2))

    return {
        "num_components": int(num_components),
        "euler_number": euler_2d,
    }


def compute_jsd(prob_fp32: np.ndarray, prob_q: np.ndarray) -> float:
    """
    Primary label-free predictor: pixel-averaged Jensen-Shannon Divergence
    between FP32 and quantized two-class probabilities [P(bg), P(fg)].
    """
    p = np.clip(prob_fp32.astype(np.float64), 0.0, 1.0)
    q = np.clip(prob_q.astype(np.float64), 0.0, 1.0)

    p_dist = np.stack([1.0 - p, p], axis=-1)
    q_dist = np.stack([1.0 - q, q], axis=-1)
    m_dist = 0.5 * (p_dist + q_dist)

    def _kl(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        # 0 * log(0 / b) = 0 by convention
        mask = a > 0
        out = np.zeros_like(a)
        out[mask] = a[mask] * np.log(a[mask] / b[mask])
        return out.sum(axis=-1)

    jsd_map = 0.5 * _kl(p_dist, m_dist) + 0.5 * _kl(q_dist, m_dist)
    return float(np.mean(jsd_map))


def compute_kl_divergence(prob_fp32: np.ndarray, prob_q: np.ndarray, eps: float = 1e-8) -> float:
    """
    Sensitivity analysis predictor: pixel-averaged D_KL(P_FP32 || P_q) with eps = 1e-8.
    """
    p = np.clip(prob_fp32.astype(np.float64), eps, 1.0 - eps)
    q = np.clip(prob_q.astype(np.float64), eps, 1.0 - eps)

    p_dist = np.stack([1.0 - p, p], axis=-1)
    q_dist = np.stack([1.0 - q, q], axis=-1)

    kl_map = np.sum(p_dist * np.log(p_dist / q_dist), axis=-1)
    return float(np.mean(kl_map))