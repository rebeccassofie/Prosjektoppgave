"""Validation/test metrics: boundary F1 (default) and pixel Dice."""
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize


def dice_score(outputs, masks, threshold=0.5, eps=1e-6):
    """Pixel Dice. Punishes thick lines and 1 px shifts, so it underrates boundary predictions."""
    preds = (torch.sigmoid(outputs) > threshold).float()
    intersection = (preds * masks).sum(dim=(1, 2, 3))
    denominator = preds.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3))
    dice = (2 * intersection + eps) / (denominator + eps)
    return dice.mean().item()


def _boundary_prf_single(pred, gt, tolerance):
    """Boundary precision, recall and F1 for one image (2D bool arrays, True = boundary).

    Both are thinned to 1 px lines first, so line thickness doesn't matter. A pixel counts
    as a hit if it is within `tolerance` px of a line in the other image.
    """
    pred_skel = skeletonize(pred)
    gt_skel = skeletonize(gt)

    n_pred, n_gt = pred_skel.sum(), gt_skel.sum()
    if n_pred == 0 and n_gt == 0:
        return 1.0, 1.0, 1.0      # nothing to find and nothing predicted
    if n_pred == 0 or n_gt == 0:
        return 0.0, 0.0, 0.0

    # distance from every pixel to the nearest line pixel
    dist_to_gt = distance_transform_edt(~gt_skel)
    dist_to_pred = distance_transform_edt(~pred_skel)

    precision = (dist_to_gt[pred_skel] <= tolerance).mean()    # predicted lines that are real
    recall = (dist_to_pred[gt_skel] <= tolerance).mean()       # real lines that were found

    if precision + recall == 0:
        return float(precision), float(recall), 0.0
    f1 = 2 * precision * recall / (precision + recall)
    return float(precision), float(recall), float(f1)


def boundary_scores(outputs, masks, threshold=0.5, tolerance=3):
    """Mean boundary (precision, recall, F1) over a batch.
    outputs: logits (B, 1, H, W), masks: (B, 1, H, W) with 1 = boundary."""
    preds = (torch.sigmoid(outputs) > threshold).cpu().numpy().astype(bool)
    gts = (masks > 0.5).cpu().numpy().astype(bool)

    scores = np.array([_boundary_prf_single(p[0], g[0], tolerance) for p, g in zip(preds, gts)])
    precision, recall, f1 = scores.mean(axis=0)
    return float(precision), float(recall), float(f1)


def boundary_f1_score(outputs, masks, threshold=0.5, tolerance=3):
    """Same inputs as dice_score, returns the boundary F1."""
    return boundary_scores(outputs, masks, threshold, tolerance)[2]


def evaluate_model(model, loader, criterion, device, metric="boundary_f1",
                   tolerance=3, threshold=0.5):
    """One pass over loader. Returns (mean loss, mean score) per crop."""
    if metric not in ("boundary_f1", "dice"):
        raise ValueError(f"metric must be 'boundary_f1' or 'dice', got {metric!r}")

    model.eval()
    loss_total, score_total, n = 0.0, 0.0, 0
    with torch.no_grad():
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)

            if metric == "dice":
                score = dice_score(outputs, masks, threshold)
            else:
                score = boundary_f1_score(outputs, masks, threshold, tolerance)

            # weight by batch size, so a smaller last batch counts less
            loss_total += criterion(outputs, masks).item() * images.size(0)
            score_total += score * images.size(0)
            n += images.size(0)
    return loss_total / n, score_total / n
