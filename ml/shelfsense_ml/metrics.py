"""Evaluation metrics (pure numpy, no framework dependency).

Detection: per-class AP@IoU (all-point interpolated, VOC/COCO-style area under the monotone PR
envelope), mAP, and precision/recall at a fixed operating confidence.
Classification: top-k accuracy and macro F1. Retrieval: recall@k and MRR.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np


# --------------------------------------------------------------------------------------------------
# detection
# --------------------------------------------------------------------------------------------------
@dataclass
class ImageDetections:
    """Boxes are ``(N, 4)`` arrays in xyxy pixel coordinates."""

    gt_boxes: np.ndarray
    gt_labels: np.ndarray
    pred_boxes: np.ndarray
    pred_labels: np.ndarray
    pred_scores: np.ndarray


@dataclass
class DetectionReport:
    map50: float
    recall: float  # at the operating confidence threshold, IoU >= iou_threshold
    precision: float
    per_class: dict[str, dict[str, float]] = field(default_factory=dict)
    pr_curves: dict[str, list[list[float]]] = field(default_factory=dict)
    n_images: int = 0

    def as_metrics(self) -> dict[str, float]:
        return {"map50": self.map50, "recall": self.recall, "precision": self.precision}


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between ``(N,4)`` and ``(M,4)`` xyxy boxes -> ``(N,M)``."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float64)
    a = a.astype(np.float64)[:, None, :]
    b = b.astype(np.float64)[None, :, :]
    iw = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    ih = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = iw * ih
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / np.clip(area_a + area_b - inter, 1e-12, None)


def _match_image(gt: np.ndarray, pred: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    """Greedy matching by descending score; returns a TP flag per prediction (input order)."""
    tp = np.zeros(len(pred), bool)
    if len(gt) == 0 or len(pred) == 0:
        return tp
    ious = box_iou(pred, gt)
    taken = np.zeros(len(gt), bool)
    for i in np.argsort(-scores, kind="stable"):
        cand = np.where(~taken & (ious[i] >= iou_thr))[0]
        if len(cand):
            j = cand[np.argmax(ious[i, cand])]
            taken[j] = True
            tp[i] = True
    return tp


def average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    """Area under the PR curve with the monotonically decreasing precision envelope."""
    r = np.concatenate([[0.0], recall, [1.0]])
    p = np.concatenate([[1.0], precision, [0.0]])
    p = np.maximum.accumulate(p[::-1])[::-1]
    idx = np.where(r[1:] != r[:-1])[0]
    return float(np.sum((r[idx + 1] - r[idx]) * p[idx + 1]))


def evaluate_detections(
    images: Sequence[ImageDetections],
    class_names: Sequence[str],
    iou_threshold: float = 0.5,
    conf_threshold: float = 0.25,
    curve_points: int = 50,
) -> DetectionReport:
    per_class: dict[str, dict[str, float]] = {}
    curves: dict[str, list[list[float]]] = {}
    aps: list[float] = []
    tp_at_thr = fp_at_thr = n_gt_total = 0

    for c, name in enumerate(class_names):
        scores_all, tp_all, n_gt = [], [], 0
        for im in images:
            gmask, pmask = im.gt_labels == c, im.pred_labels == c
            gt, pred, sc = im.gt_boxes[gmask], im.pred_boxes[pmask], im.pred_scores[pmask]
            n_gt += len(gt)
            tp_all.append(_match_image(gt, pred, sc, iou_threshold))
            scores_all.append(sc)
        scores = np.concatenate(scores_all) if scores_all else np.zeros(0)
        tps = np.concatenate(tp_all) if tp_all else np.zeros(0, bool)
        n_gt_total += n_gt
        op = scores >= conf_threshold
        c_tp, c_fp = int(tps[op].sum()), int((~tps[op]).sum())
        tp_at_thr += c_tp
        fp_at_thr += c_fp

        if n_gt == 0:
            per_class[name] = {
                "ap50": float("nan"),
                "recall": float("nan"),
                "precision": float("nan"),
                "n_gt": 0,
                "n_pred": len(scores),
            }
            continue
        order = np.argsort(-scores, kind="stable")
        ctp = np.cumsum(tps[order])
        cfp = np.cumsum(~tps[order])
        rec = ctp / n_gt
        prec = ctp / np.clip(ctp + cfp, 1e-12, None)
        ap = average_precision(rec, prec) if len(order) else 0.0
        aps.append(ap)
        per_class[name] = {
            "ap50": round(ap, 5),
            "recall": round(c_tp / n_gt, 5),
            "precision": round(c_tp / max(c_tp + c_fp, 1), 5),
            "n_gt": int(n_gt),
            "n_pred": len(scores),
        }
        if len(order):
            pick = np.unique(np.linspace(0, len(order) - 1, min(curve_points, len(order))).astype(int))
            curves[name] = [[round(float(rec[i]), 4), round(float(prec[i]), 4)] for i in pick]

    return DetectionReport(
        map50=round(float(np.mean(aps)) if aps else 0.0, 5),
        recall=round(tp_at_thr / max(n_gt_total, 1), 5),
        precision=round(tp_at_thr / max(tp_at_thr + fp_at_thr, 1), 5),
        per_class=per_class,
        pr_curves=curves,
        n_images=len(images),
    )


# --------------------------------------------------------------------------------------------------
# classification
# --------------------------------------------------------------------------------------------------
def topk_accuracy(logits: np.ndarray, targets: np.ndarray, k: int = 1) -> float:
    k = min(k, logits.shape[1])
    topk = np.argsort(-logits, axis=1)[:, :k]
    return float(np.mean(np.any(topk == targets[:, None], axis=1)))


def macro_f1(preds: np.ndarray, targets: np.ndarray, n_classes: int) -> tuple[float, np.ndarray]:
    f1 = np.zeros(n_classes)
    present = np.zeros(n_classes, bool)
    for c in range(n_classes):
        tp = np.sum((preds == c) & (targets == c))
        fp = np.sum((preds == c) & (targets != c))
        fn = np.sum((preds != c) & (targets == c))
        present[c] = (targets == c).any()
        f1[c] = 2 * tp / max(2 * tp + fp + fn, 1)
    return float(f1[present].mean()) if present.any() else 0.0, f1


# --------------------------------------------------------------------------------------------------
# retrieval
# --------------------------------------------------------------------------------------------------
def retrieval_metrics(ranked: Sequence[Sequence[str]], truth: Sequence[str], ks: Sequence[int] = (1, 5, 10)) -> dict:
    out: dict[str, float] = {}
    for k in ks:
        out[f"recall@{k}"] = float(np.mean([t in r[:k] for r, t in zip(ranked, truth, strict=True)]))
    rr = [1.0 / (list(r).index(t) + 1) if t in r else 0.0 for r, t in zip(ranked, truth, strict=True)]
    out["mrr"] = float(np.mean(rr)) if rr else 0.0
    return out
