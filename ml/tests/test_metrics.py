import numpy as np
import pytest

from shelfsense_ml.metrics import (
    ImageDetections,
    average_precision,
    box_iou,
    evaluate_detections,
    macro_f1,
    retrieval_metrics,
    topk_accuracy,
)


def B(*rows):
    return np.array(rows, float).reshape(-1, 4)


def test_box_iou():
    iou = box_iou(B([0, 0, 10, 10]), B([0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]))
    np.testing.assert_allclose(iou, [[1.0, 50 / 150, 0.0]])


def test_perfect_detections_give_map_1():
    gt = B([0, 0, 10, 10], [20, 0, 30, 10])
    im = ImageDetections(gt, np.array([0, 1]), gt.copy(), np.array([0, 1]), np.array([0.9, 0.8]))
    rep = evaluate_detections([im], ["product", "gap"])
    assert rep.map50 == pytest.approx(1.0)
    assert rep.recall == pytest.approx(1.0) and rep.precision == pytest.approx(1.0)


def test_false_positive_ranked_first_lowers_ap():
    gt = B([0, 0, 10, 10])
    preds = B([50, 50, 60, 60], [0, 0, 10, 10])
    im = ImageDetections(gt, np.array([0]), preds, np.array([0, 0]), np.array([0.9, 0.8]))
    rep = evaluate_detections([im], ["product"])
    # PR points: (r=0,p=0), (r=1,p=0.5) -> AP = 0.5
    assert rep.map50 == pytest.approx(0.5)
    assert rep.recall == 1.0 and rep.precision == 0.5


def test_duplicate_predictions_count_once():
    gt = B([0, 0, 10, 10])
    preds = B([0, 0, 10, 10], [0.5, 0, 10, 10])
    im = ImageDetections(gt, np.array([0]), preds, np.array([0, 0]), np.array([0.9, 0.85]))
    rep = evaluate_detections([im], ["product"])
    assert rep.per_class["product"]["recall"] == 1.0 and rep.precision == 0.5


def test_recall_respects_operating_threshold_and_iou():
    gt = B([0, 0, 10, 10], [20, 0, 30, 10])
    preds = B([0, 0, 10, 10], [24, 0, 34, 10])  # second IoU = 6/14 < 0.5
    im = ImageDetections(gt, np.array([0, 0]), preds, np.array([0, 0]), np.array([0.9, 0.1]))
    rep = evaluate_detections([im], ["product"], conf_threshold=0.25)
    assert rep.recall == 0.5


def test_class_without_gt_is_nan_and_excluded():
    gt = B([0, 0, 10, 10])
    im = ImageDetections(gt, np.array([0]), gt, np.array([0]), np.array([0.9]))
    rep = evaluate_detections([im], ["product", "gap"])
    assert np.isnan(rep.per_class["gap"]["ap50"]) and rep.map50 == 1.0


def test_average_precision_envelope():
    assert average_precision(np.array([0.5, 0.5, 1.0]), np.array([1.0, 0.5, 0.66])) == pytest.approx(0.83)


def test_classification_metrics():
    logits = np.array([[0.9, 0.1, 0.0], [0.2, 0.3, 0.5], [0.1, 0.6, 0.3]])
    y = np.array([0, 1, 1])
    assert topk_accuracy(logits, y, 1) == pytest.approx(2 / 3)
    assert topk_accuracy(logits, y, 2) == 1.0
    f1, per = macro_f1(logits.argmax(1), y, 3)
    assert per[0] == 1.0 and f1 == pytest.approx((1.0 + 2 / 3) / 2)


def test_retrieval_metrics():
    m = retrieval_metrics([["a", "b"], ["c", "d"], ["x", "y"]], ["a", "d", "z"], ks=(1, 2))
    assert m["recall@1"] == pytest.approx(1 / 3) and m["recall@2"] == pytest.approx(2 / 3)
    assert m["mrr"] == pytest.approx((1 + 0.5 + 0) / 3)
