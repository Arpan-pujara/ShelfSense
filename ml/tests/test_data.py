import csv
import json

import numpy as np
import yaml

from shelfsense_ml.common import label_path_for, load_config, read_yolo_labels, write_yolo_labels
from shelfsense_ml.prepare_detection import convert_coco, split_by_store


def test_yolo_roundtrip(tmp_path):
    boxes = np.array([[10, 20, 50, 80], [0, 0, 200, 100]], float)
    write_yolo_labels(tmp_path / "x.txt", boxes, np.array([0, 1]), 200, 100)
    got, labels = read_yolo_labels(tmp_path / "x.txt", 200, 100)
    np.testing.assert_allclose(got, boxes, atol=1e-3)
    assert labels.tolist() == [0, 1]


def test_label_path_for(tmp_path):
    assert label_path_for(tmp_path / "ds/images/a/b.jpg") == tmp_path / "ds/labels/a/b.txt"


def test_coco_conversion(tmp_path):
    coco = {
        "images": [{"id": 1, "file_name": "s.jpg", "width": 100, "height": 50}],
        "categories": [{"id": 7, "name": "Product"}, {"id": 9, "name": "gap"}],
        "annotations": [{"image_id": 1, "category_id": 9, "bbox": [10, 5, 20, 10]}],
    }
    (tmp_path / "c.json").write_text(json.dumps(coco))
    convert_coco(tmp_path / "c.json", tmp_path / "images")
    boxes, labels = read_yolo_labels(tmp_path / "labels/s.txt", 100, 50)
    assert labels.tolist() == [1]
    np.testing.assert_allclose(boxes, [[10, 5, 30, 15]], atol=1e-3)


def test_split_by_store_has_no_store_leakage(tmp_path):
    with (tmp_path / "manifest.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "store_id"])
        for s in range(5):
            for i in range(4):
                w.writerow([f"st{s}_{i}.jpg", f"st{s}"])
    splits = split_by_store(tmp_path / "manifest.csv", tmp_path, ["st3"], 0.2, 0.25)
    assert all("st3_" in p for p in splits["test"]) and len(splits["test"]) == 4
    assert not any("st3_" in p for p in splits["train"] + splits["val"])
    assert len(splits["train"]) + len(splits["val"]) == 16
    data = yaml.safe_load((tmp_path / "data.yaml").read_text())
    assert data["names"] == {0: "product", 1: "gap"}


def test_config_overrides(tmp_path):
    (tmp_path / "c.yaml").write_text("train:\n  epochs: 10\n")
    cfg = load_config(tmp_path / "c.yaml", ["train.epochs=3", "eval.api_url=http://x"])
    assert cfg["train"]["epochs"] == 3 and cfg["eval"]["api_url"] == "http://x"
