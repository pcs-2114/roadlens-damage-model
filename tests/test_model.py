import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from predict import RoadDamageDetector, nms  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_labels_match_model_head():
    det = RoadDamageDetector()
    labels = json.loads((ROOT / "road.labels.json").read_text())["labels"]
    assert det.labels == labels == ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]
    assert det.interp.get_output_details()[0]["shape"][1] == 4 + len(labels)


def test_blank_road_has_no_damage():
    det = RoadDamageDetector()
    assert det.detect(Image.new("RGB", (1280, 960), (90, 90, 90))) == []


def test_detections_are_well_formed_at_low_threshold():
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (960, 1280, 3), dtype=np.uint8))
    for d in RoadDamageDetector().detect(img, conf=0.01):
        x1, y1, x2, y2 = d["box"]
        assert 0 <= x1 <= x2 <= 1280 and 0 <= y1 <= y2 <= 960
        assert 0.01 <= d["confidence"] <= 1


def test_nms_removes_overlaps():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 60, 60]], dtype=float)
    assert sorted(nms(boxes, np.array([0.9, 0.8, 0.7]))) == [0, 2]
