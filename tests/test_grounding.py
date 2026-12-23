"""
Automated Unit Tests for Visual Grounding and Bounding Box Operations.
"""

import numpy as np
import pytest
from src.models.grounding import GroundingEngine
from src.grounding.bbox import validate_bbox, bbox_to_relative, relative_to_bbox
from src.utils.metrics import calculate_iou, pointing_game_hit


@pytest.fixture
def dummy_image():
    return np.zeros((512, 512, 3), dtype=np.uint8)


@pytest.mark.parametrize("phrase", ["Possible cardiomegaly", "Tension pneumothorax"])
def test_grounding_rejects_blank_input(dummy_image, phrase):
    with pytest.raises(ValueError, match="nonconstant"):
        GroundingEngine(mode="demo").ground(dummy_image, phrase)


def test_bbox_validation():
    clamped = validate_bbox([-10, -5, 600, 700], 512, 512)
    assert clamped == [0, 0, 512, 512]


def test_bbox_coordinate_transform():
    rel = bbox_to_relative([100, 200, 300, 400], 500, 500)
    assert rel == [0.2, 0.4, 0.6, 0.8]
    reconstructed = relative_to_bbox(rel, 500, 500)
    assert reconstructed == [100, 200, 300, 400]


def test_iou_calculation():
    box1 = [10, 10, 50, 50]
    box2 = [10, 10, 50, 50]
    assert calculate_iou(box1, box2) == 1.0

    box3 = [100, 100, 150, 150]
    assert calculate_iou(box1, box3) == 0.0


def test_pointing_game():
    heatmap = np.zeros((100, 100), dtype=np.float32)
    heatmap[30, 40] = 1.0  # Peak at y=30, x=40
    gt_box = [20, 20, 60, 60]
    assert pointing_game_hit(heatmap, gt_box) is True

    miss_box = [70, 70, 90, 90]
    assert pointing_game_hit(heatmap, miss_box) is False
