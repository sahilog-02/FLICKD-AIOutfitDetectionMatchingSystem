"""Tests for detection module"""

import numpy as np
import pytest

from src.detection import FrameExtractor, YOLODetector, crop_detection


@pytest.mark.parametrize("video_fps, sample_fps, expected", [
    (10, 1.0, [0, 10, 20]),
    (10, 30.0, list(range(30))),  # sampling faster than the video used to divide by zero
])
def test_frame_sampling(make_video, video_fps, sample_fps, expected):
    frames = FrameExtractor(fps=sample_fps).extract_frames(make_video(fps=video_fps))
    assert [number for _, number in frames] == expected


def test_crop_detection():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    assert crop_detection(frame, (10, 10, 50, 40), expand=False).shape == (40, 50, 3)


@pytest.mark.models
def test_yolo_class_names_match_the_model(tmp_path):
    detector = YOLODetector(model_path=str(tmp_path / "yolov8n.pt"))
    names = detector.model.names
    assert detector.FASHION_CLASSES == {i: names[i] for i in detector.FASHION_CLASSES}
    assert set(detector.FASHION_CLASSES.values()) == set(detector.CLASS_TO_FASHION_TYPE)
