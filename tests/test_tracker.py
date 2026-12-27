"""Tests for following people and garments across frames"""

import numpy as np

from src.detection import BoxTracker, GarmentTracker

RED, BLUE = (0, 0, 255), (255, 0, 0)  # BGR


def person(x):
    return {"class_name": "person", "bbox": (x, 0, 50, 100)}


def sighting(kind="top", x=0, color=RED, wearer=0, shape=(1, 0), confidence=0.9):
    embedding = np.array(shape, dtype=np.float32)
    return {"fashion_type": kind, "bbox": (x, 0, 50, 50), "confidence": confidence, "wearer": wearer,
            "crop": np.full((40, 40, 3), color, np.uint8), "embedding": embedding / np.linalg.norm(embedding)}


def count(*frames):
    tracker = GarmentTracker()
    for frame in frames:
        tracker.add_frame(frame)
    return len(tracker.garments())


def test_people_keep_their_ids_while_moving():
    tracker = BoxTracker()
    assert tracker.update([person(0), person(200)], 0.0) == [0, 1]
    assert tracker.update([person(210), person(10)], 0.2) == [1, 0]
    assert tracker.update([person(10)], 5.0) == [2]  # gone too long to be sure


def test_same_garment_is_listed_once():
    assert count([sighting(shape=(1, 0))], [sighting(shape=(1, 1))]) == 1  # looks different from behind
    assert count([sighting("jacket")], [sighting("top")]) == 1  # detector changes its mind
    assert count([sighting(wearer=0)], [sighting(wearer=1)]) == 1  # found again after a cut
    assert count([sighting(wearer=0), sighting(wearer=1, x=5)]) == 1  # seen through two people


def test_different_garments_stay_separate():
    assert count([sighting(color=RED)], [sighting(color=BLUE)]) == 2  # outfit change
    assert count([sighting("top"), sighting("bottom")]) == 2
    assert count([sighting(wearer=0), sighting(wearer=1, x=200)]) == 2  # two people, same shirt
    assert count([sighting(shape=(1, 0), wearer=0)], [sighting(shape=(1, 1), wearer=1)]) == 2


def test_type_is_decided_by_confidence():
    tracker = GarmentTracker()
    for kind, confidence in [("top", 0.5), ("jacket", 0.9), ("top", 0.3)]:
        tracker.add_frame([sighting(kind, confidence=confidence)])
    assert [g["fashion_type"] for g in tracker.garments()] == ["jacket"]
