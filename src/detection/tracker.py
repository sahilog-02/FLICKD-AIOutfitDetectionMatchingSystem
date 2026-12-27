"""Follow people and their garments across frames"""

from typing import Dict, List, Tuple

import cv2
import numpy as np

# Tuned on hand-labeled sightings of the demo video; nearby values work about as well
MIN_BOX_OVERLAP = 0.3
MAX_LOST_SECONDS = 2.0
SAME_WEARER_SIMILARITY = 0.3  # lenient: only rules out a change of clothes or a neighbor's garment
ANY_WEARER_SIMILARITY = 0.8  # strict: finds the same garment again after a cut
DUPLICATE_OVERLAP = 0.5


def _iou(a: Tuple, b: Tuple) -> float:
    """Overlap of two (x, y, w, h) boxes, from 0 to 1"""
    width = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    height = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    shared = max(0, width) * max(0, height)
    return shared / (a[2] * a[3] + b[2] * b[3] - shared)


def _pair_best(candidates: List[Tuple]) -> Dict[int, int]:
    """Pair items with tracks, best score first, from (score, item, track) tuples"""
    pairs = {}
    for _, item, track in sorted(candidates, reverse=True):
        if item not in pairs and track not in pairs.values():
            pairs[item] = track
    return pairs


class BoxTracker:
    """Gives each detected person or bag an ID that lasts while it stays in view"""

    def __init__(self):
        self.tracks = []

    def update(self, detections: List[Dict], seconds: float) -> List[int]:
        """Return the track ID of each detection in this frame"""
        pairs = _pair_best([
            (overlap, i, j)
            for i, detection in enumerate(detections)
            for j, (class_name, bbox, last_seen) in enumerate(self.tracks)
            if class_name == detection["class_name"] and seconds - last_seen <= MAX_LOST_SECONDS
            and (overlap := _iou(detection["bbox"], bbox)) > MIN_BOX_OVERLAP
        ])
        ids = []
        for i, detection in enumerate(detections):
            track = (detection["class_name"], detection["bbox"], seconds)
            if i in pairs:
                self.tracks[pairs[i]] = track
                ids.append(pairs[i])
            else:
                ids.append(len(self.tracks))
                self.tracks.append(track)
        return ids


class GarmentTracker:
    """
    Groups sightings of the same garment

    A sighting is a dict with fashion_type, bbox (in the frame), confidence, wearer (a
    BoxTracker ID), crop and embedding.
    """

    # Detectors switch between these for the same garment
    UPPER_BODY = {"top", "jacket", "dress"}

    def __init__(self):
        self.tracks: List[List[Dict]] = []

    def _group(self, sighting: Dict) -> str:
        kind = sighting["fashion_type"]
        return "upper body" if kind in self.UPPER_BODY else kind

    @staticmethod
    def _median_lab(crop: np.ndarray) -> np.ndarray:
        """Typical color of the middle of a crop, where there is least background"""
        height, width = crop.shape[:2]
        middle = crop[height // 4:height - height // 4, width // 4:width - width // 4]
        lab = cv2.cvtColor(middle.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
        return np.median(lab.reshape(-1, 3), axis=0)

    @staticmethod
    def _similarity(track: List[Dict], sighting: Dict) -> float:
        """CLIP similarity minus color difference; CLIP alone confuses garments of similar shape"""
        mean = np.mean([s["embedding"] for s in track], axis=0)
        lab = np.median([s["lab"] for s in track], axis=0)
        return float(mean @ sighting["embedding"] / np.linalg.norm(mean)
                     - np.linalg.norm(lab - sighting["lab"]) / 100)

    def add_frame(self, sightings: List[Dict]) -> None:
        """Add every sighting from one frame"""
        kept = []
        for sighting in sorted(sightings, key=lambda s: s["confidence"], reverse=True):
            # Overlapping people can both be credited with the same garment
            if not any(self._group(sighting) == self._group(other)
                       and _iou(sighting["bbox"], other["bbox"]) > DUPLICATE_OVERLAP for other in kept):
                kept.append({**sighting, "lab": self._median_lab(sighting["crop"])})

        candidates = []
        for i, sighting in enumerate(kept):
            for j, track in enumerate(self.tracks):
                if self._group(track[0]) != self._group(sighting):
                    continue
                same_wearer = any(s["wearer"] == sighting["wearer"] for s in track)
                similarity = self._similarity(track, sighting)
                if similarity >= (SAME_WEARER_SIMILARITY if same_wearer else ANY_WEARER_SIMILARITY):
                    candidates.append(((same_wearer, similarity), i, j))
        pairs = _pair_best(candidates)
        for i, sighting in enumerate(kept):
            del sighting["crop"]  # keeps memory flat on long videos
            if i in pairs:
                self.tracks[pairs[i]].append(sighting)
            else:
                self.tracks.append([sighting])

    def garments(self) -> List[Dict]:
        """Return the fashion_type and average embedding of each garment"""
        result = []
        for track in self.tracks:
            votes = {}
            for s in track:
                votes[s["fashion_type"]] = votes.get(s["fashion_type"], 0) + s["confidence"]
            embedding = np.average([s["embedding"] for s in track], axis=0,
                                   weights=[s["confidence"] for s in track])
            result.append({"fashion_type": max(votes, key=votes.get),
                           "embedding": embedding / np.linalg.norm(embedding)})
        return result
