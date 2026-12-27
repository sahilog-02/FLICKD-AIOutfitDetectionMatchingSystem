"""Frame extraction from videos using OpenCV"""

import cv2
import os
from typing import Iterator, List, Tuple
import numpy as np


class FrameExtractor:
    """Extract keyframes from video files at specified intervals"""
    
    def __init__(self, fps: float = 1.0):
        """
        Initialize frame extractor
        
        Args:
            fps: Frames per second to extract (default: 1.0)
        """
        self.fps = fps
        self.video_fps = None  # of the video being read, set by iter_frames
    
    def extract_frames(self, video_path: str) -> List[Tuple[np.ndarray, int]]:
        """Return all sampled frames as a list of (frame_array, frame_number)"""
        return list(self.iter_frames(video_path))
    
    def iter_frames(self, video_path: str) -> Iterator[Tuple[np.ndarray, int]]:
        """
        Yield frames at the specified FPS, one at a time to keep memory flat
        
        Args:
            video_path: Path to input video file
        
        Yields:
            Tuples (frame_array, frame_number in the source video)
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        try:
            if not cap.isOpened():
                raise ValueError(f"Could not open video file: {video_path}")
            
            # Some containers report 0 or NaN
            video_fps = cap.get(cv2.CAP_PROP_FPS)
            if not video_fps > 0:
                video_fps = 30.0
            self.video_fps = video_fps
            frame_interval = max(1, round(video_fps / self.fps)) if self.fps > 0 else 1
            
            frame_number = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_number % frame_interval == 0:
                    yield frame, frame_number
                frame_number += 1
        finally:
            cap.release()
    
    def extract_frame_at_time(self, video_path: str, timestamp: float) -> np.ndarray:
        """
        Extract a single frame at specific timestamp
        
        Args:
            video_path: Path to input video file
            timestamp: Timestamp in seconds
        
        Returns:
            Frame array as numpy array
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        frame_number = int(timestamp * video_fps)
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            raise ValueError(f"Could not extract frame at timestamp {timestamp}s")
        
        return frame


