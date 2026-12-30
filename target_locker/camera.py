"""Global camera translation by phase correlation.

The first prototype used the phase-correlation *peak response* as if it measured camera
movement; it does not (a static and a panning camera both give a sharp peak).
Here the response is used only as the reliability of the shift estimate, and the
shift itself is accumulated so that motion memory can work in camera-compensated
coordinates.
"""
from __future__ import annotations

import cv2
import numpy as np


class CameraMotion:
    def __init__(self, work_size=(320, 180)):
        self.work_size = tuple(work_size)
        self.previous = None
        self.window = None
        self.last_shift = (0.0, 0.0)      # scene displacement between consecutive frames (px, full res)
        self.response = 1.0               # reliability of the last shift estimate, 0..1
        self.offset = np.zeros(2)         # cumulative scene displacement since the first frame
        self.frames = 0

    def update(self, frame: np.ndarray):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        small = np.float32(cv2.resize(gray, self.work_size, interpolation=cv2.INTER_AREA))
        if self.window is None:
            self.window = cv2.createHanningWindow(self.work_size, cv2.CV_32F)
        if self.previous is not None:
            (dx, dy), response = cv2.phaseCorrelate(self.previous, small, self.window)
            sx = frame.shape[1] / self.work_size[0]
            sy = frame.shape[0] / self.work_size[1]
            self.response = float(np.clip(response, 0.0, 1.0))
            # Unreliable peaks (moving foreground, textureless sky) are ignored.
            if self.response >= 0.05:
                self.last_shift = (float(dx) * sx, float(dy) * sy)
            else:
                self.last_shift = (0.0, 0.0)
            self.offset += np.asarray(self.last_shift)
        self.previous = small
        self.frames += 1
        return self.last_shift

    def shift_magnitude(self, frame_shape) -> float:
        """Last inter-frame shift as a fraction of the frame diagonal."""
        h, w = frame_shape[:2]
        return float(np.hypot(*self.last_shift) / max(1.0, np.hypot(w, h)))

    def summary(self) -> dict:
        return {"method": "phase correlation (Hanning window)", "frames": self.frames,
                "last_shift_px": self.last_shift, "last_response": self.response,
                "cumulative_offset_px": self.offset.tolist()}
