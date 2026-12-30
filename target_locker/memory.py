"""Universal Target Memory: motion, geometry and colour cues built from trusted frames.

Changes from the first prototype:
* motion uses a constant-velocity Kalman filter instead of the last two points;
* positions are stored in camera-compensated coordinates (scene shift removed);
* the geometry reference is the frozen first-frame shape plus the median of
  trusted shapes, not the oldest item of a sliding window;
* colour similarity is the Bhattacharyya coefficient of HSV histograms.
"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from .config import Memory as MemoryCfg


class ConstantVelocityKalman:
    """2-D constant-velocity Kalman filter; time in seconds, positions in pixels."""

    def __init__(self, q: float, r: float, initial_speed_std: float = 200.0):
        self.q, self.r, self.v0 = float(q), float(r), float(initial_speed_std)
        self.x = None
        self.P = None
        self.t = None

    def _FQ(self, dt: float):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = self.q
        G = np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]]) * q
        Q = np.zeros((4, 4))
        Q[np.ix_([0, 2], [0, 2])] = G
        Q[np.ix_([1, 3], [1, 3])] = G
        return F, Q

    def update(self, z, t: float):
        z = np.asarray(z, float)
        if self.x is None:
            self.x = np.array([z[0], z[1], 0.0, 0.0])
            self.P = np.diag([self.r ** 2, self.r ** 2, self.v0 ** 2, self.v0 ** 2])
            self.t = t
            return
        self.x, self.P = self.predict(t)
        H = np.zeros((2, 4)); H[0, 0] = H[1, 1] = 1.0
        S = H @ self.P @ H.T + np.eye(2) * self.r ** 2
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - H @ self.x)
        self.P = (np.eye(4) - K @ H) @ self.P
        self.t = t

    def predict(self, t: float):
        dt = max(0.0, t - self.t)
        F, Q = self._FQ(dt)
        return F @ self.x, F @ self.P @ F.T + Q

    @property
    def velocity(self):
        return (0.0, 0.0) if self.x is None else (float(self.x[2]), float(self.x[3]))


class ObjectMemory:
    def __init__(self, fps: float, cfg: MemoryCfg | None = None):
        self.cfg = cfg or MemoryCfg()
        self.fps = max(float(fps), 1.0)
        self.kalman = ConstantVelocityKalman(self.cfg.kalman_process_noise, self.cfg.kalman_measurement_noise)
        self.positions = deque(maxlen=self.cfg.max_positions)
        self.shapes = deque(maxlen=self.cfg.max_shapes)          # (index, area, aspect)
        self.colors = deque(maxlen=self.cfg.max_colors)
        self.trusted_scores = deque(maxlen=64)
        self.reference_shape = None                              # frozen (area, aspect) of frame 0
        self.last_reliable = None
        self.events: list[dict] = []
        self.category = "object"

    # ------------------------------------------------------------------ cues
    def color(self, frame, box):
        x1, y1, x2, y2 = map(int, box)
        crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
        if crop.size == 0:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [self.cfg.color_bins_h, self.cfg.color_bins_s],
                            [0, 180, 0, 256]).flatten()
        return hist / max(float(hist.sum()), 1e-8)

    def _offset(self, cam_offset):
        if cam_offset is None or not self.cfg.use_camera_compensation:
            return np.zeros(2)
        return np.asarray(cam_offset, float)

    def observe(self, frame, index, box, mask_area=None, score=1.0, cam_offset=None,
                force=False, trust_threshold=0.82) -> bool:
        if not force and (score is None or score < trust_threshold):
            return False
        x1, y1, x2, y2 = box
        w, h = max(1.0, x2 - x1), max(1.0, y2 - y1)
        c = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0]) - self._offset(cam_offset)
        self.kalman.update(c, index / self.fps)
        self.positions.append((int(index), tuple(c)))
        self.shapes.append((int(index), w * h, w / h))
        if self.reference_shape is None:
            self.reference_shape = (w * h, w / h)
        col = self.color(frame, box)
        if col is not None:
            self.colors.append(col)
        if score is not None and not force:
            self.trusted_scores.append(float(score))
        self.last_reliable = int(index)
        return True

    def seconds_since_trusted(self, index) -> float:
        return 0.0 if self.last_reliable is None else max(0.0, (index - self.last_reliable) / self.fps)

    def appearance_reference(self, default: float = 0.85) -> float:
        return float(np.median(self.trusted_scores)) if self.trusted_scores else default

    def motion(self, box, index, cam_offset=None):
        """Return (cue in (0,1], squared Mahalanobis distance, predicted centre in image coords)."""
        if self.kalman.x is None:
            return 0.5, float("nan"), None
        mean, cov = self.kalman.predict(index / self.fps)
        pred = mean[:2] + self._offset(cam_offset)
        x1, y1, x2, y2 = box
        c = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0])
        box_sigma = 0.5 * np.hypot(x2 - x1, y2 - y1)
        S = cov[:2, :2] + np.eye(2) * (self.kalman.r ** 2 + box_sigma ** 2)
        d = c - pred
        maha2 = float(d @ np.linalg.solve(S, d))
        return float(np.exp(-0.5 * maha2)), maha2, tuple(pred)

    def geometry(self, box, index):
        x1, y1, x2, y2 = box
        w, h = max(1.0, x2 - x1), max(1.0, y2 - y1)
        if self.reference_shape is None:
            return 1.0
        ref_area, ref_ar = self.reference_shape
        med_ar = float(np.median([s[2] for s in self.shapes])) if self.shapes else ref_ar
        ar = w / h
        ar_cue = max(np.exp(-abs(np.log(ar / ref_ar))), np.exp(-abs(np.log(ar / med_ar))))
        last_area = self.shapes[-1][1] if self.shapes else ref_area
        dt = self.seconds_since_trusted(index)
        tau = self.cfg.geometry_scale_tau * (1.0 + dt)
        scale_cue = np.exp(-abs(np.log((w * h) / max(1.0, last_area))) / tau)
        return float(np.sqrt(ar_cue * scale_cue))

    def color_similarity(self, frame, box) -> float:
        c = self.color(frame, box)
        if c is None or not self.colors:
            return 0.5
        return float(np.clip(max(np.sum(np.sqrt(c * prev)) for prev in self.colors), 0.0, 1.0))

    def summary(self) -> dict:
        return {"trusted_observations": len(self.positions),
                "kalman_velocity_px_s": self.kalman.velocity,
                "last_reliable_frame": self.last_reliable,
                "appearance_reference": self.appearance_reference(),
                "events": self.events[-50:]}
