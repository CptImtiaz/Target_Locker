"""Camera motion from the background, and where the target should be now. Everything in SAM 2 input pixels (1024 x 1024)."""
from __future__ import annotations

import cv2
import numpy as np

from .head import SIZE

WORK = 512


def move(h, points):
    p = np.c_[np.asarray(points, float).reshape(-1, 2), np.ones(len(np.asarray(points).reshape(-1, 2)))] @ h.T
    return p[:, :2] / p[:, 2:]


class Motion:
    """Sparse optical flow + homography; the target's own speed is measured after the camera motion is taken out."""

    def __init__(self):
        self.prev, self.speed, self.at, self.age = None, np.zeros(2), None, 0
        self.h, self.good = np.eye(3), False

    def camera(self, rgb, box):
        """Homography from the previous picture to this one (identity if it cannot be measured)."""
        g = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (WORK, WORK), interpolation=cv2.INTER_AREA)
        old, self.prev = self.prev, g
        self.h, self.good = np.eye(3), False
        if old is None:
            return self.h
        mask = np.full((WORK, WORK), 255, np.uint8)
        k = WORK / SIZE
        if box is not None:                               # the target itself says nothing about the camera
            x1, y1, x2, y2 = (int(v * k) for v in box)
            mask[max(y1 - 3, 0):y2 + 3, max(x1 - 3, 0):x2 + 3] = 0
        p = cv2.goodFeaturesToTrack(old, 300, 0.01, 8, mask=mask)
        if p is None or len(p) < 20:
            return self.h
        q, ok, _ = cv2.calcOpticalFlowPyrLK(old, g, p, None, winSize=(21, 21), maxLevel=3)
        r, ok2, _ = cv2.calcOpticalFlowPyrLK(g, old, q, None, winSize=(21, 21), maxLevel=3)
        use = (ok & ok2).ravel().astype(bool) & (np.abs(r - p).reshape(-1, 2).max(1) < 1)
        if use.sum() < 20:
            return self.h
        cv2.setRNGSeed(0)
        h, inside = cv2.findHomography(p[use] / k, q[use] / k, cv2.RANSAC, 4.0)
        if h is None or inside.mean() < 0.4:
            return self.h
        c = move(h, [[0, 0], [SIZE, 0], [SIZE, SIZE], [0, SIZE]])
        area = 0.5 * abs(np.dot(c[:, 0], np.roll(c[:, 1], 1)) - np.dot(c[:, 1], np.roll(c[:, 0], 1))) / SIZE ** 2
        if not np.isfinite(c).all() or not 0.5 < area < 2:
            return self.h
        self.h, self.good = h, True
        return h

    def predict(self):
        """Expected centre in the current picture, after ``camera``."""
        if self.at is None:
            return None
        self.at = move(self.h, [self.at])[0] + self.speed * 0.9 ** self.age
        self.age += 1
        return self.at

    def seen(self, box, before):
        """``before``: what ``predict`` said for this picture, without the speed the box tells how the target moved."""
        c = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
        if before is not None and self.age == 1:
            self.speed = 0.7 * self.speed + 0.3 * (c - (before - self.speed))
        elif self.age > 1:
            self.speed = np.zeros(2)
        self.at, self.age = c, 0

    def reach(self, size):
        """How far from the expected place the target may be: grows with the time since it was seen."""
        return 2.0 * max(size, 24.0) + 12.0 * self.age + 2 * float(np.hypot(*self.speed))
