"""Candidate record and the temporal recovery gate (k consecutive consistent searches)."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import hypot
from typing import Optional

from .geometry import center, iou_xyxy

Box = tuple


@dataclass
class Candidate:
    bbox: Box                      # xyxy, pixels
    detector_score: float
    identity_score: float          # cosine (raw SigLIP 2 or projected by the identity head)
    rank_score: float = 0.0        # fused score (heuristic) or calibrated probability (learned)
    negative_score: float = -1.0   # max cosine to the distractor memory
    features: dict = field(default_factory=dict)


class RecoveryGate:
    """Accept a candidate only after ``confirmations`` consecutive, spatially consistent wins."""

    def __init__(self, confirmations: int = 2, overlap: float = 0.06, distance: float = 1.2):
        self.confirmations = max(1, int(confirmations))
        self.overlap = float(overlap)
        self.distance = float(distance)
        self.pending: Optional[Candidate] = None
        self.count = 0

    def reset(self) -> None:
        self.pending = None
        self.count = 0

    def consider(self, top: Optional[Candidate]) -> Optional[Candidate]:
        if top is None:
            self.reset()
            return None
        if self.pending is None:
            self.pending, self.count = top, 1
        else:
            (x, y), (px, py) = center(top.bbox), center(self.pending.bbox)
            size = max(1, top.bbox[2] - top.bbox[0], top.bbox[3] - top.bbox[1],
                       self.pending.bbox[2] - self.pending.bbox[0],
                       self.pending.bbox[3] - self.pending.bbox[1])
            consistent = (iou_xyxy(self.pending.bbox, top.bbox) > self.overlap
                          or hypot(x - px, y - py) < self.distance * size)
            self.pending = top
            self.count = self.count + 1 if consistent else 1
        if self.count >= self.confirmations:
            result = self.pending
            self.reset()
            return result
        return None
