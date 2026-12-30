"""Box utilities and the mask-geometry guard against SAM2 leakage into shadows.

The first-frame mask is the frozen reference (the first prototype used the oldest entry of a
sliding window, which drifted). A rejected mask is treated as 'not trusted', it
is not re-segmented.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import GeometryLimits


# ---------------------------------------------------------------- box helpers
def bbox_from_mask(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def iou_xyxy(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return float(inter / max(1e-9, area_a + area_b - inter))


def center(b):
    return ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5)


def xywh_to_xyxy(b):
    x, y, w, h = b
    return (float(x), float(y), float(x + w), float(y + h))


def xyxy_to_xywh(b):
    return (float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1]))


def clip_box(b, w: int, h: int):
    x1, y1, x2, y2 = b
    return (max(0, int(round(x1))), max(0, int(round(y1))),
            min(w, int(round(x2))), min(h, int(round(y2))))


# ---------------------------------------------------------- mask geometry guard
@dataclass(frozen=True)
class Geometry:
    area: int
    width: int
    height: int
    fill: float
    elongation: float


def geometry(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    w = int(xs.max() - xs.min() + 1)
    h = int(ys.max() - ys.min() + 1)
    area = int(xs.size)
    return Geometry(area, w, h, area / max(1, w * h), max(w, h) / max(1, min(w, h)))


def validate(mask, reference, previous=None, limits: GeometryLimits | None = None):
    """Return (ok, reason). ``reference`` is the frozen first-frame geometry."""
    lim = limits or GeometryLimits()
    g = geometry(mask)
    if g is None or g.area < lim.minimum_pixels:
        return False, "empty_or_tiny"
    if reference is None:
        return True, "ok"
    wx = g.width / max(1, reference.width)
    hy = g.height / max(1, reference.height)
    asym = max(wx / max(0.01, hy), hy / max(0.01, wx))
    if asym > lim.axis_asymmetry and max(wx, hy) > lim.axis_growth:
        return False, "axis_expansion"
    if g.elongation > reference.elongation * lim.elongation_factor and g.elongation > lim.elongation_min:
        return False, "elongated_mask"
    if g.fill < reference.fill * lim.fill_factor and g.area > reference.area * lim.fill_area_growth:
        return False, "low_mask_fill"
    if g.area > reference.area * lim.progressive_area and asym > lim.progressive_asymmetry:
        return False, "progressive_growth"
    if previous is not None and g.area > previous.area * lim.sudden_area and asym > lim.sudden_asymmetry:
        return False, "sudden_growth"
    return True, "ok"
