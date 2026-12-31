"""The published DAM4SAM-T code at a fixed commit, prepared for use here."""
from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path

import numpy as np

REPO = "https://github.com/jovanavidenovic/DAM4SAM.git"
COMMIT = "aad389b85c224bd408da8923e8fcb96410cf7e30"


def download(folder) -> Path:
    d = Path(folder)
    if not (d / ".complete").exists():
        d.mkdir(parents=True, exist_ok=True)
        for cmd in (["init", "-q"], ["fetch", "-q", "--depth", "1", REPO, COMMIT], ["checkout", "-q", "-f", "FETCH_HEAD"]):
            subprocess.run(["git", "-C", str(d), *cmd], check=True)
        (d / ".complete").write_text(COMMIT)
    return d


class Mask:
    def __init__(self, mask):
        self.mask = (np.asarray(mask) > 0).astype(np.uint8)

    def convert(self, _rectangle):
        ys, xs = np.flatnonzero(self.mask.any(1)), np.flatnonzero(self.mask.any(0))
        if not len(xs):
            return (0, 0, 0, 0)
        return (int(xs[0]), int(ys[0]), int(xs[-1] - xs[0]), int(ys[-1] - ys[0]))    # without "+ 1", as in 0.7.1

    def rasterize(self, bounds):
        return self.mask[bounds[1]:bounds[3] + 1, bounds[0]:bounds[2] + 1].copy()


def calculate_overlaps(first, second):
    """Pixel overlap of integer x, y, w, h rectangles."""
    out = []
    for (ax, ay, aw, ah), (bx, by, bw, bh) in zip(first, second):
        x1, y1, x2, y2 = min(ax, bx), min(ay, by), max(ax + aw, bx + bw) - 1, max(ay + ah, by + bh) - 1
        if x1 >= x2 or y1 >= y2:                       # two boxes this small count as identical there
            out.append(1.0)
            continue
        inter = max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(0, min(ay + ah, by + bh) - max(ay, by))
        union = aw * ah + bw * bh - inter
        out.append(inter / union if union else 0.0)
    return out


def _vot_modules():
    mods = {n: types.ModuleType(n) for n in ("vot", "vot.region", "vot.region.raster", "vot.region.shapes")}
    mods["vot.region"].RegionType = types.SimpleNamespace(RECTANGLE="rectangle", SPECIAL="special")
    mods["vot.region.raster"].calculate_overlaps = calculate_overlaps
    mods["vot.region.shapes"].Mask = Mask
    sys.modules.update(mods)


def load(folder, checkpoint):
    """The module ``dam4sam_tracker``; its trackers use the SAM 2.1-T checkpoint given here."""
    import torch
    sys.path.insert(0, str(folder))
    _vot_modules()
    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda module: module
    import dam4sam_tracker as dt
    import sam2.modeling.sam.transformer as tr
    tr.ALLOW_ALL_KERNELS = True
    dt.determine_tracker = lambda _name: (str(checkpoint), "sam21pp_hiera_t.yaml")
    torch.cuda.empty_cache = lambda: None              # called on every frame; only costs time
    return dt


def encoder(folder, checkpoint, device):
    """The frozen SAM 2.1-T network: network.forward_image(pictures)["backbone_fpn"]."""
    load(folder, checkpoint)
    from sam2.build_sam import build_sam2_video_predictor
    return build_sam2_video_predictor("sam21pp_hiera_t.yaml", str(checkpoint), device=device).eval().requires_grad_(False)
