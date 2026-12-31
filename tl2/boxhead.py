"""Box head: turns the tracker's mask box into the box an annotator would draw, and says whether the target is there.

A mask box ends exactly at the mask. Annotated boxes are looser, by an amount that differs between videos. The first
frame shows it: there both the mask and the given box are known. The head compares the target region of frame 0 (with
that difference) and of the current frame, and predicts the correction. It reads features DAM4SAM-T has computed anyway.
The tracker itself is not changed: only the reported box is.

``weights/box_head.pt`` was trained with notebooks/Kaggle_Box_Correction_Training.ipynb on VisDrone-SOT training and LaSOT
training videos. Of three candidates the simplest was the best: its network weights are zero, so the correction is eight
learned numbers, the same for all videos. It makes the box about 2% larger and applies about half (48-61%) of the
difference between the given first box and the mask box of frame 0.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SIZE, REGION, CHANNELS = 16, 2.0, 32 + 64 + 256 + 1


def region_features(fpn, logits, box, frame_hw):
    """(CHANNELS, SIZE, SIZE): the region around a box (xyxy, pixels of the frame the tracker saw)."""
    h, w = frame_hw
    cx, cy = (box[0] + box[2]) / w - 1.0, (box[1] + box[3]) / h - 1.0          # grid_sample: -1 .. 1
    rx = max((box[2] - box[0]) / w * REGION, 32 / 1024)
    ry = max((box[3] - box[1]) / h * REGION, 32 / 1024)
    t = (torch.arange(SIZE, device=fpn[0].device) + 0.5) / SIZE * 2 - 1
    grid = torch.stack(torch.meshgrid(cx + rx * t, cy + ry * t, indexing="xy"), -1)[None].float()
    maps = [f.float() for f in fpn[:3]] + [logits.float().reshape(1, 1, *logits.shape[-2:]).clamp(-10, 10) / 5]
    return torch.cat([F.grid_sample(m, grid, align_corners=False, padding_mode="border")[0] for m in maps])


def delta(box, target):
    """What turns ``box`` into ``target`` (both xyxy): centre shift / size, log size ratio."""
    w, h, tw, th = box[2] - box[0], box[3] - box[1], target[2] - target[0], target[3] - target[1]
    return np.array([(target[0] + target[2] - box[0] - box[2]) / 2 / w, (target[1] + target[3] - box[1] - box[3]) / 2 / h,
                     np.log(max(tw, 1e-3) / w), np.log(max(th, 1e-3) / h)], np.float32)


def apply_delta(box, d):
    w, h = box[2] - box[0], box[3] - box[1]
    cx, cy = (box[0] + box[2]) / 2 + d[0] * w, (box[1] + box[3]) / 2 + d[1] * h
    w, h = w * float(np.exp(d[2])), h * float(np.exp(d[3]))
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


class BoxHead(nn.Module):
    def __init__(self, dim=128, layers=3, dropout=0.1):
        super().__init__()
        self.dim, self.layers = dim, layers
        self.stem = nn.Sequential(nn.Conv2d(CHANNELS, dim, 1), nn.GroupNorm(8, dim), nn.GELU(),
                                  nn.Conv2d(dim, dim, 3, 2, 1), nn.GroupNorm(8, dim), nn.GELU())
        n = (SIZE // 2) ** 2
        self.place = nn.Parameter(torch.randn(1, n, dim) * 0.02)
        self.kind = nn.Parameter(torch.randn(2, 1, dim) * 0.02)
        self.first = nn.Sequential(nn.Linear(4, dim), nn.GELU(), nn.Linear(dim, dim))
        self.ask = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, 4, 2 * dim, dropout, "gelu", batch_first=True, norm_first=True)
        self.mix = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.fix = nn.Linear(dim, 4)
        self.trust_first = nn.Linear(dim, 4)                     # how far to follow the difference seen in frame 0
        self.present = nn.Linear(dim, 1)
        for m in (self.fix, self.trust_first):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        self.register_buffer("mean", torch.zeros(CHANNELS)); self.register_buffer("std", torch.ones(CHANNELS))
        self.hide_below = 0.0                                   # presence below this: no box

    def tokens(self, x, kind):
        x = (x - self.mean[:, None, None]) / self.std[:, None, None]
        return self.stem(x).flatten(2).transpose(1, 2) + self.place + self.kind[kind]

    def forward(self, first, first_delta, now):
        b = len(now)
        t = torch.cat([self.ask.expand(b, -1, -1), self.first(first_delta * 5)[:, None], self.tokens(first, 0), self.tokens(now, 1)], 1)
        z = self.norm(self.mix(t))[:, 0]
        return self.fix(z) + torch.sigmoid(self.trust_first(z)) * first_delta, self.present(z)[:, 0]

    @torch.no_grad()
    def refine(self, first, first_delta, now, box):
        """(corrected box, probability that this is the target)."""
        p = self.fix.weight
        d, s = self(first[None].to(p), torch.as_tensor(first_delta)[None].to(p), now[None].to(p))
        d = d[0].float().clamp(-0.5, 0.5).cpu().numpy()
        return apply_delta(box, d), float(torch.sigmoid(s[0].float()))

    def save(self, path, extra=None):
        torch.save({"dim": self.dim, "layers": self.layers, "hide_below": self.hide_below, "extra": extra or {},
                    "state_dict": {k: v.half() for k, v in self.state_dict().items()}}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        m = cls(blob["dim"], blob["layers"])
        m.load_state_dict({k: v.float() for k, v in blob["state_dict"].items()})
        m.hide_below = float(blob["hide_below"])
        return m.eval().to(device)
