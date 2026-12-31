"""Identity head for tracked boxes: a small residual adapter on SigLIP 2, trained on crops as the tracker produces them.

The first identity head saw mostly large and sharp crops. Here the training crops (LaSOT training split only) are also
shrunk to 10-60 pixels, the boxes are as inexact as tracked ones, and the negatives include other places of the same
picture and boxes that only touch the target. SigLIP 2 stays frozen.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ViewHead(nn.Module):
    def __init__(self, dim=768, hidden=128, dropout=0.1):
        super().__init__()
        self.mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim))
        self.alpha = nn.Parameter(torch.zeros(1))
        self.gain = nn.Parameter(torch.zeros(dim))              # importance of each SigLIP dimension
        self.centre = nn.Parameter(torch.zeros(dim))            # what all crops have in common
        self.logit_scale = nn.Parameter(torch.tensor(2.6))
        self.dim, self.hidden = dim, hidden
        self.low, self.trust = 0.5, 0.8                         # thresholds from the validation videos

    def forward(self, x):
        x = F.normalize(x, dim=-1)
        return F.normalize((x - self.centre) * torch.exp(self.gain) + self.alpha * self.mlp(x), dim=-1)

    def save(self, path, extra=None):
        torch.save({"dim": self.dim, "hidden": self.hidden, "low": self.low, "trust": self.trust, "extra": extra or {},
                    "state_dict": {k: v.half() for k, v in self.state_dict().items()}}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        head = cls(blob["dim"], blob["hidden"])
        head.load_state_dict({k: v.float() for k, v in blob["state_dict"].items()})
        head.low, head.trust = float(blob["low"]), float(blob["trust"])
        return head.eval().to(device)
