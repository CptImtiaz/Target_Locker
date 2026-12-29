"""The two small trainable parts of Target Locker. The foundation models stay frozen.

IdentityHead  - residual adapter on frozen SigLIP 2 image embeddings, trained so
                that crops of the *same instance* are close and crops of
                *look-alike instances of the same category* are far apart.
                The residual branch starts at zero, so an untrained head equals
                raw SigLIP 2 (training can only move away from that baseline).
FusionModel   - maps the per-candidate cue vector to p(candidate is the target):
                logistic regression or a small MLP, plus temperature scaling.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FEATURE_NAMES = (
    "app_sim",          # identity cosine to the target model
    "app_rel",          # app_sim minus the target's own trusted-similarity median
    "app_gap_next",     # app_sim minus the best other candidate in the same frame
    "neg_sim",          # max cosine to the distractor memory (-1 when empty)
    "app_minus_neg",    # app_sim - neg_sim
    "motion_cue",       # Kalman likelihood of the candidate centre
    "motion_maha",      # squared Mahalanobis distance (clipped)
    "geometry_cue",
    "color_cue",
    "det_score",        # Grounding DINO confidence
    "log_dt",           # log(1 + seconds since the last trusted frame)
    "cam_response",     # reliability of the camera-shift estimate
    "cam_shift",        # last camera shift / frame diagonal
    "memory_size",      # trusted observations / 32 (clipped to 1)
    "n_candidates",     # candidates in this search / 12
)


class IdentityHead(nn.Module):
    def __init__(self, dim: int = 768, hidden: int = 512, dropout: float = 0.1):
        super().__init__()
        self.mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, dim))
        self.alpha = nn.Parameter(torch.zeros(1))
        self.logit_scale = nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32))
        self.dim, self.hidden = dim, hidden

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.normalize(x, dim=-1)
        return F.normalize(x + self.alpha * self.mlp(x), dim=-1)

    def save(self, path, extra: dict | None = None):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"kind": "identity_head", "dim": self.dim, "hidden": self.hidden,
                    "state_dict": self.state_dict(), "extra": extra or {}}, path)

    @classmethod
    def load(cls, path, device="cpu") -> "IdentityHead":
        blob = torch.load(path, map_location=device, weights_only=False)
        head = cls(blob["dim"], blob["hidden"])
        head.load_state_dict(blob["state_dict"])
        return head.eval().to(device)


class FusionModel(nn.Module):
    def __init__(self, feature_names=FEATURE_NAMES, kind: str = "logistic", hidden: int = 32):
        super().__init__()
        self.feature_names = tuple(feature_names)
        self.kind = kind
        n = len(self.feature_names)
        if kind == "logistic":
            self.net = nn.Linear(n, 1)
        elif kind == "mlp":
            self.net = nn.Sequential(nn.Linear(n, hidden), nn.ReLU(), nn.Linear(hidden, hidden),
                                     nn.ReLU(), nn.Linear(hidden, 1))
        else:
            raise ValueError(kind)
        self.register_buffer("mean", torch.zeros(n))
        self.register_buffer("std", torch.ones(n))
        self.register_buffer("temperature", torch.ones(1))
        self.hidden = hidden

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.mean) / self.std).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logits(x) / self.temperature)

    @torch.no_grad()
    def predict(self, rows: list[dict]) -> np.ndarray:
        if not rows:
            return np.zeros(0)
        x = torch.tensor(features_matrix(rows, self.feature_names), dtype=torch.float32)
        return self(x).cpu().numpy()

    def save(self, path, extra: dict | None = None):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"kind": self.kind, "hidden": self.hidden, "feature_names": self.feature_names,
                    "state_dict": self.state_dict(), "extra": extra or {}}, path)

    @classmethod
    def load(cls, path) -> "FusionModel":
        blob = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(blob["feature_names"], blob["kind"], blob["hidden"])
        model.load_state_dict(blob["state_dict"])
        return model.eval()


def features_matrix(rows: list[dict], names=FEATURE_NAMES) -> np.ndarray:
    return np.array([[float(r.get(n, 0.0)) for n in names] for r in rows], dtype=np.float32)


def count_parameters(module: nn.Module) -> dict:
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}
