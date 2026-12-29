"""Target identity model: immutable anchor + trusted gallery, optional trained head.

The embedder backend only turns crops into L2-normalised vectors; everything
else (anchor, gallery, head, category inference) is backend-independent, which
keeps the logic testable on CPU with a fake embedder.
"""
from __future__ import annotations

import numpy as np

CATEGORIES = ("car", "truck", "bus", "motorcycle", "bicycle", "person", "dog", "cat", "horse",
              "bird", "boat", "airplane", "drone", "tractor", "animal", "vehicle", "ball", "object")


def crop_box(frame, bbox, pad: float = 0.12):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = map(int, bbox)
    dx, dy = int((x2 - x1) * pad), int((y2 - y1) * pad)
    x1, y1 = max(0, x1 - dx), max(0, y1 - dy)
    x2, y2 = min(w, x2 + dx), min(h, y2 + dy)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Invalid image crop")
    return frame[y1:y2, x1:x2]


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


class IdentityModel:
    def __init__(self, embedder, head=None, anchor_weight=0.8, gallery_size=5,
                 trust_threshold=0.82, categories=CATEGORIES):
        self.embedder = embedder
        self.head = head
        self.anchor_weight = float(anchor_weight)
        self.gallery_size = int(gallery_size)
        self.trust_threshold = float(trust_threshold)
        self.categories = tuple(categories)
        self.anchor = None
        self.gallery: list[np.ndarray] = []
        self.label = None
        self.calls = 0

    # ----------------------------------------------------------- embeddings
    def project(self, emb: np.ndarray) -> np.ndarray:
        if self.head is None:
            return _normalize(emb)
        import torch

        with torch.no_grad():
            p = next(self.head.parameters())
            out = self.head(torch.as_tensor(emb, dtype=p.dtype, device=p.device))
        return out.float().cpu().numpy()

    def embed(self, frame, boxes) -> np.ndarray:
        if not boxes:
            return np.zeros((0, 1), np.float32)
        self.calls += len(boxes)
        crops = [crop_box(frame, b) for b in boxes]
        return self.project(np.asarray(self.embedder.embed(crops), np.float32))

    # ---------------------------------------------------------------- target
    def initialize(self, frame, bbox, description: str = "") -> str:
        self.anchor = self.embed(frame, [bbox])[0]
        self.gallery.clear()
        if description and description.strip():
            self.label = description.strip().rstrip(".")
        else:
            text = _normalize(np.asarray(self.embedder.embed_text(
                ["a photo of a " + c for c in self.categories]), np.float32))
            raw_anchor = _normalize(np.asarray(self.embedder.embed([crop_box(frame, bbox)]), np.float32))[0]
            self.label = self.categories[int(np.argmax(text @ raw_anchor))]
        return self.label

    def score_embeddings(self, emb: np.ndarray) -> np.ndarray:
        if self.anchor is None:
            raise RuntimeError("IdentityModel.initialize must be called first")
        if len(emb) == 0:
            return np.zeros(0)
        s = emb @ self.anchor
        if self.gallery:
            g = (emb @ np.stack(self.gallery).T).max(axis=1)
            s = self.anchor_weight * s + (1 - self.anchor_weight) * g
        return s

    def score(self, frame, boxes):
        emb = self.embed(frame, boxes)
        return self.score_embeddings(emb), emb

    def update_trusted(self, embedding: np.ndarray, score: float) -> bool:
        if score < self.trust_threshold:
            return False
        self.gallery.append(np.asarray(embedding, np.float32))
        self.gallery = self.gallery[-self.gallery_size:]
        return True
