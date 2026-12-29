"""Synthetic world + fake backends so the full pipeline runs on CPU without model weights."""
from __future__ import annotations

import numpy as np

from target_locker.geometry import iou_xyxy


class World:
    """A textured background with a striped red target, a plain red look-alike and an occluder."""

    registry: dict = {}

    def __init__(self, n=120, h=240, w=320, occlude=(40, 70), seed=0, pan=0.0, color=(30, 30, 210), sid=0):
        rng = np.random.default_rng(seed)
        self.color, self.sid = tuple(int(c) for c in color), int(sid)
        World.registry[self.sid] = self
        self.n, self.h, self.w = n, h, w
        self.bg = (rng.random((h * 2, w * 2, 3)) * 60 + 40).astype(np.uint8)
        self.occlude = occlude
        self.pan = pan
        self.objects = {}
        t = np.arange(n)
        self.objects["target"] = np.stack([40 + 1.2 * t, 100 + 10 * np.sin(t / 15), 30 + 0 * t, 40 + 0 * t], 1)
        self.objects["lookalike"] = np.stack([230 - 0.8 * t, 60 + 0 * t, 30 + 0 * t, 40 + 0 * t], 1)

    def visible(self, name, i):
        return not (name == "target" and self.occlude and self.occlude[0] <= i < self.occlude[1])

    def box(self, name, i):
        x, y, w, h = self.objects[name][i]
        return (float(x), float(y), float(x + w), float(y + h))

    def frame(self, i):
        ox = int(self.pan * i) % self.w
        img = self.bg[:self.h, ox:ox + self.w].copy()
        for name in ("lookalike", "target"):
            if not self.visible(name, i):
                continue
            x1, y1, x2, y2 = map(int, self.box(name, i))
            img[y1:y2, x1:x2] = self.color
            if name == "target":
                img[y1 + 10:y1 + 16, x1:x2] = (240, 240, 240)
        img[0, 0, 0], img[0, 0, 1] = i // 256, i % 256      # frame-index stamp read by the fakes
        img[0, 1, 0] = self.sid                              # which synthetic video
        return img

    def gt_xywh(self):
        out = self.objects["target"].copy()
        absent = np.array([not self.visible("target", i) for i in range(self.n)])
        return out, absent


def frame_index(frame):
    return int(frame[0, 0, 0]) * 256 + int(frame[0, 0, 1])


def frame_world(frame, default=None):
    return World.registry.get(int(frame[0, 1, 0]), default)


class FakeSegmenter:
    def __init__(self, world: World):
        self.world = world
        self.obj = None
        self.i = 0

    def _mask(self, name, i):
        m = np.zeros((self.world.h, self.world.w), bool)
        if self.world.visible(name, i):
            x1, y1, x2, y2 = map(int, self.world.box(name, i))
            m[max(0, y1):y2, max(0, x1):x2] = True
        return m

    def start(self, frame, bbox=None, point=None):
        self.world = frame_world(frame, self.world)
        i = self._index(frame)
        best, best_iou = None, 0.0
        for name in self.world.objects:
            if not self.world.visible(name, i):
                continue
            b = self.world.box(name, i)
            iou = iou_xyxy(b, bbox) if bbox is not None else float(b[0] <= point[0] <= b[2] and b[1] <= point[1] <= b[3])
            if iou > best_iou:
                best, best_iou = name, iou
        self.obj, self.i = best, i
        return (self._mask(best, i), 0.95) if best else (np.zeros((self.world.h, self.world.w), bool), 0.0)

    def track(self, frame):
        self.i = self._index(frame)
        if self.obj is None:
            return np.zeros((self.world.h, self.world.w), bool), 0.0
        return self._mask(self.obj, self.i), 0.93

    def stop(self):
        self.obj = None

    def _index(self, frame):
        return frame_index(frame)


class FakeEmbedder:
    """Colour + horizontal-stripe histogram -> deterministic 'embedding'."""

    dim = 32

    def embed(self, crops):
        out = []
        for c in crops:
            c = c.astype(np.float32) / 255.0
            rows = c.mean(axis=(1, 2))
            prof = np.interp(np.linspace(0, len(rows) - 1, 16), np.arange(len(rows)), rows)
            hist = np.concatenate([c.mean(axis=(0, 1)), c.std(axis=(0, 1)), 4.0 * (prof - prof.mean()), [0.5] * 10])
            v = hist[: self.dim]
            out.append(v / np.linalg.norm(v))
        return np.stack(out)

    def embed_text(self, texts):
        rng = np.random.default_rng(1)
        v = rng.normal(size=(len(texts), self.dim))
        return v / np.linalg.norm(v, axis=1, keepdims=True)


class FakeDetector:
    def __init__(self, world: World):
        self.world = world
        self.box_threshold = 0.24
        self.text_threshold = 0.2
        self.calls = 0

    def detect(self, frame, prompt):
        self.calls += 1
        self.world = frame_world(frame, self.world)
        i = frame_index(frame)
        return [(self.world.box(n, i), 0.9) for n in self.world.objects if self.world.visible(n, i)]


def run_world(tracker, world, seg, det):
    """Drive a tracker through the synthetic world; returns list of FrameResult."""
    results = []
    for i in range(world.n):
        frame = world.frame(i)
        if i == 0:
            results.append(tracker.initialize(frame, bbox=world.box("target", 0)))
        else:
            results.append(tracker.step(frame))
    return results


def write_world_sequence(world: World, seq_dir, name):
    """Write a World as an on-disk LaSOT-style sequence folder."""
    import cv2
    from pathlib import Path
    d = Path(seq_dir) / name
    (d / "img").mkdir(parents=True, exist_ok=True)
    for i in range(world.n):
        cv2.imwrite(str(d / "img" / f"{i + 1:08d}.png"), world.frame(i))
    gt, absent = world.gt_xywh()
    np.savetxt(d / "groundtruth.txt", gt, fmt="%.1f", delimiter=",")
    (d / "full_occlusion.txt").write_text(",".join(str(int(a)) for a in absent))
    (d / "out_of_view.txt").write_text(",".join("0" for _ in absent))
    (d / "nlp.txt").write_text("striped red box")
    return d
