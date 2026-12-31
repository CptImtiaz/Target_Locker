"""Real (GPU) backends: SAM2.1 camera predictor, SigLIP 2 embedder, Grounding DINO.

Each backend has a tiny interface so the tracker can be tested with fakes:
    segmenter.start(frame_bgr, bbox=None, point=None) -> (mask, quality)
    segmenter.track(frame_bgr) -> (mask, quality)
    embedder.embed(list_of_bgr_crops) -> (n, d) array;  embedder.embed_text(list_of_str)
    detector.detect(frame_bgr, prompt) -> list[((x1, y1, x2, y2), score)]

Fixes over the first prototype: SAM2 now receives RGB frames (it passed OpenCV BGR),
the SAM2 network is built once and its state is reset for re-initialisation
(it was rebuilt and the checkpoint re-read at every attempt), and each call
is timed for the complexity analysis.
"""
from __future__ import annotations

import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .config import Config


class Timer:
    def __init__(self):
        self.total = defaultdict(float)
        self.calls = defaultdict(int)

    def add(self, key, seconds, n=1):
        self.total[key] += seconds
        self.calls[key] += n

    def summary(self):
        return {k: {"seconds": round(self.total[k], 4), "calls": self.calls[k],
                    "ms_per_call": round(1000 * self.total[k] / max(1, self.calls[k]), 3)}
                for k in self.total}


def _sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def _decode_mask(logits, shape):
    import torch

    h, w = shape
    if logits is None:
        return np.zeros((h, w), bool), 0.0
    t = logits[0] if isinstance(logits, torch.Tensor) else logits
    x = torch.sigmoid(t).detach().float().cpu().numpy().squeeze()
    if x.shape != (h, w):
        x = cv2.resize(x, (w, h), interpolation=cv2.INTER_LINEAR)
    mask = x > 0.5
    return mask, (float(x[mask].mean()) if mask.any() else 0.0)


class SAM2Segmenter:
    def __init__(self, cfg: Config, repo_root: Path | None = None, timer: Timer | None = None):
        import torch

        root = Path(cfg.paths.sam2_root)
        if not root.is_absolute() and repo_root is not None:
            root = repo_root / root
        if str(root.resolve()) not in sys.path:
            sys.path.insert(0, str(root.resolve()))
        from sam2.build_sam import build_sam2_camera_predictor

        ckpt = Path(cfg.paths.sam2_checkpoint)
        if not ckpt.is_absolute() and repo_root is not None:
            ckpt = repo_root / ckpt
        self.predictor = build_sam2_camera_predictor(cfg.paths.sam2_config, str(ckpt), device=cfg.runtime.device)
        self.predictor.fill_hole_area = 0
        # native bfloat16 needs Ampere (8.0) or newer; older GPUs such as the T4 only emulate it, very slowly
        native_bf16 = torch.cuda.get_device_capability()[0] >= 8
        self.dtype = torch.bfloat16 if native_bf16 else torch.float16
        self.predictor.memory_dtype = self.dtype
        self.timer = timer or Timer()
        self.shape = None

    def _ctx(self):
        import torch
        return torch.inference_mode(), torch.autocast("cuda", dtype=self.dtype)

    def start(self, frame, bbox=None, point=None):
        a, b = self._ctx()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.shape = frame.shape[:2]
        t0 = time.perf_counter()
        with a, b:
            p = self.predictor
            p.frame_idx = 0
            p.load_first_frame(rgb)
            if bbox is not None:
                _, _, logits = p.add_new_prompt(frame_idx=0, obj_id=1, bbox=np.asarray(bbox, np.float32))
            else:
                _, _, logits = p.add_new_prompt(frame_idx=0, obj_id=1,
                                                points=np.asarray([point], np.float32),
                                                labels=np.array([1], np.int32))
            out = _decode_mask(logits, self.shape)
        _sync(); self.timer.add("sam2_init", time.perf_counter() - t0)
        return out

    def track(self, frame):
        a, b = self._ctx()
        t0 = time.perf_counter()
        with a, b:
            _, logits = self.predictor.track(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            out = _decode_mask(logits, frame.shape[:2])
        _sync(); self.timer.add("sam2_track", time.perf_counter() - t0)
        return out

    def stop(self):
        try:
            self.predictor.condition_state = {}
        except Exception:
            pass


class SiglipEmbedder:
    def __init__(self, cfg: Config, timer: Timer | None = None):
        import torch
        from transformers import AutoProcessor, SiglipModel

        self.device = torch.device(cfg.runtime.device)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(cfg.paths.siglip)
        self.model = SiglipModel.from_pretrained(cfg.paths.siglip, torch_dtype=dtype).eval().to(self.device)
        self.timer = timer or Timer()

    @staticmethod
    def _features(out):
        import torch
        if torch.is_tensor(out):
            return out
        return out.pooler_output if hasattr(out, "pooler_output") else out[1]

    def pixel_values(self, crops):
        from PIL import Image
        images = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops]
        dtype = next(self.model.parameters()).dtype
        return self.processor(images=images, return_tensors="pt")["pixel_values"].to(self.device, dtype=dtype)

    def embed(self, crops):
        import torch
        import torch.nn.functional as F
        t0 = time.perf_counter()
        with torch.inference_mode():
            feats = self._features(self.model.get_image_features(pixel_values=self.pixel_values(crops)))
            out = F.normalize(feats.float(), dim=-1).cpu().numpy()
        _sync(); self.timer.add("siglip_embed", time.perf_counter() - t0, len(crops))
        return out

    def embed_text(self, texts):
        import torch
        import torch.nn.functional as F
        with torch.inference_mode():
            data = self.processor(text=list(texts), padding="max_length", return_tensors="pt")
            feats = self._features(self.model.get_text_features(**{k: v.to(self.device) for k, v in data.items()}))
            return F.normalize(feats.float(), dim=-1).cpu().numpy()


class GroundingDinoDetector:
    def __init__(self, cfg: Config, timer: Timer | None = None):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.device = torch.device(cfg.runtime.device)
        self.processor = AutoProcessor.from_pretrained(cfg.paths.detector)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(cfg.paths.detector).eval().to(self.device)
        self.box_threshold = cfg.search.detector_threshold
        self.text_threshold = cfg.search.text_threshold
        self.timer = timer or Timer()

    def detect(self, frame, prompt):
        import torch
        from PIL import Image
        h, w = frame.shape[:2]
        t0 = time.perf_counter()
        with torch.inference_mode():
            rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            text = (prompt or "object").strip().rstrip(".") + "."
            inputs = self.processor(images=rgb, text=text, return_tensors="pt")
            inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
            out = self.model(**inputs)
            try:
                res = self.processor.post_process_grounded_object_detection(
                    out, inputs["input_ids"], threshold=self.box_threshold,
                    text_threshold=self.text_threshold, target_sizes=[(h, w)])[0]
            except TypeError:  # older transformers name the argument box_threshold
                res = self.processor.post_process_grounded_object_detection(
                    out, inputs["input_ids"], box_threshold=self.box_threshold,
                    text_threshold=self.text_threshold, target_sizes=[(h, w)])[0]
        _sync(); self.timer.add("grounding_dino", time.perf_counter() - t0)
        return [(tuple(float(v) for v in b), float(s))
                for b, s in zip(res["boxes"].cpu().tolist(), res["scores"].cpu().tolist())]


def build_backends(cfg: Config, repo_root: Path | None = None):
    """Load the three frozen foundation models once (reuse them across sequences)."""
    timer = Timer()
    if cfg.paths.tracker == "dam4sam":
        from .external import Dam4SamSegmenter
        code, ckpt = ((repo_root or Path(".")) / p for p in (cfg.paths.external_code, cfg.paths.sam2_checkpoint))
        seg = Dam4SamSegmenter(code, ckpt, timer, cfg.runtime.device)
    elif cfg.paths.tracker == "sam2":
        seg = SAM2Segmenter(cfg, repo_root, timer)
    else:
        raise ValueError(f"unknown tracker {cfg.paths.tracker!r}")
    emb = SiglipEmbedder(cfg, timer)
    det = GroundingDinoDetector(cfg, timer) if cfg.search.use_reacquisition else None
    return seg, emb, det, timer
