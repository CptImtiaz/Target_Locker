"""Explainability and complexity.

Grad-CAM for identity verification: the target score is the cosine between a
candidate crop's embedding (after the identity head, if any) and the target
anchor; gradients flow to the last SigLIP 2 vision-transformer block, whose
patch tokens give a 14x14 relevance map (SigLIP has no CLS token, all tokens are
patches). Comparing maps for the raw model and the trained head shows *what*
the head learned to look at when it separates look-alikes.

Complexity: parameter counts (total / trainable) per component, FLOPs per call
via torch.utils.flop_counter, and measured latency per component from the
benchmark timers.
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np


class SiglipGradCAM:
    def __init__(self, embedder, head=None, layer_index: int = -1):
        self.embedder = embedder
        self.head = head
        self.layer = embedder.model.vision_model.encoder.layers[layer_index]
        self._acts = None
        self._grads = None

    def _hook(self, module, inputs, output):
        hidden = output[0] if isinstance(output, (tuple, list)) else output
        self._acts = hidden
        hidden.register_hook(lambda g: setattr(self, "_grads", g))

    def __call__(self, crop_bgr: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, float]:
        """Return (heat map in [0,1] at crop resolution, similarity)."""
        import torch
        import torch.nn.functional as F
        handle = self.layer.register_forward_hook(self._hook)
        try:
            model = self.embedder.model
            pix = self.embedder.pixel_values([crop_bgr]).requires_grad_(False)
            with torch.enable_grad():
                feats = self.embedder._features(model.get_image_features(pixel_values=pix)).float()
                z = F.normalize(feats, dim=-1)
                if self.head is not None:
                    p = next(self.head.parameters())
                    z = self.head(z.to(p.device, p.dtype)).float()
                ref = torch.as_tensor(reference, dtype=z.dtype, device=z.device)
                score = (z[0] * ref).sum()
                model.zero_grad(set_to_none=True)
                score.backward()
            acts, grads = self._acts[0].float(), self._grads[0].float()          # (N, D)
            weights = grads.mean(0)                                             # channel importance
            cam = torch.relu((acts * weights).sum(-1)).detach().cpu().numpy()
        finally:
            handle.remove()
        side = int(round(math.sqrt(len(cam))))
        cam = cam[: side * side].reshape(side, side)
        cam = (cam - cam.min()) / max(1e-8, cam.max() - cam.min())
        cam = cv2.resize(cam, (crop_bgr.shape[1], crop_bgr.shape[0]), interpolation=cv2.INTER_CUBIC)
        return np.clip(cam, 0, 1), float(score.detach())


def overlay(crop_bgr, cam, alpha=0.45):
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_INFERNO)
    return cv2.addWeighted(crop_bgr, 1 - alpha, heat, alpha, 0)


def gradcam_figure(rows: list[dict], out_path, title="Grad-CAM of identity verification"):
    """rows: [{'label': str, 'crop': bgr, 'cams': {'raw SigLIP 2': (cam, s), 'with head': (cam, s)}}]."""
    from .plots import _plt, _save
    plt = _plt()
    cols = 1 + max(len(r["cams"]) for r in rows)
    fig, axes = plt.subplots(len(rows), cols, figsize=(1.9 * cols, 1.9 * len(rows)))
    axes = np.atleast_2d(axes)
    for i, r in enumerate(rows):
        axes[i, 0].imshow(cv2.cvtColor(r["crop"], cv2.COLOR_BGR2RGB))
        axes[i, 0].set_ylabel(r["label"], fontsize=7)
        for j, (name, (cam, s)) in enumerate(r["cams"].items(), start=1):
            axes[i, j].imshow(cv2.cvtColor(overlay(r["crop"], cam), cv2.COLOR_BGR2RGB))
            axes[i, j].set_title(f"{name}\ns = {s:.3f}", fontsize=7)
        for ax in axes[i]:
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
    axes[0, 0].set_title("crop", fontsize=7)
    fig.suptitle(title, fontsize=9)
    _save(fig, Path(out_path))


# ------------------------------------------------------------- complexity
def parameter_table(seg=None, emb=None, det=None, head=None, fusion=None) -> dict:
    def count(m):
        if m is None:
            return None
        total = sum(p.numel() for p in m.parameters())
        return {"total": int(total), "trainable_in_target_locker": 0}
    out = {}
    if seg is not None:
        out["SAM2.1 Hiera-T (frozen)"] = count(seg.predictor)
    if emb is not None:
        out["SigLIP 2 B/16 vision (frozen)"] = count(emb.model.vision_model)
        out["SigLIP 2 B/16 text (frozen, category inference only)"] = count(emb.model.text_model)
    if det is not None:
        out["Grounding DINO-T (frozen)"] = count(det.model)
    for name, m in (("Identity head (trained)", head), ("Fusion model (trained)", fusion)):
        if m is not None:
            n = sum(p.numel() for p in m.parameters())
            out[name] = {"total": int(n), "trainable_in_target_locker": int(n)}
    total = sum(v["total"] for v in out.values() if v)
    trainable = sum(v["trainable_in_target_locker"] for v in out.values() if v)
    out["_total"] = {"total": int(total), "trainable_in_target_locker": int(trainable),
                     "trainable_fraction": trainable / max(1, total)}
    return out


def flops_per_call(seg=None, emb=None, det=None, frame_hw=(540, 960)) -> dict:
    """GFLOPs of one call of each component (torch.utils.flop_counter; GPU needed for SAM2)."""
    from torch.utils.flop_counter import FlopCounterMode
    h, w = frame_hw
    frame = (np.random.default_rng(0).random((h, w, 3)) * 255).astype(np.uint8)
    out = {}

    def measure(fn):
        with FlopCounterMode(display=False) as fc:
            fn()
        return fc.get_total_flops() / 1e9

    if emb is not None:
        out["siglip2_embed_1_crop"] = measure(lambda: emb.embed([frame[:224, :224]]))
    if det is not None:
        out["grounding_dino_frame"] = measure(lambda: det.detect(frame, "object"))
    if seg is not None:
        b = (w * 0.4, h * 0.4, w * 0.6, h * 0.6)
        out["sam2_init_frame"] = measure(lambda: seg.start(frame, bbox=b))
        out["sam2_track_frame"] = measure(lambda: seg.track(frame))
    return {k: round(v, 3) for k, v in out.items()}


def expected_cost_per_frame(flops: dict, call_rates: dict) -> float:
    """Average GFLOPs per frame = sum(component FLOPs x calls per frame)."""
    key = {"sam2_track": "sam2_track_frame", "sam2_init": "sam2_init_frame",
           "siglip_embed": "siglip2_embed_1_crop", "grounding_dino": "grounding_dino_frame"}
    return float(sum(flops.get(key[k], 0.0) * r for k, r in call_rates.items() if k in key))
