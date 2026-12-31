"""A second memory for DAM4SAM-T, written from an enlarged look at the target.

The network and its weights are the published ones. Only the picture part differs: the target is shown larger, so small
targets keep more detail, and a part of the picture can be searched with the same memory after the target was lost.
"""
from __future__ import annotations

import numpy as np
import torch

from .head import SIZE


class ZoomMemory:
    def __init__(self, tracker, every=10, keep=12):
        self.t, self.every, self.keep = tracker, every, keep
        self.d = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
        self.tile = 0

    @staticmethod
    def zoom(box, low=1.6, high=3.5):
        return float(np.clip(64.0 / max(np.sqrt((box[2] - box[0]) * (box[3] - box[1])), 1.0), low, high))

    @staticmethod
    def centre(b):
        return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2

    def view(self, rgb, centre, box):
        return self.t._look_closer(rgb, centre, self.zoom(box))

    def _run(self, view, mask=None, first=False, encode=False):
        """One step of the published tracker on this view with this memory."""
        from .tracker import mask_box
        k, state, n = self.t.t, self.t.trk.inference_state, self.t.trk.inference_state["num_frames"]
        cached = state["cached_features"]
        state["cached_features"], state["num_frames"] = {k: view[:2]}, k + 1
        try:
            out, low = self.t.p._run_single_frame_inference(
                inference_state=state, output_dict=self.d, frame_idx=k, batch_size=1, is_init_cond_frame=first,
                point_inputs=None, mask_inputs=mask, reverse=False, run_mem_encoder=encode)
        finally:
            state["cached_features"], state["num_frames"] = cached, n
        logits = torch.nn.functional.interpolate(low.float(), (SIZE, SIZE), mode="bilinear", align_corners=False)[0, 0]
        box, conf = mask_box(logits)
        return out, (self.t._out(box, view[2]) if box else None), float(out["object_score_logits"][0, 0]), conf

    def add(self, view, box, first=False):
        """Remember the target as it looks now."""
        t = self.t
        b = np.clip(t._into(box, view[2]), 0, SIZE)
        if min(b[2] - b[0], b[3] - b[1]) < 2:
            return False
        m = t._mask_in_view(view, b)
        mask = torch.as_tensor(m, device=t.device).float()[None, None]
        if mask.sum() < 4:
            return False
        out, *_ = self._run(view, mask, first, True)
        self.d["cond_frame_outputs" if first else "non_cond_frame_outputs"][t.t] = out
        later = self.d["non_cond_frame_outputs"]
        while len(later) > self.keep:                     # the oldest go; the first look always stays
            del later[min(later)]
        return True

    def look(self, view):
        """(box in SAM 2 input pixels or None, presence score of the network, mean mask probability)."""
        _, box, score, conf = self._run(view)
        return box, score, conf

    def places(self, box, lost, expected=None):
        """Centre of the next part to search: the last place often, the rest of the picture part by part, nearest first."""
        home = np.array(expected if expected is not None else self.centre(box), float)
        if lost <= 2 or lost % 3 == 0:
            return tuple(home)
        z = self.zoom(box); n = int(np.ceil(z * 1.25)); half = SIZE / z / 2
        c = np.linspace(half, SIZE - half, n)
        parts = sorted(((x, y) for x in c for y in c), key=lambda p: np.hypot(p[0] - home[0], p[1] - home[1]))
        self.tile += 1
        return parts[(self.tile - 1) % len(parts)]
