"""DAM4SAM-T plus the trained head. DAM4SAM-T tracks as published; the additions step in only when it has lost the
target, when it comes back on an object that looks wrong, or when it has moved to a known lookalike.

    search      while DAM4SAM-T has no target: the re-detector looks in the whole picture and restarts it there
    check       an object found after a loss must match the target better than any known lookalike; if this is unclear
                the tracker looks back in time: was this object somewhere else while the target was still visible?
    lookalikes  objects next to the target are remembered; memory is not written while in doubt; a switch is undone
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, asdict

import cv2
import numpy as np
import torch

from .head import SIZE, STRIDE, Head
from .motion import Motion


@dataclass
class Settings:
    search: bool = True
    check: bool = True
    lookalikes: bool = True
    look_back: bool = True
    box_fix: bool = True
    camera: bool = False               # camera motion, expected place of the target
    stack: bool = False                # re-detector scores of 3 pictures, aligned by the camera motion
    crop: bool = False                 # a second, enlarged look: for the search, and for the box of small targets
    # limits; the first three are replaced by the values measured on held-out training videos (stored with the head)
    found_score: float = 0.35          # re-detector score needed to restart
    same: float = 0.60                 # identity: above this it is the target
    other: float = 0.30                # identity: below this it is another object
    margin: float = 0.08               # target similarity minus best lookalike similarity
    present: float = 0.5
    confirm: int = 2                   # frames in a row at a consistent place
    short_gap: int = 3                 # shorter losses are not questioned
    switch_run: int = 5                # frames in a row on a known lookalike before switching back
    max_gap_back: int = 120            # longest loss that can be looked back over
    steps_back: int = 14               # tracked pictures inside the gap (plus 6 before it)
    memory_search: bool = False        # version 2: search with DAM4SAM's own memory, written from an enlarged look
    clean: bool = False                # version 2: only clearly different objects are remembered as lookalikes
    release: bool = False              # version 2: an object that was turned down is judged again
    second_look: bool = False          # version 2: the enlarged memory also checks the target while tracking
    zoom_score: float = 2.0            # presence score the enlarged memory needs for a restart (from 12 unused LaSOT training videos)
    zoom_sure: float = 3.0             # and to step in while DAM4SAM-T is tracking something
    trial: int = 60                    # frames after an unsure return in which the search goes on
    small: float = 40.0                # targets below this size (of 1024) are looked at enlarged


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    i = max(w, 0) * max(h, 0)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def near(a, b, k=1.5):
    """Same place, allowing for some movement (small boxes rarely overlap from frame to frame)."""
    s = max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1], 12.0) * k
    return abs(a[0] + a[2] - b[0] - b[2]) / 2 < s and abs(a[1] + a[3] - b[1] - b[3]) / 2 < s


def mask_box(logits):
    """Box (x1, y1, x2, y2) of the mask in pixels, and the mean probability inside it."""
    m = logits > 0
    xs, ys = torch.nonzero(m.any(0)).flatten(), torch.nonzero(m.any(1)).flatten()
    if not len(xs):
        return None, 0.0
    b = tuple(float(v) for v in (xs[0], ys[0], xs[-1] + 1, ys[-1] + 1))
    return b, float(torch.sigmoid(logits.float())[m].mean())


class Tracker:
    def __init__(self, module, head: Head, settings: Settings, box_head=None, device="cuda"):
        self.module, self.head, self.s, self.box_head, self.device = module, head.eval().to(device), settings, box_head, device
        self.trk = module.DAM4SAMTracker("sam21pp-T")
        self.p = self._watch(self.trk)
        self.back = None

    def _watch(self, trk):
        p = trk.predictor
        p.fill_hole_area = 0
        run = p.propagate_in_video

        def keep(*a, **k):
            for out in run(*a, **k):
                trk.logits = out[2][0, 0]
                yield out
        p.propagate_in_video = keep
        return p

    def _cast(self):
        return torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda")

    # -------------------------------------------------- video
    def start(self, rgb, box):
        """rgb: (H, W, 3); box: x1, y1, x2, y2 in pixels."""
        from PIL import Image
        self.h, self.w = rgb.shape[:2]
        self.scale = np.array([SIZE / self.w, SIZE / self.h] * 2)
        self.t, self.lost, self.last_box, self.wait, self.bad, self.run_bad = 0, 0, None, [], None, 0
        self.probation, self.from_crop = 0, False
        self.stats = dict.fromkeys(("losses", "searches", "restarts", "undone", "rejected", "looks_back", "back_same", "back_other", "switched_back", "gated", "jumps_checked", "crop_found", "boxes_refined", "zoom_searches", "zoom_found", "zoom_doubt", "released", "trials", "trials_moved"), 0)
        self.log = []
        with torch.inference_mode(), self._cast():
            m = self.trk.initialize(Image.fromarray(rgb), None, bbox=[box[0], box[1], box[2] - box[0], box[3] - box[1]])["pred_mask"]
            x, look = self._maps()
            b0 = self._to_sam(box)
            self.q = self.head.query(x, look, [torch.tensor([b0], device=self.device)])
        self.first = self.q[1][0].float()
        self.seen = deque(maxlen=8)                       # later views of the target, only from sure frames
        self.others = deque(maxlen=48)                    # lookalikes
        self.past = deque(maxlen=self.s.max_gap_back + 40)
        self._remember(rgb, b0)
        self.first_fix = None
        if self.box_head is not None and self.s.box_fix:
            from .boxhead import delta, region_features
            mb, _ = mask_box(torch.as_tensor(m).float() * 20 - 10)
            mb = mb or tuple(box)
            logits = torch.as_tensor(m, device=self.device).float()[None, None] * 20 - 10
            self.first_fix = (region_features(self._fpn(), logits, mb, (self.h, self.w)), delta(mb, box))
        self.last_box = b0
        self.motion, self.old_heat, self.tile = Motion(), [], 0
        if self.s.camera or self.s.stack:
            self.motion.camera(rgb, b0); self.motion.at = np.array([(b0[0] + b0[2]) / 2, (b0[1] + b0[3]) / 2])
        self.sure_own = deque(maxlen=30)                  # how similar the target usually is to its first look
        self.turned = self.zoom_bad = self.trial = 0
        self.zwait, self.zoom_box = [], None
        self.zm = None
        if self.s.memory_search or self.s.second_look:
            from .zoom import ZoomMemory
            with torch.inference_mode(), self._cast():
                self.zm = ZoomMemory(self)
                if self._size(b0) > 250 or not self.zm.add(self.zm.view(rgb, self.zm.centre(b0), b0), b0, True):
                    self.zm = None
        self.zoom_q, self.refine = None, False
        if self.s.crop:
            with torch.inference_mode(), self._cast():
                self._start_crop(rgb, b0, box, m)
        return tuple(box)

    # -------------------------------------------------- enlarged look (same shape as the whole picture, only closer)
    @staticmethod
    def _zoom(box):
        return float(np.clip(64.0 / max(np.sqrt((box[2] - box[0]) * (box[3] - box[1])), 1.0), 1.0, 5.0))

    def _look_closer(self, rgb, centre, zoom):
        """Network features of an enlarged part, and its place (x, y, zoom) in SAM 2 input pixels."""
        half = SIZE / zoom / 2
        cx, cy = (float(np.clip(v, half, SIZE - half)) for v in centre)
        x, y = cx - half, cy - half
        k = np.array([[zoom * self.scale[0], 0, -x * zoom], [0, zoom * self.scale[1], -y * zoom]], np.float32)
        part = cv2.warpAffine(rgb, k, (SIZE, SIZE), flags=cv2.INTER_LINEAR if zoom * min(self.scale[:2]) > 0.7 else cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        im = torch.from_numpy(part).to(self.device).permute(2, 0, 1).float() / 255
        im = ((im - self.trk.img_mean.to(im)) / self.trk.img_std.to(im))[None]
        return im, self.p.forward_image(im), (x, y, zoom)

    @staticmethod
    def _into(box, place):
        return tuple((box[i] - place[i % 2]) * place[2] for i in range(4))

    @staticmethod
    def _out(box, place):
        return tuple(float(box[i]) / place[2] + place[i % 2] for i in range(4))

    def _close_box(self, view, box):
        """Box of the object in the enlarged part, from the published mask decoder with ``box`` as the question."""
        b = np.clip(self._into(box, view[2]), 0, SIZE)
        if min(b[2] - b[0], b[3] - b[1]) < 2:
            return None
        got, _ = mask_box(torch.as_tensor(self._mask_in_view(view, b)).float() - 0.5)
        return None if got is None else self._out(got, view[2])

    def _mask_in_view(self, view, b):
        im, out, _ = view
        state, size = self.trk.inference_state, (self.trk.img_width, self.trk.img_height)
        keep = state["cached_features"]
        try:
            state["cached_features"] = {0: (im, out)}
            self.trk.img_width = self.trk.img_height = SIZE
            return self.trk.estimate_mask_from_box([b[0], b[1], b[2] - b[0], b[3] - b[1]])
        finally:
            state["cached_features"] = keep
            self.trk.img_width, self.trk.img_height = size

    def _start_crop(self, rgb, b0, box, mask):
        z = self._zoom(b0)
        if z < 1.3:                                       # large targets need no enlarged look
            return
        view = self._look_closer(rgb, ((b0[0] + b0[2]) / 2, (b0[1] + b0[3]) / 2), z)
        x, look = self.head.maps(view[1]["backbone_fpn"])
        self.zoom_q = self.head.query(x, look, [torch.tensor([self._into(b0, view[2])], device=self.device, dtype=torch.float32)])
        if self._size(b0) < self.s.small:                 # frame 0 shows whether the enlarged mask fits better
            got, (old, _) = self._close_box(view, b0), mask_box(torch.as_tensor(mask).float() - 0.5)
            if got is not None and iou(got, b0) > (iou(self._to_sam(old), b0) if old else 0):
                from .boxhead import delta
                self.refine, self.close_delta = True, delta(tuple(np.asarray(got) / self.scale), box)

    @staticmethod
    def _size(b):
        return float(np.sqrt(max(b[2] - b[0], 0) * max(b[3] - b[1], 0)))

    def _closer_candidates(self, rgb, expected):
        """Search one enlarged part: the expected place first, then the rest of the picture part by part."""
        if self.zoom_q is None:
            return []
        z = min(self._zoom(self.last_box), 4.0)
        if z < 1.3:
            return []
        if self.wait:                                     # look again where something was just found
            centre = ((self.wait[-1][0] + self.wait[-1][2]) / 2, (self.wait[-1][1] + self.wait[-1][3]) / 2)
        elif self.lost % 2 == 1 or self.lost <= 4:
            centre = expected if expected is not None else ((self.last_box[0] + self.last_box[2]) / 2, (self.last_box[1] + self.last_box[3]) / 2)
        else:                                             # overlapping parts, the nearest to the expected place first
            n = int(np.ceil(z * 1.25)); c = (np.arange(n) + 0.5) / n * SIZE
            e = np.array(expected if expected is not None else [SIZE / 2] * 2)
            parts = sorted(((x, y) for x in c for y in c), key=lambda p: np.hypot(p[0] - e[0], p[1] - e[1]))
            centre = parts[self.tile % len(parts)]; self.tile += 1
        view = self._look_closer(rgb, centre, z)
        x, look = self.head.maps(view[1]["backbone_fpn"])
        heat, boxes, _ = self.head.search(x, look, self.zoom_q)
        c, p = self.head.peaks(heat[0], boxes[0], 6, 0.02)
        c = c.float().clamp(0, SIZE)
        ok = (c[:, 2:] - c[:, :2]).min(1).values > 2 if len(c) else torch.zeros(0, dtype=torch.bool)
        c, p = c[ok], p[ok].float().cpu().numpy()
        if not len(c):
            return []
        v = self._vec(look, c.cpu().numpy()); first = self.zoom_q[1][0].float(); out = []
        for b, u, q in zip(c.cpu().numpy(), v, p):
            own, other = self._similar(u)
            out.append((self._out(b, view[2]), u, float(q), max(own, float(first @ u)), other))
        return out

    def _stacked(self, heat):
        """A place counts more if the last two pictures, moved by the camera motion, also show it. Never less than now."""
        p = torch.sigmoid(heat).cpu().numpy().astype(np.float32); n = p.shape[-1]
        g = np.diag([1 / STRIDE, 1 / STRIDE, 1.0]); h = (g @ self.motion.h @ np.linalg.inv(g)).astype(np.float64)
        self.old_heat = [cv2.warpPerspective(o, h, (n, n)) for o in self.old_heat] if self.motion.good else []
        out = p
        if len(self.old_heat) == 2:                       # the target may have moved a little by itself
            old = sum(cv2.dilate(o, np.ones((3, 3), np.uint8)) for o in self.old_heat) / 2
            out = np.maximum(p, 0.5 * p + 0.5 * np.minimum(old, 2 * p + 0.02))
        self.old_heat = (self.old_heat + [p])[-2:]
        return torch.logit(torch.from_numpy(out).to(heat.device).clamp(1e-5, 1 - 1e-5))

    def _fpn(self):
        (_, out), = self.trk.inference_state["cached_features"].values()
        return out["backbone_fpn"]

    def _maps(self):
        return self.head.maps(self._fpn())

    def _to_sam(self, b):
        return tuple(float(v) for v in np.asarray(b, float) * self.scale)

    def _remember(self, rgb, box):
        self.past.append((self.t, cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA), box))

    # -------------------------------------------------- identity
    def _vec(self, look, boxes):
        return self.head.identity(look, [torch.as_tensor(np.asarray(boxes, np.float32), device=self.device)]).float()

    def _similar(self, v):
        """(similarity to the target, similarity to the closest lookalike). The first frame always counts."""
        own = float(self.first @ v)
        if self.seen:
            own = max(own, float((torch.stack(tuple(self.seen)) @ v).topk(min(2, len(self.seen))).values.mean()))
        other = float((torch.stack(tuple(self.others)) @ v).max()) if self.others else -1.0
        return own, other

    def _usual(self):
        return float(np.median(self.sure_own)) if len(self.sure_own) >= 5 else 0.9

    def _add_other(self, v):
        if self.s.clean and self._similar(v)[0] > self._usual() - 2 * self.s.margin:
            return                                        # too much like the target: storing it would only block the target
        if float(self.first @ v) < 0.9 and (not self.others or float((torch.stack(tuple(self.others)) @ v).max()) < 0.95):
            self.others.append(v)

    # -------------------------------------------------- memory of DAM4SAM-T
    def _gate(self, since=None):
        """These frames are not used as memory (DAM4SAM-T skips frames without a visible target)."""
        state = self.trk.inference_state
        for d in (state["output_dict"], *state["output_dict_per_obj"].values()):
            for t in range(self.t if since is None else since, self.t + 1):
                if t in d["non_cond_frame_outputs"]:
                    d["non_cond_frame_outputs"][t]["n_pixels_pos"] = 0
        self.stats["gated"] += 1

    def _restart(self, box):
        """Put DAM4SAM-T on the object in ``box`` (SAM 2 input pixels) in the current frame. Its earlier memory stays."""
        state, t = self.trk.inference_state, self.t
        b = np.asarray(box) / self.scale
        cached = state["cached_features"]
        state["cached_features"] = {0: cached[t]}
        try:
            m = self.trk.estimate_mask_from_box([b[0], b[1], b[2] - b[0], b[3] - b[1]])
        finally:
            state["cached_features"] = cached
        mask = torch.as_tensor(m, device=self.device).float()[None, None]
        mask = (torch.nn.functional.interpolate(mask, (SIZE, SIZE), mode="bilinear", align_corners=False, antialias=True) >= 0.5).float()
        if mask.sum() < 4 or t in state["output_dict"]["cond_frame_outputs"]:
            return False
        got, _ = mask_box(mask[0, 0] - 0.5)
        if iou(got, box) < 0.2:
            return False
        out, low = self.p._run_single_frame_inference(
            inference_state=state, output_dict=state["output_dict"], frame_idx=t, batch_size=1, is_init_cond_frame=False,
            point_inputs=None, mask_inputs=mask, reverse=False, run_mem_encoder=True)
        state["output_dict"]["non_cond_frame_outputs"][t] = out
        self.p._add_output_per_object(state, t, out, "non_cond_frame_outputs")
        self.restart_t = t
        self.trk.logits = self.p._get_orig_video_res_output(state, low)[1][0, 0]
        return True

    # -------------------------------------------------- look back in time
    def _look_back(self, box):
        """'same': tracked backwards, the object ends on the target's earlier boxes; 'other': it was somewhere else
        while the target was visible; 'unclear'."""
        from PIL import Image
        before = [k for k, p in enumerate(self.past) if p[2] is not None]
        if not before or self.t - self.past[before[-1]][0] > self.s.max_gap_back:
            return "unclear"
        last = before[-1]
        gap = list(range(len(self.past) - 1, last, -1))
        step = max(1, len(gap) // self.s.steps_back)
        path = gap[::step] + [k for k in before[::-1] if last - k <= 12][::2][:6]
        if path[0] != len(self.past) - 1 or len(path) < 4:
            return "unclear"
        if self.back is None:
            self.back = self.module.DAM4SAMTracker("sam21pp-T")
            self._watch(self.back)
        self.stats["looks_back"] += 1
        same = other = 0
        try:
            self.back.initialize(Image.fromarray(self.past[path[0]][1]), None, bbox=[box[0], box[1], box[2] - box[0], box[3] - box[1]])
            for k in path[1:]:
                self.back.track(Image.fromarray(self.past[k][1]))
                truth = self.past[k][2]
                if truth is None:
                    continue
                b, _ = mask_box(self.back.logits)
                if b is not None:
                    same += iou(b, truth) > 0.4
                    other += not near(b, truth, 1.0) and iou(b, truth) < 0.05
        finally:
            self.back.inference_state = {}
        return "same" if same >= 3 and same > 2 * other else "other" if other >= 3 and other > 2 * same else "unclear"

    # -------------------------------------------------- one frame
    def track(self, rgb):
        """(box in pixels or None, confidence, presence probability)."""
        from PIL import Image
        with torch.inference_mode(), self._cast():
            return self._track(rgb, Image.fromarray(rgb))

    def _track(self, rgb, img):
        s, trk = self.s, self.trk
        self.t += 1
        doubt = self.lost > 0 or self.probation > 0 or self.run_bad > 0 or self.zoom_bad > 0 or self.trial > 0
        if s.lookalikes and doubt:
            trk.last_added = max(trk.frame_index, 0)      # no entry in the long-term memory while in doubt
        self._remember(rgb, None)                         # its box is filled in at the end
        expected = None
        if s.camera or s.stack:
            self.motion.camera(rgb, self.last_box if self.lost == 0 else None)
            expected = self.motion.predict() if s.camera else None
        trk.logits = None
        trk.track(img)
        box, conf = mask_box(trk.logits)
        x, look = self._maps()
        heat, boxes, present = self.head.search(x, look, self.q)
        present = float(torch.sigmoid(present[0].float()))
        cand, score = self.head.peaks(self._stacked(heat[0]) if s.stack else heat[0], boxes[0], 8, 0.02)
        cand = cand.float().clamp(0, SIZE)
        ok = (cand[:, 2:] - cand[:, :2]).min(1).values > 2 if len(cand) else torch.zeros(0, dtype=torch.bool)
        cand, score = cand[ok].cpu().numpy(), score[ok].float().cpu().numpy()
        cur = self._to_sam(box) if box else None
        vecs = self._vec(look, ([cur] if cur else []) + list(cand)) if cur or len(cand) else None
        v_cur, v_cand = (vecs[0] if cur else None), (vecs[1 if cur else 0:] if vecs is not None else [])
        own, other = self._similar(v_cur) if cur else (0.0, 0.0)

        places = [(tuple(float(z) for z in b), v, float(p), *self._similar(v)) for b, v, p in zip(cand, v_cand, score)]
        closer = self._closer_candidates(rgb, expected) if s.crop and s.search and (cur is None or self.bad is not None) else []
        best, value = None, 0.0                           # the re-detector's choice: (box, vector, score, own, other)
        for k, (b, v, p, a, o) in enumerate(places + closer):
            limit, worth = s.found_score, p * a
            if expected is not None:                      # near the expected place less is needed, far away it counts less
                d = np.hypot((b[0] + b[2]) / 2 - expected[0], (b[1] + b[3]) / 2 - expected[1]) / self.motion.reach(self._size(self.last_box))
                limit *= 0.6 if d < 1 else 1.0
                worth *= 0.5 + 0.5 * float(np.exp(-0.5 * d * d))
            if p >= limit and a >= s.same and a - o >= s.margin and worth > value:
                best, value = (b, v, p, a, o), worth
                self.from_crop = k >= len(places)
        if s.camera and cur is not None and self.lost == 0 and not self.probation and expected is not None and self.bad is None:
            c = np.array([(cur[0] + cur[2]) / 2, (cur[1] + cur[3]) / 2])
            if np.hypot(*(c - expected)) > 1.5 * self.motion.reach(self._size(self.last_box)) and iou(cur, self.last_box) < 0.05:
                self.stats["jumps_checked"] += 1          # a sudden jump is questioned like a return after a loss
                self.lost = s.short_gap

        self.now = rgb                                    # used by the enlarged memory
        if cur is None:
            if self.lost == 0:
                self.stats["losses"] += 1
            self.lost += 1
            self.bad, self.run_bad, self.probation, self.trial = None, 0, 0, 0
        elif self.lost:
            gone = self.lost
            self.recognised = False
            cur = self._returned(cur, v_cur, own, other, best)
            if s.memory_search and self.zm and cur is not None and gone >= s.short_gap and not self.recognised:
                self.trial = s.trial; self.stats["trials"] += 1; self.zwait = []
        elif self.probation:
            self.probation -= 1
            self.run_bad = self.run_bad + 1 if own < s.other else 0
            if self.run_bad >= 3:                         # the restart was wrong
                self._add_other(v_cur); self._drop(cur, self.restart_t); cur = None
                self.stats["undone"] += 1
        elif s.lookalikes:
            cur = self._switched(cur, v_cur, own, other, best)
        if self.trial and cur is not None and self.lost == 0 and not self.probation:
            cur = self._on_trial(cur, v_cur, expected)
        elif s.second_look and self.zm and cur is not None and self.lost == 0 and not self.probation and not self.run_bad:
            cur = self._second_look(cur, v_cur)

        if cur is None and s.memory_search and self.zm:
            cur = self._zoom_search(expected)
        if cur is None and s.search:
            cur = self._search(best, present)
        if cur is not None:
            if self.trk.logits is not None:
                box, conf = mask_box(self.trk.logits)
            if s.camera and self.lost == 0:
                self.motion.seen(cur, expected)
            sure = self.lost == 0 and not self.probation and not self.run_bad and not self.zoom_bad and not self.trial
            if sure and s.clean and conf > 0.8 and iou(cur, self.last_box) > 0.3:
                self.sure_own.append(own)
                if own >= self._usual() - s.margin and self.others:   # what the sure target itself looks like is no lookalike
                    keep = [o for o in self.others if float(o @ v_cur) < own - s.margin]
                    if len(keep) < len(self.others):
                        self.others = deque(keep, maxlen=self.others.maxlen)
                        other = self._similar(v_cur)[1]
            if sure and conf > 0.8 and own >= s.same and own - other >= s.margin and present > s.present:
                if self.t % 10 == 0:
                    self.seen.append(v_cur)
                for b, v, p in zip(cand, v_cand, score):  # seen at the same time as the target: something else
                    if p > 0.1 and iou(b, cur) < 0.05 and not near(b, cur, 0.6) and not self._inside(b, cur):
                        self._add_other(v)
        else:
            box, conf = None, 0.0
        self.past[-1] = (*self.past[-1][:2], cur)
        if box is not None:
            self.last_box = cur
            box = self._fix(rgb, box, cur)
        self.log.append((present, own, other, best[2] if best else 0.0, self.lost))
        if self.t % 32 == 0:
            self._release()
        return box, conf, present

    @staticmethod
    def _inside(b, c):
        x, y = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        u, w = (c[0] + c[2]) / 2, (c[1] + c[3]) / 2
        return (c[0] < x < c[2] and c[1] < y < c[3]) or (b[0] < u < b[2] and b[1] < w < b[3])

    def _drop(self, cur, since=None):
        self.bad, self.lost, self.probation, self.run_bad, self.wait = cur, max(self.lost, 1), 0, 0, []
        self._gate(since)

    def _returned(self, cur, v, own, other, best):
        """DAM4SAM-T shows an object again after a loss."""
        s = self.s
        if not s.check or (self.lost < s.short_gap and self.bad is None):
            self.lost, self.bad = 0, None
            return cur
        if self.bad is not None and near(cur, self.bad, 1.0):     # still on the object that was turned down
            if own >= s.same and own - other >= s.margin:
                self.lost, self.bad = 0, None
                return cur
            self.turned += 1
            if s.release and ((self.turned % 5 == 0 and self._agrees(cur)) or (self.turned >= 15 and own >= s.other) or self.turned >= 45):
                self.lost, self.bad = 0, None; self.stats["released"] += 1
                return cur
            self.bad = cur; self.lost += 1; self._gate()
            return None
        self.bad, self.turned = None, 0
        seen = self._agrees(cur) if s.release else None
        if seen:                                          # the enlarged memory recognises it: no question needed
            self.lost, self.recognised = 0, True
            return cur
        wrong = (own < s.other or other - own > s.margin) and not (best and iou(best[0], cur) > 0.3)
        odd = wrong
        if s.release:                                     # after a long absence the target may look different: identity
            wrong = wrong and seen is False               # alone is not enough, the enlarged memory must see nothing too
        unclear = not wrong and (odd or own < s.same or own - other < s.margin)
        if unclear and s.look_back:
            found = self._look_back(cur)
            self.stats["back_same"] += found == "same"; self.stats["back_other"] += found == "other"
            wrong = found == "other"
        if wrong:
            self._add_other(v); self.stats["rejected"] += 1
            self.lost += 1; lost = self.lost
            self._drop(cur); self.lost = lost
            return None
        self.lost = 0
        return cur

    # -------------------------------------------------- the enlarged memory (version 2)
    def _agrees(self, cur):
        """Does the enlarged memory see the target in this box? True, False (it sees nothing at all) or None (unclear)."""
        if self.zm is None:
            return None
        b, score, _ = self.zm.look(self.zm.view(self.now, self.zm.centre(cur), cur))
        return True if b is not None and score >= self.s.zoom_score and iou(b, cur) > 0.3 else False if score < 0 else None

    def _zoom_search(self, expected):
        """Look at one enlarged part per picture; restart when the same place is found twice in a row."""
        s, zm = self.s, self.zm
        self.stats["zoom_searches"] += 1
        centre = zm.centre(self.zwait[-1]) if self.zwait else zm.places(self.last_box, self.lost, expected)
        view = zm.view(self.now, centre, self.last_box)
        b, score, conf = zm.look(view)
        ratio = self._size(b) / max(self._size(self.last_box), 1.0) if b else 0
        if b is None or score < s.zoom_score or not 0.3 < ratio < 3.3 or (self.bad is not None and iou(b, self.bad) > 0.3):
            self.zwait = []
            return None
        self.zwait = self.zwait + [b] if self.zwait and near(self.zwait[-1], b) else [b]
        if len(self.zwait) < s.confirm:
            return None
        self.zwait = []
        if not self._restart(b):
            return None
        self.stats["restarts"] += 1; self.stats["zoom_found"] += 1
        self.lost, self.bad, self.probation = 0, None, 10
        return b

    def _on_trial(self, cur, v, expected):
        """DAM4SAM-T is back on an object nobody is sure about: search on, and move if a clearly better place is found."""
        s, zm = self.s, self.zm
        self.trial -= 1
        k = s.trial - self.trial
        if k % 10 == 0 and not self.zwait and self._agrees(cur):
            self.trial = 0                                # recognised after all
            return cur
        if k % 2 and not self.zwait:
            return cur
        centre = zm.centre(self.zwait[-1]) if self.zwait else zm.places(cur, k + 2, expected)
        b, score, _ = zm.look(zm.view(self.now, centre, cur))
        if b is None or score < s.zoom_score or not 0.3 < self._size(b) / max(self._size(cur), 1.0) < 3.3:
            self.zwait = []
        elif near(b, cur, 0.6) or iou(b, cur) > 0.05 or self._inside(b, cur):
            self.trial, self.zwait = 0, []                # the search leads to the same object
        else:
            self.zwait = self.zwait + [b] if self.zwait and near(self.zwait[-1], b) else [b]
            if len(self.zwait) >= s.confirm:
                self.zwait = []
                _, here, _ = zm.look(zm.view(self.now, zm.centre(cur), cur))
                if score > here + 1 and self._restart(b):
                    self._add_other(v); self.stats["trials_moved"] += 1; self.stats["restarts"] += 1
                    self.trial, self.probation = 0, 10
                    return b
        return cur

    def _second_look(self, cur, v):
        """The enlarged memory follows the target too. If it points at another place several times, the tracker goes back."""
        s, zm = self.s, self.zm
        if self.t % zm.every and not self.zoom_bad:
            return cur
        view = zm.view(self.now, zm.centre(self.zoom_box if self.zoom_bad else cur), cur)
        b, score, _ = zm.look(view)
        if b is not None and score >= s.zoom_sure and iou(b, cur) < 0.05 and not near(b, cur, 0.6) and not self._inside(b, cur):
            self.zoom_bad = self.zoom_bad + 1 if self.zoom_bad and near(b, self.zoom_box) else 1
            self.zoom_box = b
            self.stats["zoom_doubt"] += self.zoom_bad == 1
            self._gate()
            if self.zoom_bad >= 3 and self._restart(b):
                self._add_other(v); self.stats["switched_back"] += 1
                self.zoom_bad, self.probation = 0, 10
                return b
            return cur
        self.zoom_bad = 0
        if self.t % zm.every == 0 and b is not None and score > 0 and iou(b, cur) > 0.5:
            zm.add(view, cur)
        return cur

    def _switched(self, cur, v, own, other, best):
        """Tracking goes on, but the object now looks like a known lookalike and the target is seen elsewhere."""
        s = self.s
        clear = best is not None and iou(best[0], cur) < 0.05 and not near(best[0], cur, 0.6) and best[3] - own > 2 * s.margin
        self.run_bad = self.run_bad + 1 if clear and (other - own > s.margin or own < s.other) else 0
        if self.run_bad:
            self._gate()
        if self.run_bad >= s.switch_run and self._restart(best[0]):
            self._add_other(v)
            self.stats["switched_back"] += 1
            self.run_bad, self.probation, self.wait = 0, 10, []
            return best[0]
        return cur

    def _search(self, best, present):
        """Restart at the re-detector's place once it is the same for some frames."""
        s = self.s
        self.stats["searches"] += 1
        if best is None or present < s.present or (self.bad is not None and iou(best[0], self.bad) > 0.3):
            self.wait = []
            return None
        self.wait = self.wait + [best[0]] if self.wait and near(self.wait[-1], best[0]) else [best[0]]
        if len(self.wait) < s.confirm:
            return None
        if s.check and s.look_back and best[4] > s.other and self._look_back(best[0]) == "other":
            self._add_other(best[1]); self.stats["back_other"] += 1; self.wait = []
            return None
        self.wait = []
        if not self._restart(best[0]):
            return None
        self.stats["restarts"] += 1; self.stats["crop_found"] += self.from_crop
        self.lost, self.bad, self.probation = 0, None, 10
        return best[0]

    def _fix(self, rgb, box, cur):
        first = self.first_fix
        if self.refine and self._size(cur) < self.s.small:
            got = self._close_box(self._look_closer(rgb, ((cur[0] + cur[2]) / 2, (cur[1] + cur[3]) / 2), self._zoom(cur)), cur)
            if got is not None and iou(got, cur) > 0.5:
                box = tuple(np.asarray(got) / self.scale); self.stats["boxes_refined"] += 1
                first = first and (first[0], self.close_delta)
        if first is None:
            return box
        from .boxhead import region_features
        now = region_features(self._fpn(), self.trk.logits, box, (self.h, self.w))
        b, _ = self.box_head.refine(*first, now, box)
        b = max(b[0], 0.0), max(b[1], 0.0), min(b[2], float(self.w)), min(b[3], float(self.h))
        return b if b[2] - b[0] >= 1 and b[3] - b[1] >= 1 else box

    def _release(self, recent=32, visible=12):
        """Forget frames DAM4SAM-T can no longer use (see its memory selection)."""
        stride, state = self.p.memory_temporal_stride_for_eval, self.trk.inference_state
        outs = state["output_dict"]["non_cond_frame_outputs"]
        a = b = 0
        for i in sorted(outs, reverse=True):
            seen = outs[i]["n_pixels_pos"] >= 1
            a += seen; b += seen and i % stride == 0
            if i <= self.t - recent and not (seen and (a <= visible or (i % stride == 0 and b <= visible))):
                del outs[i]
                for per in state["output_dict_per_obj"].values():
                    per["non_cond_frame_outputs"].pop(i, None)

    def summary(self):
        return {**self.stats, "lookalikes": len(self.others), "settings": asdict(self.s)}
