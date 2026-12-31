"""Two views of one target: DAM4SAM-T on the whole frame and DAM4SAM-T on an enlarged window that follows the target.

The network always sees 1024 x 1024 pixels, so a small target fills only a few of them in the whole frame. In the window
it is several times larger, which gives a tighter box and a clearer difference to similar objects. The whole-frame view
keeps the overview: it finds a target that left the window. Both views have their own memory.

Per frame: both views agree -> the box of the window. They disagree -> the trained identity head decides, summed over
time. Only one has a box -> shown if its identity is high enough. Neither, or doubtful -> the detector with the trained
fusion looks for the target, and an accepted candidate moves the window there. The window's memory then has to confirm
it: nothing is initialised again on a guess.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .geometry import bbox_from_mask, iou_xyxy
from .identity import IdentityModel, crop_box
from .memory import ObjectMemory
from .tracker import FrameResult, TargetLocker

REPO = Path(__file__).resolve().parents[1]


class Window:
    """A part of the frame with the frame's aspect ratio. ``size`` is its side as a fraction of the frame side."""

    def __init__(self, frame_hw, cfg):
        self.h, self.w = frame_hw
        self.cfg, self.size, self.x, self.y, self.out = cfg, 1.0, 0.0, 0.0, None

    def wanted(self, box):
        side = np.sqrt(max(1.0, (box[2] - box[0]) * (box[3] - box[1])) / (self.w * self.h))
        longest = max((box[2] - box[0]) / self.w, (box[3] - box[1]) / self.h)
        return float(max(self.cfg.window * side, 2.0 * longest, self.cfg.min_window))

    def centre(self, box):
        w, h = self.w * self.size, self.h * self.size
        self.x = float(np.clip((box[0] + box[2] - w) / 2, 0, self.w - w))
        self.y = float(np.clip((box[1] + box[3] - h) / 2, 0, self.h - h))

    def start_at(self, box):
        """Another target position; the image size stays."""
        self.size = min(1.0, self.wanted(box))
        self.centre(box)

    def start(self, box):
        self.size = min(1.0, self.wanted(box))
        self.out = max(16, round(self.w * self.size)), max(16, round(self.h * self.size))
        self.centre(box)

    def follow(self, box):
        """Moves only when the target leaves the middle, and is resized only when the target's size changed a lot."""
        want = min(1.0, self.wanted(box))
        if not 1 / self.cfg.resize < want / self.size < self.cfg.resize:
            self.size = want
            self.centre(box)
            return
        cx, cy = (box[0] + box[2]) / 2 - self.x, (box[1] + box[3]) / 2 - self.y
        w, h = self.w * self.size, self.h * self.size
        if abs(cx - w / 2) > self.cfg.slack * w or abs(cy - h / 2) > self.cfg.slack * h:
            self.centre(box)

    def crop(self, frame):
        """The window as an image of constant size (the tracker needs that)."""
        import cv2
        x, y = int(round(self.x)), int(round(self.y))
        w, h = max(8, int(round(self.w * self.size))), max(8, int(round(self.h * self.size)))
        self.x, self.y = float(min(x, self.w - w)), float(min(y, self.h - h))
        x, y = int(self.x), int(self.y)
        part = frame[y:y + h, x:x + w]
        self.fx, self.fy = part.shape[1] / self.out[0], part.shape[0] / self.out[1]
        return np.ascontiguousarray(part) if part.shape[1::-1] == self.out else cv2.resize(part, self.out, interpolation=cv2.INTER_LINEAR)

    def to_frame(self, b):
        return None if b is None else (b[0] * self.fx + self.x, b[1] * self.fy + self.y, b[2] * self.fx + self.x, b[3] * self.fy + self.y)

    def to_window(self, b):
        return ((b[0] - self.x) / self.fx, (b[1] - self.y) / self.fy, (b[2] - self.x) / self.fx, (b[3] - self.y) / self.fy)


class TwoViewLocker(TargetLocker):
    """Same interface as TargetLocker. ``segmenter.second()`` is the segmenter of the window.

    The runner puts the unscaled frame in ``native`` before each call; without it the given frame is used."""
    wants_native = True

    def __init__(self, cfg, segmenter, embedder, *a, **k):
        lt, head = cfg.local, None
        self.low, self.trust = lt.loss_threshold, lt.trust_threshold
        self.embedder = embedder
        if cfg.views.head:
            from .viewhead import ViewHead
            head = ViewHead.load(cfg.views.head, cfg.runtime.device)
            self.low, self.trust = head.low, head.trust
        self.box_head = None
        if cfg.views.box_head:
            from .boxhead import BoxHead
            path = Path(cfg.views.box_head)                    # relative paths start at the repository
            self.box_head = BoxHead.load(path if path.is_absolute() else REPO / path, cfg.runtime.device)
        self.check = None if head is None else IdentityModel(embedder, head, lt.anchor_weight, lt.gallery_size, self.trust)
        super().__init__(cfg, segmenter, embedder, *a, **k)

    def _identity_at(self, level):
        return self.low + level * (self.trust - self.low)

    def _confidence(self, quality):
        s = self.last_identity
        ident = 1.0 if s is None else float(np.clip(0.5 + 0.5 * (s - self.low) / max(1e-6, self.trust - self.low), 0, 1))
        return float(np.clip((1.0 if quality is None else quality) * ident, 0.0, 1.0))

    def _score(self, frame, boxes):
        """Identity of tracked boxes: [(score, what _remember needs)]. One pass through SigLIP serves both heads."""
        if self.check is None:
            s, e = self.identity.score(frame, boxes)
            return [(float(a), (float(a), b, None)) for a, b in zip(s, e)]
        raw = np.asarray(self.embedder.embed([crop_box(frame, b) for b in boxes]), np.float32)
        new, old = self.check.project(raw), self.identity.project(raw)
        s, so = self.check.score_embeddings(new), self.identity.score_embeddings(old)
        return [(float(a), (float(b), o, n)) for a, b, o, n in zip(s, so, old, new)]

    def _remember(self, frame, box, item, area):
        cfg = self.cfg
        score, old, new = item
        self.identity.update_trusted(old, score)
        if new is not None:
            self.check.update_trusted(new, self.last_identity)
        self.memory.observe(frame, self.index, box, area, score, self.camera.offset,
                            force=not cfg.memory.trusted_update_only, trust_threshold=cfg.local.trust_threshold)

    def reset(self):
        super().reset()
        self.path = ObjectMemory(self.fps, self.cfg.memory)     # motion of the boxes both views agreed on
        self.agreed = self.apart = 0                            # frames in a row
        if getattr(self, "check", None) is not None:
            self.check.anchor, self.check.gallery = None, []
        self.native = None
        self.zoom = None                       # the window, None while the target is too large for one
        self.lead, self.lead_sum = "zoom", 0.0  # which view is believed while they disagree
        self.weak = self.hold = 0
        self.first = {}                        # box head: what each view saw in frame 0
        self.trace = []                        # per frame: both boxes, the chosen view, identity, window
        self.stats.update(agree=0, disagree=0, only_full=0, only_zoom=0, neither=0, window_moves=0, hidden=0, repairs=0, gone=0, full_skipped=0)

    def _first_look(self, view, box, given, hw):
        """Frame 0 shows how the given box differs from the box of the mask."""
        if self.box_head is None or box is None:
            return
        from .boxhead import delta, region_features
        seg = self.seg if view == "full" else self.seg.second()
        self.first[view] = region_features(*seg.features(), box, hw), delta(box, given)

    def _refined(self, view, box, raw):
        """(corrected box in the unscaled frame, probability that the target is there); (None, None) without a box head."""
        if self.box_head is None or view not in self.first:
            return None, None
        from .boxhead import region_features
        h, w = raw.shape[:2]
        if view == "full":
            seg, hw, b = self.seg, (h, w), box
        else:
            seg, hw, b = self.seg.second(), self.zoom.out[::-1], self.zoom.to_window(box)
        b, present = self.box_head.refine(*self.first[view], region_features(*seg.features(), b, hw), b)
        b = b if view == "full" else self.zoom.to_frame(b)
        b = min(max(b[0], 0.0), w - 1.0), min(max(b[1], 0.0), h - 1.0), max(min(b[2], float(w)), 1.0), max(min(b[3], float(h)), 1.0)
        return (b if b[2] - b[0] >= 1 and b[3] - b[1] >= 1 else box), present

    def _raw(self, frame):
        raw, self.native = (frame if self.native is None else self.native), None
        self.to_small = frame.shape[1] / raw.shape[1], frame.shape[0] / raw.shape[0]
        return raw

    def _small(self, b):
        fx, fy = self.to_small
        return None if b is None else (b[0] * fx, b[1] * fy, b[2] * fx, b[3] * fy)

    def _large(self, b):
        fx, fy = self.to_small
        return b[0] / fx, b[1] / fy, b[2] / fx, b[3] / fy

    def _start_zoom(self, raw, box):
        """``box`` in the unscaled frame."""
        win = Window(raw.shape[:2], self.cfg.views)
        if win.wanted(box) >= self.cfg.views.max_window:
            return
        win.start(box)
        image = win.crop(raw)
        mask, _ = self.seg.second().start(image, bbox=win.to_window(box))
        self.zoom = win
        if self.index == 0:
            self._first_look("zoom", bbox_from_mask(mask), win.to_window(box), image.shape[:2])
        elif "zoom" not in self.first and "full" in self.first:
            self.first["zoom"] = self.first["full"]

    def initialize(self, frame, bbox=None, point=None, description=""):
        native = self.native
        self.reset()
        self.native = native
        raw = self._raw(frame)
        if bbox is None:
            raise ValueError("the two-view tracker starts from a box")
        self.index = 0
        self.camera.update(frame)
        big = self._large(bbox)
        mask, _ = self.seg.start(raw, bbox=big)
        self._first_look("full", bbox_from_mask(mask), big, raw.shape[:2])
        self._start_zoom(raw, big)
        self.initial_area = max(1, int((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])))
        label = self.identity.initialize(frame, tuple(bbox), description)
        self.memory.category = label
        if self.check is not None:
            self.check.anchor = self.check.embed(frame, [tuple(bbox)])[0]
        self._observe_path(tuple(bbox))
        self.memory.observe(frame, 0, tuple(bbox), self.initial_area, cam_offset=self.camera.offset, force=True)
        self.last_seen = (tuple(bbox), self._camera_offset())
        self.stats["target_label"] = label
        self.stats["locked_frames"] += 1
        return FrameResult(0, "LOCKED", tuple(bbox), 1.0)

    def step(self, frame):
        cfg, lt, vc = self.cfg, self.cfg.local, self.cfg.views
        self.index += 1
        self.camera.update(frame)
        raw = self._raw(frame)
        full, near, q_full, q_near, skipped = None, None, 0.0, 0.0, False
        if self.zoom is not None:
            mask, q_near = self.seg.second().track(self.zoom.crop(raw))
            near = self.zoom.to_frame(bbox_from_mask(mask))
            skipped = (near is not None and vc.full_every > 1 and self.agreed >= 10 and self.weak == 0
                       and self.index % vc.full_every != 0)
        if skipped:
            self.stats["full_skipped"] += 1
        else:
            mask, q_full = self.seg.track(raw)
            full = bbox_from_mask(mask)
        boxes = {k: self._small(b) for k, b in (("full", full), ("zoom", near)) if b is not None}
        identity = item = None
        checked = False
        agree = skipped or (len(boxes) == 2 and iou_xyxy(boxes["full"], boxes["zoom"]) >= vc.agree)
        single = self.zoom is None                             # large target: only the whole-frame view is used
        if agree or (single and boxes):
            pick = "zoom" if agree else "full"
            self.stats["agree"] += 1
            self.lead_sum = 0.0
            if self.index % max(1, lt.verify_every) == 0 or self.weak:
                (identity, item), checked = self._score(frame, [boxes[pick]])[0], True
        elif len(boxes) == 2:
            self.stats["disagree"] += 1
            two = self._score(frame, [boxes["full"], boxes["zoom"]])
            self.lead_sum = 0.9 * self.lead_sum + two[1][0] - two[0][0]
            if vc.motion:
                on_path = [self.path.motion(boxes[k], self.index, self.camera.offset)[0] for k in ("full", "zoom")]
                self.lead_sum += vc.motion * (on_path[1] - on_path[0])
            if abs(self.lead_sum) > vc.margin:
                self.lead = "zoom" if self.lead_sum > 0 else "full"
            pick = self.lead
            (identity, item), checked = two[int(pick == "zoom")], True
        elif boxes:
            pick = next(iter(boxes))
            self.stats[f"only_{pick}"] += 1
            (identity, item), checked = self._score(frame, [boxes[pick]])[0], True
            self.lead = pick
        else:
            pick = None
            self.stats["neither"] += 1
        self.stats["identity_checks"] += int(checked)
        if checked:
            self.last_identity = identity

        # is this box good enough to show, and good enough to stop searching?
        sure = pick is not None and (not checked or identity >= self.low)
        self.weak = 0 if sure else self.weak + 1
        both = agree or (single and pick is not None)
        level = self._identity_at(vc.show_agree if both else vc.show_single)
        show = pick is not None and (not checked or identity >= level or (both and self.weak < lt.loss_patience))
        self.stats["hidden"] += int(pick is not None and not show)
        events, log = [], None
        if self.state == "LOCKED" and self.weak >= lt.loss_patience:
            self.state, self.lost_at = "SEARCHING", self.index
            self.stats["loss_events"] += 1
            self.gate.reset()
            self._event("lost", identity=identity)
            events.append("lost")
        elif self.state != "LOCKED" and sure:
            self.state = "LOCKED"
            self.stats["confirmed_reacquisitions"] += 1
            self._event("reacquired", identity=identity, how=pick)
            events.append("reacquired")
            self.gate.reset()

        box = boxes.get(pick)
        if sure:
            self.last_seen = (box, self._camera_offset())
            self.stats["locked_frames"] += 1
            if checked and both:                               # only frames both views agree on enter the memory
                self._remember(frame, box, item, (box[2] - box[0]) * (box[3] - box[1]))
            if both:
                self._observe_path(box)
        self.agreed = self.agreed + 1 if agree and sure else 0
        self.apart = self.apart + 1 if len(boxes) == 2 and not agree else 0
        moved = self._search(frame) if self.state == "SEARCHING" and cfg.search.use_reacquisition else None
        if moved is not None:
            log, target = moved
            if both or self.zoom is None:                      # two views on one object outweigh the detector
                target = None
            if target is not None:
                self.zoom.centre(self._large(target))
                self.hold = vc.hold
                self.stats["window_moves"] += 1
        better, present = (None, None) if pick is None else self._refined(pick, near if pick == "zoom" else full, raw)
        if show and vc.hide_absent and present is not None and present < self.box_head.hide_below:
            show = False
            self.stats["gone"] += 1
        self.trace.append([self.index, *([None if b is None else [round(float(v), 1) for v in b] for b in (full, near)]), pick,
                           None if not checked else round(identity, 4), int(show),
                           None if self.zoom is None else [round(float(v), 3) for v in (self.zoom.x, self.zoom.y, self.zoom.size)],
                           None if better is None else [round(float(v), 1) for v in better], None if present is None else round(present, 4)])
        if vc.repair_after and self.apart >= vc.repair_after:
            self._repair(raw, pick, full, near, identity)
        self._aim(raw, pick, full, near, identity, both, moved is not None and target is not None)
        quality = q_near if pick == "zoom" else q_full
        conf = self._confidence(quality) if show else 0.0
        if show and not sure:
            conf = min(conf, 0.49)
        state = "REACQUIRED" if "reacquired" in events else self.state
        shown = box if better is None else self._small(better)  # the tracking above keeps using the uncorrected box
        return FrameResult(self.index, state, shown if show else None, conf, identity, quality, search=log, events=events)

    def _observe_path(self, box):
        c = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]) - self.path._offset(self.camera.offset)
        self.path.kalman.update(c, self.index / self.fps)

    def _repair(self, raw, pick, full, near, identity):
        """The views have followed two objects for a while and one of them is clearly the target: restart the other one on it."""
        if identity < self._identity_at(0.5) or abs(self.lead_sum) < 2 * self.cfg.views.margin or pick != self.lead:
            return
        if (self.lead_sum > 0) != (pick == "zoom"):
            return
        if pick == "zoom":
            self.seg.start(raw, bbox=near)
        else:
            self.zoom.start_at(full)
            self.seg.second().start(self.zoom.crop(raw), bbox=self.zoom.to_window(full))
        self.apart, self.lead_sum = 0, 0.0
        self.stats["repairs"] += 1
        self._event("repair", kept=pick, identity=identity)

    def _aim(self, raw, pick, full, near, identity, both, just_moved):
        """Where the window looks at in the next frame."""
        if self.zoom is None:
            if full is not None and both and identity is not None and identity >= self._identity_at(0.5):
                self._start_zoom(raw, full)                    # the target has become small
            return
        if just_moved:
            return
        self.hold = max(0, self.hold - 1)
        if pick == "zoom":
            self.zoom.follow(near)
            if both and self.zoom.wanted(near) > 1.3 * self.cfg.views.max_window:
                self.zoom = None                               # the target has become large
                self.seg.second().stop()
        elif pick == "full" and not self.hold:
            self.zoom.follow(full)

    def _search(self, frame):
        """(log, accepted box or None), or None when no search ran in this frame."""
        cfg = self.cfg
        if (self.index - self.lost_at) % max(1, cfg.search.search_every):
            return None
        self.stats["search_rounds"] += 1
        ranked, _, weights = self.search_candidates(frame)
        d = self.scorer.decide(ranked, weights)
        self.decision_counts[d.reason] = self.decision_counts.get(d.reason, 0) + 1
        log = None
        if cfg.runtime.record_candidates:
            log = {"frame": self.index, "reason": d.reason, "accepted": d.accepted, "uncertainty": round(d.uncertainty, 4),
                   "weights": d.weights,
                   "candidates": [{"bbox": [round(v, 1) for v in c.bbox], "rank": round(c.rank_score, 5),
                                   "features": {k: round(v, 5) for k, v in c.features.items()}} for c in ranked[:5]]}
        if not d.accepted:
            self.stats["abstentions"] += int(bool(ranked))
            self.gate.reset()
            return log, None
        found = self.gate.consider(ranked[0])
        return log, None if found is None else found.bbox
