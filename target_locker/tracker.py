"""Target Locker tracker: LOCKED -> SEARCHING -> REACQUIRED state machine.

Frame-by-frame API so the same code serves the Colab app, the benchmark runner
and the training-data collectors:

    tl = TargetLocker(cfg, segmenter, embedder, detector, fps)
    r0 = tl.initialize(frame0, bbox=(x1, y1, x2, y2))     # or point=(x, y)
    for frame in frames[1:]:
        r = tl.step(frame)                                 # FrameResult
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .camera import CameraMotion
from .config import Config
from .distractor import DistractorMemory
from .fusion import CandidateScorer
from .geometry import bbox_from_mask, geometry, iou_xyxy, validate
from .identity import IdentityModel
from .memory import ObjectMemory
from .policy import Candidate, RecoveryGate


@dataclass
class FrameResult:
    index: int
    state: str                      # LOCKED | SEARCHING | REACQUIRED
    bbox: Optional[tuple]           # xyxy or None when the target is declared absent
    confidence: float               # presence confidence in [0, 1] (long-term metrics)
    identity: Optional[float] = None
    sam_quality: Optional[float] = None
    mask: Optional[np.ndarray] = None
    search: Optional[dict] = None   # candidate log for this frame (if a search ran)
    events: list = field(default_factory=list)


def _nms(dets, iou_thr, top_k, min_side=4):
    dets = sorted(((tuple(b), float(s)) for b, s in dets), key=lambda d: d[1], reverse=True)
    keep = []
    for b, s in dets:
        if b[2] - b[0] < min_side or b[3] - b[1] < min_side:
            continue
        if all(iou_xyxy(b, k[0]) < iou_thr for k in keep):
            keep.append((b, s))
        if len(keep) >= top_k:
            break
    return keep


class TargetLocker:
    def __init__(self, cfg: Config, segmenter, embedder, detector=None, fps: float = 30.0,
                 identity_head=None, fusion_model=None, keep_masks: bool = False):
        self.cfg = cfg
        self.seg = segmenter
        self.det = detector
        if detector is not None and hasattr(detector, "box_threshold"):
            detector.box_threshold = cfg.search.detector_threshold
            detector.text_threshold = cfg.search.text_threshold
        lt = cfg.local
        self.identity = IdentityModel(embedder, identity_head, lt.anchor_weight, lt.gallery_size,
                                      lt.trust_threshold if cfg.memory.trusted_update_only else lt.loss_threshold)
        self.scorer = CandidateScorer(cfg, fusion_model)
        self.fps = float(fps)
        self.keep_masks = keep_masks
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self.memory = ObjectMemory(self.fps, self.cfg.memory)
        self.camera = CameraMotion()
        self.distractors = DistractorMemory(self.cfg.fusion.distractor_capacity)
        d = self.cfg.decision
        self.gate = RecoveryGate(d.confirmations, d.gate_overlap, d.gate_distance)
        self.state = "LOCKED"
        self.index = -1
        self.reference_geometry = None
        self.last_geometry = None
        self.previous_area = None
        self.initial_area = 1
        self.last_identity = None
        self.lost_at = None
        self.low_checks = self.empty_masks = 0
        self.sam2_running = True                                # False after a stop: its track is gone
        self.resume_count = 0
        self.last_seen = None                                   # (box, camera offset) of the last locked frame
        self.stats = dict(loss_events=0, search_rounds=0, abstentions=0, confirmed_reacquisitions=0,
                          rejected_reacquisitions=0, geometry_rejections=0, identity_rejections=0,
                          identity_checks=0, locked_frames=0, resumed_tracks=0)
        self.decision_counts: dict[str, int] = {}
        self.events: list[dict] = []

    # ------------------------------------------------------------- utilities
    def _valid_mask(self, mask, previous_area, initial_area):
        lt = self.cfg.local
        area = int(mask.sum())
        if area < max(6, int(initial_area * lt.min_area_fraction_of_initial)):
            return False
        if area > lt.max_area_fraction_of_frame * mask.size:
            return False
        if previous_area:
            ratio = area / max(1, previous_area)
            if ratio < lt.min_area_ratio_step or ratio > lt.max_area_ratio_step:
                return False
        return True

    def _geometry_ok(self, mask, previous=None):
        if not self.cfg.local.use_geometry_validator:
            return True
        ok, _ = validate(mask, self.reference_geometry, previous, self.cfg.geometry)
        if not ok:
            self.stats["geometry_rejections"] += 1
        return ok

    def _confidence(self, quality):
        lt = self.cfg.local
        s = self.last_identity
        if s is None:
            ident = 1.0
        else:
            ident = float(np.clip(0.5 + 0.5 * (s - lt.loss_threshold) / max(1e-6, lt.trust_threshold - lt.loss_threshold), 0, 1))
        return float(np.clip((quality if quality is not None else 1.0) * ident, 0.0, 1.0))

    def _camera_offset(self):
        return np.zeros(2) if self.camera.offset is None else np.array(self.camera.offset, float)

    def _stop_sam2(self):
        self.seg.stop()
        self.sam2_running = False

    def _event(self, kind, **kw):
        e = {"frame": self.index, "event": kind, **kw}
        self.events.append(e)
        self.memory.events.append(e)
        return e

    # ------------------------------------------------------------ public API
    def initialize(self, frame, bbox=None, point=None, description: str = "") -> FrameResult:
        self.reset()
        self.index = 0
        self.camera.update(frame)
        mask, quality = self.seg.start(frame, bbox=bbox, point=point)
        box = bbox_from_mask(mask)
        if box is None or not self._valid_mask(mask, None, 1):
            if bbox is None:
                raise RuntimeError("SAM2 could not segment the selected target; choose another point.")
            x1, y1, x2, y2 = map(int, bbox)                    # benchmark protocol: trust the given box
            mask = np.zeros(frame.shape[:2], bool)
            mask[max(0, y1):y2, max(0, x1):x2] = True
            box = (x1, y1, x2, y2)
        self.initial_area = self.previous_area = int(mask.sum())
        self.reference_geometry = self.last_geometry = geometry(mask)
        target_box = tuple(bbox) if bbox is not None else box
        label = self.identity.initialize(frame, target_box, description)
        self.memory.category = label
        self.memory.observe(frame, 0, target_box, self.initial_area, cam_offset=self.camera.offset, force=True)
        self.last_seen = (tuple(target_box), self._camera_offset())
        self.last_identity = None
        self.stats["target_label"] = label
        self.stats["locked_frames"] += 1
        return FrameResult(0, "LOCKED", tuple(target_box), 1.0, None, quality,
                           mask if self.keep_masks else None)

    def step(self, frame) -> FrameResult:
        self.index += 1
        self.camera.update(frame)
        if self.state == "LOCKED":
            return self._step_locked(frame)
        return self._step_searching(frame)

    # --------------------------------------------------------------- LOCKED
    def _step_locked(self, frame) -> FrameResult:
        """One sign alone never ends a track: an odd mask shape only triggers an identity check.

        Lost = odd shape AND low identity, or ``loss_patience`` low identity checks in a row,
        or ``loss_patience`` empty masks in a row. SAM2 keeps running until then.
        """
        cfg, lt = self.cfg, self.cfg.local
        mask, quality = self.seg.track(frame)
        box = bbox_from_mask(mask)
        odd_shape = box is not None and lt.use_geometry_validator and not (
            self._geometry_ok(mask, self.last_geometry)
            and self._valid_mask(mask, self.previous_area, self.initial_area))
        self.empty_masks = self.empty_masks + 1 if box is None else 0
        identity = emb = None
        lost = self.empty_masks >= lt.loss_patience
        if box is not None and lt.use_verification and (odd_shape or self.index % max(1, lt.verify_every) == 0):
            scores, embs = self.identity.score(frame, [box])
            identity, emb = float(scores[0]), embs[0]
            self.stats["identity_checks"] += 1
            low = identity < lt.loss_threshold
            self.stats["identity_rejections"] += int(low)
            self.low_checks = self.low_checks + 1 if low else 0
            lost = low and (odd_shape or self.low_checks >= lt.loss_patience)
        if box is None or lost:
            if not lost:                                        # empty mask: give SAM2 a moment to recover
                return FrameResult(self.index, "LOCKED", None, 0.0, identity, quality)
            if not cfg.search.use_reacquisition:
                # Ablation / SAM2 baseline: keep SAM2 running, only suppress this frame's output.
                return FrameResult(self.index, "LOCKED", None, 0.0, identity, quality)
            self.state = "SEARCHING"
            self.stats["loss_events"] += 1
            self.lost_at = self.index
            self.low_checks = self.empty_masks = 0
            self.resume_count = 0
            self.gate.reset()
            if not cfg.search.keep_sam2:
                self._stop_sam2()
            self._event("lost", identity=identity)
            return FrameResult(self.index, "SEARCHING", None, 0.0, identity, quality, events=["lost"])
        self.previous_area = int(mask.sum())
        self.last_geometry = geometry(mask)
        self.last_seen = (box, self._camera_offset())
        if identity is not None:
            self.last_identity = identity
            if identity >= lt.loss_threshold:                   # a doubtful frame never enters the memory
                self.identity.update_trusted(emb, identity)
                self.memory.observe(frame, self.index, box, self.previous_area, identity, self.camera.offset,
                                    force=not cfg.memory.trusted_update_only, trust_threshold=lt.trust_threshold)
        self.stats["locked_frames"] += 1
        return FrameResult(self.index, "LOCKED", box, self._confidence(quality), identity, quality,
                           mask if self.keep_masks else None)

    # ------------------------------------------------------------ SEARCHING
    def _detect(self, frame):
        """Detector boxes of the whole frame and, for a small target, of an enlarged crop where it was last seen."""
        sc = self.cfg.search
        prompt = f"{self.identity.label}. {sc.extra_prompt}" if sc.extra_prompt else self.identity.label
        dets = list(self.det.detect(frame, prompt))
        (x1, y1, x2, y2), offset = self.last_seen
        h, w = frame.shape[:2]
        if ((x2 - x1) * (y2 - y1) / (w * h)) ** 0.5 < sc.zoom_below:
            cw, ch = int(w * sc.zoom_window), int(h * sc.zoom_window)
            cx, cy = np.array([(x1 + x2) / 2, (y1 + y2) / 2]) + self._camera_offset() - offset
            ox, oy = int(np.clip(cx - cw / 2, 0, w - cw)), int(np.clip(cy - ch / 2, 0, h - ch))
            crop = np.ascontiguousarray(frame[oy:oy + ch, ox:ox + cw])
            dets += [((a + ox, b + oy, c + ox, d + oy), s) for (a, b, c, d), s in self.det.detect(crop, prompt)]
        return dets

    def _follow_sam2(self, frame):
        """Let SAM2 continue its track during a search. Returns (mask, box, quality, identity, embedding) or None."""
        mask, quality = self.seg.track(frame)
        box = bbox_from_mask(mask)
        if box is None or not self._valid_mask(mask, None, self.initial_area):
            self.resume_count = 0
            return None
        scores, embs = self.identity.score(frame, [box])
        identity, needed = float(scores[0]), self._identity_at(self.cfg.search.resume_level)
        self.resume_count = self.resume_count + 1 if identity >= needed else 0
        return mask, box, quality, identity, embs[0]

    def _identity_at(self, level):
        """0 = loss threshold, 1 = trust threshold."""
        lt = self.cfg.local
        return lt.loss_threshold + level * (lt.trust_threshold - lt.loss_threshold)

    def _unconfirmed(self, track):
        """(box, confidence, identity) of the running track during a search. Not a lock: confidence stays below 0.5,
        and nothing is written to the memory."""
        sc = self.cfg.search
        if track is None or not sc.show_unconfirmed or track[3] < self._identity_at(sc.show_level):
            return None, 0.0, None if track is None else track[3]
        quality = 1.0 if track[2] is None else float(np.clip(track[2], 0, 1))
        return track[1], 0.49 * quality * float(np.clip(track[3], 0, 1)), track[3]

    def _lock_again(self, frame, mask, box, quality, identity, emb, log, how):
        cfg, lt = self.cfg, self.cfg.local
        self.state = "LOCKED"
        self.stats["confirmed_reacquisitions"] += 1
        self.previous_area = int(mask.sum())
        self.last_geometry = geometry(mask)
        self.last_seen = (box, self._camera_offset())
        self.last_identity = identity
        self.identity.update_trusted(emb, identity)
        self.memory.observe(frame, self.index, box, self.previous_area, identity, self.camera.offset,
                            force=not cfg.memory.trusted_update_only, trust_threshold=lt.trust_threshold)
        self._event("reacquired", identity=identity, how=how, after_frames=self.index - (self.lost_at or self.index))
        self.gate.reset()
        self.resume_count = 0
        self.stats["locked_frames"] += 1
        return FrameResult(self.index, "REACQUIRED", box, self._confidence(quality), identity, quality,
                           mask if self.keep_masks else None, search=log, events=["reacquired"])

    def search_candidates(self, frame):
        """Detector proposals -> identity / distractor scores -> fused ranking (no state change)."""
        cfg = self.cfg
        dets = self._detect(frame) if self.det is not None else []
        dets = _nms(dets, cfg.search.nms_iou, cfg.search.top_k)
        if not dets:
            return [], [], {}
        boxes = [b for b, _ in dets]
        sims, embs = self.identity.score(frame, boxes)
        negs = (self.distractors.similarity(embs) if cfg.fusion.use_distractor_memory
                else -np.ones(len(boxes)))
        cands = [Candidate(b, s, float(si), negative_score=float(n)) for (b, s), si, n in zip(dets, sims, negs)]
        emb_by_box = {c.bbox: e for c, e in zip(cands, embs)}
        ranked, weights = self.scorer.score(frame, cands, self.memory, self.index, self.camera)
        return ranked, [emb_by_box[c.bbox] for c in ranked], weights

    def _step_searching(self, frame) -> FrameResult:
        cfg = self.cfg
        track = self._follow_sam2(frame) if cfg.search.keep_sam2 and self.sam2_running else None
        shown = self._unconfirmed(track)
        if track is not None and self.resume_count >= cfg.search.resume_confirmations:
            self.stats["resumed_tracks"] += 1
            return self._lock_again(frame, *track, None, "sam2")
        since = self.index - (self.lost_at or self.index)
        if since % max(1, cfg.search.search_every) and since != 1:
            return FrameResult(self.index, "SEARCHING", *shown)
        self.stats["search_rounds"] += 1
        ranked, embs, weights = self.search_candidates(frame)
        decision = self.scorer.decide(ranked, weights)
        self.decision_counts[decision.reason] = self.decision_counts.get(decision.reason, 0) + 1
        log = None
        if cfg.runtime.record_candidates:
            log = {"frame": self.index, "reason": decision.reason, "accepted": decision.accepted,
                   "uncertainty": round(decision.uncertainty, 4), "weights": decision.weights,
                   "candidates": [{"bbox": [round(v, 1) for v in c.bbox], "rank": round(c.rank_score, 5),
                                   "features": {k: round(v, 5) for k, v in c.features.items()}}
                                  for c in ranked[:5]]}
        if not decision.accepted:
            self.stats["abstentions"] += int(bool(ranked))
            self.gate.reset()
            return FrameResult(self.index, "SEARCHING", *shown, search=log)
        found = self.gate.consider(ranked[0])
        if found is None:
            return FrameResult(self.index, "SEARCHING", *shown, search=log)
        if (track is not None and track[3] >= cfg.local.loss_threshold
                and iou_xyxy(track[1], found.bbox) >= cfg.search.resume_overlap):
            self.stats["resumed_tracks"] += 1                   # same object: keep SAM2's memory of it
            if log is not None:
                log["reinit"] = "accepted"
            return self._lock_again(frame, *track, log, "sam2+detector")
        return self._try_reinitialize(frame, found, ranked, embs, log)

    def _try_reinitialize(self, frame, found, ranked, embs, log) -> FrameResult:
        cfg, lt = self.cfg, self.cfg.local
        mask, quality = self.seg.start(frame, bbox=found.bbox)
        self.sam2_running = True
        self.resume_count = 0
        new_box = bbox_from_mask(mask)
        # the shape may have changed since frame 0, so an odd shape is counted but identity decides
        self._geometry_ok(mask)
        ok = (new_box is not None and self._valid_mask(mask, None, self.initial_area)
              and iou_xyxy(new_box, found.bbox) >= cfg.search.reinit_min_overlap)
        identity = None
        emb = None
        if ok:
            scores, e = self.identity.score(frame, [new_box])
            identity, emb = float(scores[0]), e[0]
            ok = identity >= lt.loss_threshold
        found_emb = embs[0] if ranked and ranked[0] is found else None   # the gate returns this round's top
        if not ok:
            self.stats["rejected_reacquisitions"] += 1
            # only a failed identity check shows that this was another object
            if cfg.fusion.use_distractor_memory and found_emb is not None and identity is not None:
                self.distractors.add(found_emb, "failed_reinit")
            self._stop_sam2()
            self.gate.reset()
            self._event("rejected_reinit", identity=identity)
            if log is not None:
                log["reinit"] = "rejected"
            return FrameResult(self.index, "SEARCHING", None, 0.0, identity, quality, search=log)
        if cfg.fusion.use_distractor_memory and cfg.fusion.add_runner_up_negatives:
            for c, e in zip(ranked, embs):
                if (c.bbox != found.bbox and c.identity_score >= cfg.fusion.runner_up_min_similarity
                        and iou_xyxy(c.bbox, new_box) < 0.1):
                    self.distractors.add(e, "runner_up")
        if log is not None:
            log["reinit"] = "accepted"
        return self._lock_again(frame, mask, new_box, quality, identity, emb, log, "detector")

    # --------------------------------------------------------------- report
    def summary(self) -> dict:
        return {"stats": dict(self.stats), "decisions": dict(self.decision_counts),
                "memory": self.memory.summary(), "camera": self.camera.summary(),
                "distractors": self.distractors.summary(), "identity_embeddings": self.identity.calls}
