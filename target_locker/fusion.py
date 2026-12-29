"""Candidate scoring and the abstention decision.

Three modes:
* ``appearance_only`` - Model 4 behaviour (rank by SigLIP similarity only);
* ``heuristic``      - Model 5 reliability-weighted fusion (bugs fixed);
* ``learned``        - FusionModel gives a calibrated p(candidate is the target).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import exp, log1p

import numpy as np

from .config import Config
from .heads import FEATURE_NAMES
from .policy import Candidate

CUES = ("appearance", "motion", "geometry", "color")


@dataclass
class Decision:
    accepted: bool
    reason: str
    uncertainty: float
    margin: float
    weights: dict = field(default_factory=dict)


class CandidateScorer:
    def __init__(self, cfg: Config, fusion_model=None):
        self.cfg = cfg
        self.model = fusion_model
        if cfg.fusion.mode == "learned" and fusion_model is None:
            raise ValueError("fusion.mode='learned' needs paths.fusion_model")
        self.history: list[dict] = []

    # ---------------------------------------------------------------- features
    def features(self, frame, candidates: list[Candidate], memory, index, camera) -> list[dict]:
        n = len(candidates)
        sims = np.array([c.identity_score for c in candidates], float)
        ref = memory.appearance_reference()
        dt = memory.seconds_since_trusted(index)
        cam_off = camera.offset if camera is not None else None
        rows = []
        for i, c in enumerate(candidates):
            others = np.delete(sims, i)
            m_cue, maha, _ = memory.motion(c.bbox, index, cam_off)
            row = {
                "app_sim": float(c.identity_score),
                "app_rel": float(c.identity_score - ref),
                "app_gap_next": float(c.identity_score - (others.max() if len(others) else -1.0)),
                "neg_sim": float(c.negative_score),
                "app_minus_neg": float(c.identity_score - c.negative_score),
                "motion_cue": float(m_cue),
                "motion_maha": float(min(maha, 100.0)) if np.isfinite(maha) else 100.0,
                "geometry_cue": float(memory.geometry(c.bbox, index)),
                "color_cue": float(memory.color_similarity(frame, c.bbox)),
                "det_score": float(c.detector_score),
                "log_dt": float(log1p(dt)),
                "cam_response": float(camera.response) if camera is not None else 1.0,
                "cam_shift": float(camera.shift_magnitude(frame.shape)) if camera is not None else 0.0,
                "memory_size": float(min(1.0, len(memory.positions) / 32.0)),
                "n_candidates": float(min(1.0, n / 12.0)),
            }
            assert set(row) == set(FEATURE_NAMES)
            c.features = row
            rows.append(row)
        return rows

    # --------------------------------------------------------------- weights
    def _heuristic_weights(self, rows, memory, index, camera) -> dict:
        f = self.cfg.fusion
        dt = memory.seconds_since_trusted(index)
        visual_quality = float(np.clip(max(r["app_sim"] for r in rows), 0.0, 1.0))
        rho_motion = exp(-dt / max(1e-6, f.motion_decay_seconds))
        if camera is not None and rows[0]["cam_shift"] > 0.005:
            # camera is moving: motion is only as reliable as the shift estimate
            rho_motion *= 0.3 + 0.7 * rows[0]["cam_response"]
        rho_motion = float(np.clip(rho_motion, 0.02, 1.0))
        geometry_quality = float(np.clip(len(memory.shapes) / 5.0, 0.2, 1.0))
        color_quality = float(np.clip(len(memory.colors) / 4.0, 0.2, 1.0))
        base = dict(zip(CUES, f.base_weights))
        raw = {"appearance": base["appearance"] * max(0.15, visual_quality),
               "motion": base["motion"] * rho_motion,
               "geometry": base["geometry"] * geometry_quality,
               "color": base["color"] * color_quality}
        enabled = {"appearance": f.use_appearance, "motion": f.use_motion,
                   "geometry": f.use_geometry, "color": f.use_color}
        raw = {k: (v if enabled[k] else 0.0) for k, v in raw.items()}
        total = sum(raw.values()) or 1.0
        weights = {k: v / total for k, v in raw.items()}
        weights["_quality"] = {"visual": visual_quality, "motion": rho_motion,
                               "geometry": geometry_quality, "color": color_quality}
        return weights

    def _appearance_cue(self, sim, ref):
        floor = self.cfg.fusion.appearance_floor
        top = max(ref, floor + 0.05)
        return float(np.clip((sim - floor) / (top - floor), 0.0, 1.0))

    def _distractor_penalty(self, row):
        f = self.cfg.fusion
        if not f.use_distractor_memory or row["neg_sim"] <= -1.0:
            return 0.0
        excess = row["neg_sim"] - (row["app_sim"] - 0.05)
        return float(f.distractor_weight * np.clip(excess / 0.10, 0.0, 1.0))

    # ----------------------------------------------------------------- score
    def score(self, frame, candidates: list[Candidate], memory, index, camera):
        """Fill ``rank_score`` and return (sorted candidates, weights)."""
        if not candidates:
            return [], {}
        rows = self.features(frame, candidates, memory, index, camera)
        mode = self.cfg.fusion.mode
        weights = {}
        if mode == "appearance_only":
            for c, r in zip(candidates, rows):
                c.rank_score = r["app_sim"]
        elif mode == "learned":
            probs = self.model.predict(rows)
            for c, p in zip(candidates, probs):
                c.rank_score = float(p)
        else:
            weights = self._heuristic_weights(rows, memory, index, camera)
            ref = memory.appearance_reference()
            for c, r in zip(candidates, rows):
                cue = {"appearance": self._appearance_cue(r["app_sim"], ref),
                       "motion": r["motion_cue"], "geometry": r["geometry_cue"], "color": r["color_cue"]}
                c.rank_score = float(sum(weights[k] * cue[k] for k in CUES) - self._distractor_penalty(r))
        ranked = sorted(candidates, key=lambda c: c.rank_score, reverse=True)
        return ranked, weights

    # -------------------------------------------------------------- decision
    def decide(self, ranked: list[Candidate], weights: dict) -> Decision:
        d, f = self.cfg.decision, self.cfg.fusion
        if not ranked:
            return Decision(False, "no_candidates", 1.0, 0.0, {})
        top = ranked[0]
        runner = ranked[1] if len(ranked) > 1 else None
        margin = (top.rank_score - runner.rank_score) if runner else 1.0
        visual_margin = (top.identity_score - max(c.identity_score for c in ranked[1:])) if runner else 1.0
        wd = {k: round(v, 4) for k, v in weights.items() if k in CUES}
        mode = f.mode
        if mode == "learned":
            uncertainty = float(1.0 - top.rank_score)
        elif mode == "appearance_only":
            uncertainty = float(1.0 - np.clip(top.identity_score, 0, 1))
        else:
            q = weights.get("_quality", {})
            ambiguity = max(0.0, 1.0 - max(0.0, margin) / 0.12) if runner else 0.0
            uncertainty = float(np.clip(0.45 * ambiguity + 0.25 * (1 - q.get("visual", 1))
                                        + 0.20 * (1 - q.get("motion", 1)) + 0.10 * (1 - q.get("geometry", 1)), 0, 1))
        if not d.use_abstention:
            return Decision(True, "accepted_without_abstention", uncertainty, margin, wd)

        appearance_used = f.use_appearance or mode == "appearance_only"
        if mode == "learned":
            if top.rank_score < d.accept_probability:
                reason = "low_probability"
            elif runner and margin < d.probability_margin:
                reason = "probability_tie"
            elif f.use_distractor_memory and top.negative_score > top.identity_score + f.distractor_margin:
                reason = "distractor_match"
            else:
                reason = "candidate_supported"
        else:
            if appearance_used and top.identity_score < d.min_appearance:
                reason = "weak_appearance"
            elif appearance_used and runner and visual_margin < d.visual_margin:
                reason = "visual_tie"
            elif mode == "heuristic" and runner and margin < d.fused_margin:
                reason = "fusion_tie"
            elif (mode == "heuristic" and f.use_distractor_memory
                  and top.negative_score > top.identity_score + f.distractor_margin):
                reason = "distractor_match"
            elif mode == "heuristic" and uncertainty > d.max_uncertainty:
                reason = "uncertain"
            else:
                reason = "candidate_supported"
        return Decision(reason == "candidate_supported", reason, uncertainty, float(margin), wd)
