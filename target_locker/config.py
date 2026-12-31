"""Single source of truth for every tunable value in Target Locker.

All thresholds that were hard-coded in the first prototype live here, so that ablations,
sensitivity sweeps and data-driven calibration can change them without touching
code. Values can be overridden from YAML files or ``key.sub=value`` strings.
"""
from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any


@dataclass
class ModelPaths:
    sam2_root: str = "third_party/sam2_streaming"
    sam2_config: str = "sam2.1/sam2.1_hiera_t.yaml"
    sam2_checkpoint: str = "checkpoints/sam2.1_hiera_tiny.pt"
    tracker: str = "sam2"                 # sam2 | dam4sam (published DAM4SAM-T code, same weights; own process)
    external_code: str = "third_party/external"   # folder with the published code (scripts/run_external.py --download)
    siglip: str = "google/siglip2-base-patch16-224"
    detector: str = "IDEA-Research/grounding-dino-tiny"
    identity_head: str | None = None      # trained projection head (.pt); None = raw SigLIP 2
    fusion_model: str | None = None       # trained fusion model (.pt); used when fusion.mode == "learned"
    calibration: str | None = None        # calibration.json produced by training/calibrate.py


@dataclass
class LocalTracking:
    verify_every: int = 4                 # SigLIP identity check period while LOCKED (frames)
    loss_threshold: float = 0.68          # identity below this => evidence that the target is lost
    loss_patience: int = 3                # consecutive low identity checks (or empty masks) before declaring a loss
    trust_threshold: float = 0.82         # identity at or above this => frame trusted for memory
    gallery_size: int = 5
    anchor_weight: float = 0.8            # s = a*cos(anchor) + (1-a)*max cos(gallery)
    min_area_fraction_of_initial: float = 0.025
    max_area_fraction_of_frame: float = 0.40
    min_area_ratio_step: float = 0.12
    max_area_ratio_step: float = 6.0
    use_verification: bool = True         # ablation: SAM2 without identity checks
    use_geometry_validator: bool = True   # ablation: shadow / leakage guard


@dataclass
class GeometryLimits:
    axis_asymmetry: float = 2.05
    axis_growth: float = 1.65
    elongation_factor: float = 2.1
    elongation_min: float = 2.8
    fill_factor: float = 0.48
    fill_area_growth: float = 1.3
    progressive_area: float = 4.5
    progressive_asymmetry: float = 1.45
    sudden_area: float = 2.6
    sudden_asymmetry: float = 1.3
    minimum_pixels: int = 12


@dataclass
class Search:
    use_reacquisition: bool = True        # ablation: SAM2-only baseline when False
    search_every: int = 2
    detector_threshold: float = 0.24
    text_threshold: float = 0.20
    nms_iou: float = 0.55
    top_k: int = 12
    reinit_min_overlap: float = 0.10
    keep_sam2: bool = False               # SAM2 keeps running during a search and may pick the target up again itself
    resume_level: float = 0.5             # identity needed for that: 0 = loss_threshold, 1 = trust_threshold
    resume_confirmations: int = 2         # ... in this many frames in a row
    resume_overlap: float = 0.5           # an accepted candidate on SAM2's own mask continues that track
    show_unconfirmed: bool = False        # with keep_sam2: report the tracker's box during a search, confidence < 0.5
    show_level: float = 0.0               # identity needed for that, same scale as resume_level (may be negative)
    zoom_below: float = 0.0               # target side / frame side below which an enlarged crop is also searched
    zoom_window: float = 0.4              # crop side as a fraction of the frame sides
    extra_prompt: str = ""                # second detector phrase next to the category, e.g. "object"


@dataclass
class Memory:
    trusted_update_only: bool = True      # ablation: update memory on every confirmed frame
    max_positions: int = 64
    max_shapes: int = 32
    max_colors: int = 5
    kalman_process_noise: float = 60.0    # px / s^2 (white-acceleration spectral density, scaled)
    kalman_measurement_noise: float = 4.0 # px
    use_camera_compensation: bool = True
    color_bins_h: int = 12
    color_bins_s: int = 8
    geometry_scale_tau: float = 0.9       # log-area tolerance per second of absence (grows with dt)


@dataclass
class Fusion:
    mode: str = "heuristic"               # heuristic | learned | appearance_only
    use_appearance: bool = True
    use_motion: bool = True
    use_geometry: bool = True
    use_color: bool = True
    base_weights: tuple = (0.54, 0.19, 0.13, 0.14)   # appearance, motion, geometry, color
    motion_decay_seconds: float = 2.0
    appearance_floor: float = 0.45        # raw SigLIP cosine mapped to 0 (heuristic rescaling)
    use_distractor_memory: bool = True
    distractor_capacity: int = 16
    distractor_weight: float = 0.25
    distractor_margin: float = 0.0        # abstain when sim(distractor) > sim(target) + margin
    add_runner_up_negatives: bool = True  # co-occurring candidates at a confirmed re-acquisition
    runner_up_min_similarity: float = 0.60


@dataclass
class Decision:
    use_abstention: bool = True           # ablation: accept the top candidate whenever one exists
    min_appearance: float = 0.68
    visual_margin: float = 0.035
    fused_margin: float = 0.045
    max_uncertainty: float = 0.56
    accept_probability: float = 0.80      # learned mode: minimum calibrated p(correct)
    probability_margin: float = 0.10      # learned mode: p(top) - p(runner-up)
    confirmations: int = 2                # temporal recovery gate (k)
    gate_overlap: float = 0.06
    gate_distance: float = 1.2


@dataclass
class Views:
    """Second, enlarged view of the target (twoview.py)."""
    enabled: bool = False                 # needs paths.tracker = dam4sam
    window: float = 8.0                   # window side / target side
    min_window: float = 0.2               # window side / frame side
    max_window: float = 0.8               # a target that needs a larger window gets no second view
    slack: float = 0.2                    # the window moves when the target is this far from its middle (/ window side)
    resize: float = 1.5                   # ... and is resized when the target's size changed by this factor
    agree: float = 0.3                    # overlap at which both views mean the same object
    margin: float = 0.15                  # identity difference, summed over frames, that changes the believed view
    show_agree: float = -0.5              # identity needed to report a box, same scale as search.resume_level
    show_single: float = -0.25            # ... when the views do not agree
    hold: int = 5                         # frames the window stays at a place the detector proposed
    motion: float = 0.0                   # weight of the motion prediction when the views disagree (0 = identity only)
    repair_after: int = 0                 # restart the wrong view after this many frames of disagreement (0 = never)
    full_every: int = 1                   # while all is well, use the whole-frame view only in every n-th frame
    head: str | None = None               # identity head for tracked boxes, trained on small and blurred crops (viewhead.py)
    box_head: str | None = None           # corrects the reported box and says whether the target is there (boxhead.py)
    hide_absent: bool = False             # no box when the box head says the target is not there


@dataclass
class Runtime:
    device: str = "cuda"
    max_side: int = 960                   # frames are resized so the long side is at most this
    record_candidates: bool = True        # keep per-search candidate logs (calibration / AURC)
    seed: int = 0


@dataclass
class Config:
    name: str = "target_locker"
    paths: ModelPaths = field(default_factory=ModelPaths)
    local: LocalTracking = field(default_factory=LocalTracking)
    geometry: GeometryLimits = field(default_factory=GeometryLimits)
    search: Search = field(default_factory=Search)
    memory: Memory = field(default_factory=Memory)
    fusion: Fusion = field(default_factory=Fusion)
    decision: Decision = field(default_factory=Decision)
    views: Views = field(default_factory=Views)
    runtime: Runtime = field(default_factory=Runtime)

    # ------------------------------------------------------------------ helpers
    def to_dict(self) -> dict:
        return asdict(self)

    def copy(self) -> "Config":
        return copy.deepcopy(self)

    def apply(self, overrides: dict | None) -> "Config":
        """Return a copy with nested overrides applied ({"fusion": {"use_motion": False}})."""
        cfg = self.copy()
        for key, value in _flatten(overrides or {}).items():
            _set(cfg, key, value)
        return cfg

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, default=str))


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict) and not key.endswith("base_weights"):
            out.update(_flatten(v, key))
        else:
            out[key] = v
    return out


def _set(obj: Any, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    for p in parts[:-1]:
        if not hasattr(obj, p):
            raise KeyError(f"Unknown config section '{p}' in '{dotted}'")
        obj = getattr(obj, p)
    leaf = parts[-1]
    if not is_dataclass(obj) or leaf not in {f.name for f in fields(obj)}:
        raise KeyError(f"Unknown config key '{dotted}'")
    current = getattr(obj, leaf)
    if isinstance(current, tuple) and isinstance(value, list):
        value = tuple(value)
    setattr(obj, leaf, value)


def parse_override(text: str) -> dict:
    """'fusion.use_motion=false' -> {'fusion.use_motion': False} (YAML scalar parsing)."""
    import yaml

    key, _, raw = text.partition("=")
    if not _:
        raise ValueError(f"Override must look like key=value, got '{text}'")
    return {key.strip(): yaml.safe_load(raw)}


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    import yaml

    cfg = Config()
    if path:
        data = yaml.safe_load(Path(path).read_text()) or {}
        cfg = cfg.apply(data)
    for item in overrides or []:
        cfg = cfg.apply(parse_override(item))
    return cfg
