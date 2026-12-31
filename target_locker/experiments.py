"""Turn configs/experiments.yaml into concrete variant configurations and trackers."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

from .config import Config, load_config, _set
from .training import apply_calibration

REPO = Path(__file__).resolve().parents[1]


def _substitute(obj, artifacts: str):
    if isinstance(obj, dict):
        return {k: _substitute(v, artifacts) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_substitute(v, artifacts) for v in obj]
    if isinstance(obj, str):
        return obj.replace("${artifacts}", artifacts)
    return obj


def load_experiments(path=REPO / "configs" / "experiments.yaml", artifacts="artifacts") -> dict:
    data = yaml.safe_load(Path(path).read_text())
    data.pop("trained", None)
    return _substitute(data, str(artifacts))


def build_config(base: Config, overrides: dict, sweep: tuple | None = None) -> Config:
    """base -> overrides -> calibration (if any) -> sweep value (sensitivity)."""
    cfg = base.apply(copy.deepcopy(overrides))
    if cfg.paths.calibration and Path(cfg.paths.calibration).exists():
        cfg = apply_calibration(cfg, cfg.paths.calibration)
        # re-apply explicit decision/local overrides so an ablation is never undone by calibration
        cfg = cfg.apply({k: v for k, v in overrides.items() if k in ("decision", "local")})
    elif cfg.paths.calibration:
        raise FileNotFoundError(f"calibration file missing: {cfg.paths.calibration}")
    if sweep is not None:
        _set(cfg, sweep[0], sweep[1])
    return cfg


def by_tracker(group: str, exp: dict | None = None) -> dict[str, list[str]]:
    """Variants of a group per inner tracker. Each tracker has its own ``sam2`` package and needs its own process."""
    exp = exp or load_experiments()
    default = exp.get("method", {}).get("paths", {}).get("tracker", "sam2")
    if group == "sensitivity":
        return {default: []}
    source = exp["main"] if group == "main" else exp["ablation"]
    out: dict[str, list[str]] = {}
    for name in (exp["ablation_core"] if group == "ablation_core" else source):
        own = ((source[name] or {}).get("paths") or {}).get("tracker")
        out.setdefault("sam2" if name == "sam2_only" else own or default, []).append(name)
    return out


def variants(group: str, base: Config, artifacts="artifacts", path=None) -> dict[str, Config]:
    exp = load_experiments(path or REPO / "configs" / "experiments.yaml", artifacts)
    plain, base = base, base.apply(exp.get("method"))
    if group == "main":
        return {name: build_config(plain if name == "sam2_only" else base, ov or {}).apply({"name": name})
                for name, ov in exp["main"].items()}
    if group == "ablation":
        return {name: build_config(base, ov or {}).apply({"name": name}) for name, ov in exp[group].items()}
    if group == "ablation_core":
        return {name: build_config(base, exp["ablation"][name] or {}).apply({"name": name})
                for name in exp["ablation_core"]}
    if group == "sensitivity":
        sens = exp["sensitivity"]
        out = {}
        for key, values in sens["sweeps"].items():
            for v in values:
                name = f"sens__{key}={v}"
                out[name] = build_config(base, sens["base"], (key, v)).apply({"name": name})
        return out
    raise ValueError(f"unknown group {group}")


def make_tracker_factory(cfg: Config, segmenter, embedder, detector):
    """Return fps -> TargetLocker, loading the trained heads once."""
    from .heads import FusionModel, IdentityHead
    from .tracker import TargetLocker

    head = IdentityHead.load(cfg.paths.identity_head, device=cfg.runtime.device) if cfg.paths.identity_head else None
    fusion = FusionModel.load(cfg.paths.fusion_model) if cfg.fusion.mode == "learned" else None
    if cfg.views.enabled:
        from .twoview import TwoViewLocker as TargetLocker  # noqa: F811
    return lambda fps: TargetLocker(cfg, segmenter, embedder, detector, fps, head, fusion)


def base_config(path=None, overrides=None) -> Config:
    return load_config(path or REPO / "configs" / "default.yaml", overrides)
