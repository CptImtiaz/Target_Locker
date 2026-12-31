"""Parameters, FLOPs and measured latency of every component.

    python scripts/complexity.py --artifacts .../artifacts --results .../results/runs/lasot/target_locker \
        --out .../results/complexity.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from target_locker.experiments import REPO, base_config, variants  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--results", default=None, help="a run folder; latency is averaged from its *_meta.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import torch
    from target_locker.backends import build_backends
    from target_locker.explain import expected_cost_per_frame, flops_per_call, parameter_table
    from target_locker.heads import FusionModel, IdentityHead

    cfg = variants("main", base_config(), str(Path(args.artifacts).resolve()))["target_locker"]
    seg, emb, det, _ = build_backends(cfg, REPO)
    art = Path(args.artifacts)
    head = IdentityHead.load(art / "identity_head.pt") if (art / "identity_head.pt").exists() else None
    fusion = FusionModel.load(art / "fusion.pt") if (art / "fusion.pt").exists() else None
    out = {"parameters": parameter_table(seg, emb, det, head, fusion), "gflops": flops_per_call(seg, emb, det),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    if args.results:
        totals, frames = {}, 0
        for m in Path(args.results).glob("*_meta.json"):
            meta = json.loads(m.read_text())
            frames += meta["frames"]
            for k, v in (meta.get("timer") or {}).items():
                t = totals.setdefault(k, {"seconds": 0.0, "calls": 0})
                t["seconds"] += v["seconds"]; t["calls"] += v["calls"]
        out["latency"] = {k: {"ms_per_call": 1000 * v["seconds"] / max(1, v["calls"]),
                              "calls_per_frame": v["calls"] / max(1, frames),
                              "ms_per_frame": 1000 * v["seconds"] / max(1, frames)} for k, v in totals.items()}
        rates = {k: v["calls_per_frame"] for k, v in out["latency"].items()}
        out["gflops_per_frame_average"] = expected_cost_per_frame(out["gflops"], rates)
        out["frames_measured"] = frames
    Path(args.out).write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
