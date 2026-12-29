"""Run tracker variants on a benchmark (resumable: finished sequences are skipped).

    python scripts/run_experiments.py --dataset lasot --data-root /content/data/lasot \
        --group main --artifacts .../artifacts --results .../results
    python scripts/run_experiments.py ... --group ablation --protocol mini
    python scripts/run_experiments.py ... --group sensitivity --protocol mini
    python scripts/run_experiments.py ... --variants target_locker model5_heuristic

Protocols: full = every test video; mini = first test video of each category
(70 LaSOT / 15 LaSOT_ext), used for the many ablation and sensitivity runs.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from target_locker import data  # noqa: E402
from target_locker.experiments import REPO, base_config, make_tracker_factory, variants  # noqa: E402
from target_locker.runner import import_external, run_dataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--zip-dir", default=None)
    ap.add_argument("--group", default="main", choices=["main", "ablation", "sensitivity", "external"])
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--protocol", default="full", choices=["full", "mini"])
    ap.add_argument("--artifacts", default=str(REPO / "artifacts"))
    ap.add_argument("--results", default=str(REPO / "results" / "runs"))
    ap.add_argument("--config", default=str(REPO / "configs" / "default.yaml"))
    ap.add_argument("--max-frames", type=int, default=None, help="debug: cap frames per video")
    ap.add_argument("--external-dir", default=None, help="--group external: folder of <seq>.txt raw results")
    ap.add_argument("--external-name", default=None)
    ap.add_argument("--set", nargs="*", default=[], help="extra overrides key=value for every variant")
    args = ap.parse_args()

    ds = data.get_dataset(args.dataset, args.data_root, args.zip_dir)
    if args.protocol == "mini":
        ds = ds.subset(data.mini_protocol(ds.names, 1))
    out_root = Path(args.results) / args.dataset
    if args.group == "external":
        n = import_external(args.external_dir, out_root / f"external_{args.external_name}", ds.names)
        print(f"imported {n} sequences for external_{args.external_name}")
        return

    base = base_config(args.config, args.set)
    vs = variants(args.group, base, str(Path(args.artifacts).resolve()))
    if args.variants:
        vs = {k: v for k, v in vs.items() if k in args.variants}
    prefix = {"main": "", "ablation": "abl__", "sensitivity": ""}[args.group]

    from target_locker.backends import build_backends  # heavy imports only when running
    any_cfg = next(iter(vs.values()))
    seg, emb, det, timer = build_backends(any_cfg.apply({"search": {"use_reacquisition": True}}), REPO)
    for name, cfg in vs.items():
        print(f"\n=== {args.dataset} / {prefix}{name} ({len(ds)} videos) ===", flush=True)
        factory = make_tracker_factory(cfg, seg, emb, det if cfg.search.use_reacquisition else None)
        t0 = time.time()
        res = run_dataset(factory, ds, out_root / f"{prefix}{name}", cfg, args.max_frames, timer=timer)
        print(f"=== {name}: {res['done']} done, {len(res['failed'])} failed, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
