"""Run tracker variants on a benchmark (resumable: finished sequences are skipped).

    python scripts/run_experiments.py --dataset lasot --data-root /content/data/lasot \
        --group main --artifacts .../artifacts --results .../results
    python scripts/run_experiments.py ... --group ablation --protocol mini
    python scripts/run_experiments.py ... --group sensitivity --protocol mini
    python scripts/run_experiments.py ... --variants target_locker sam2_only

Protocols: full = every test video; mini = first test video of each category
(70 LaSOT / 15 LaSOT_ext / all 20 UAV20L), used for the many ablation and sensitivity runs.
Two GPUs: run two processes with --shard 0/2 and --shard 1/2 (see scripts/parallel.py).
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from target_locker import data  # noqa: E402
from target_locker.experiments import REPO, base_config, make_tracker_factory, variants  # noqa: E402
from target_locker.runner import config_hash, import_external, run_dataset  # noqa: E402


def main_equivalents(group, vs, base, artifacts) -> dict:
    """Ablation variants whose settings are identical to a main method, e.g. {'full': 'target_locker'}."""
    if group not in ("ablation", "ablation_core"):
        return {}

    def settings(cfg):                                    # everything except the label of the variant
        return config_hash(cfg.apply({"name": ""}))
    main_methods = {settings(c): n for n, c in variants("main", base, artifacts).items()}
    return {n: main_methods[settings(c)] for n, c in vs.items() if settings(c) in main_methods}


def reuse_results(src: Path, dst: Path, names) -> int:
    """Copy the finished videos of one run folder to another; the _meta.json marker goes last."""
    n = 0
    for name in names:
        if not (src / f"{name}_meta.json").exists() or (dst / f"{name}_meta.json").exists():
            continue
        dst.mkdir(parents=True, exist_ok=True)
        for end in (".txt", "_conf.txt", "_identity.txt", "_state.txt", "_search.jsonl.gz", "_meta.json"):
            shutil.copy2(src / f"{name}{end}", dst / f"{name}{end}")
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--zip-dir", default=None)
    ap.add_argument("--group", default="main", choices=["main", "ablation", "ablation_core", "sensitivity", "external"])
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--protocol", default="full", choices=["full", "mini"])
    ap.add_argument("--artifacts", default=str(REPO / "artifacts"))
    ap.add_argument("--results", default=str(REPO / "results" / "runs"))
    ap.add_argument("--config", default=str(REPO / "configs" / "default.yaml"))
    ap.add_argument("--max-frames", type=int, default=None, help="debug: cap frames per video")
    ap.add_argument("--external-dir", default=None, help="--group external: folder of <seq>.txt raw results")
    ap.add_argument("--external-name", default=None)
    ap.add_argument("--set", nargs="*", default=[], help="extra overrides key=value for every variant")
    ap.add_argument("--shard", default=None, help="i/n: run every n-th video starting at i (one shard per GPU)")
    ap.add_argument("--subsample", type=int, default=1, help="keep every k-th video after the protocol")
    ap.add_argument("--hours", type=float, default=None, help="stop starting new videos after this many hours")
    ap.add_argument("--deadline", type=float, default=None, help="UNIX time after which no new video starts")
    args = ap.parse_args()

    ds = data.get_dataset(args.dataset, args.data_root, args.zip_dir)
    if args.protocol == "mini":
        ds = ds.subset(data.mini_protocol(ds.names, 1))
    ds = ds.subset(data.shard(data.subsample(ds.names, args.subsample), args.shard))
    deadline = args.deadline or (time.time() + 3600 * args.hours if args.hours else None)
    out_root = Path(args.results) / args.dataset
    if args.group == "external":
        n = import_external(args.external_dir, out_root / f"external_{args.external_name}", ds.names)
        print(f"imported {n} sequences for external_{args.external_name}")
        return

    base = base_config(args.config, args.set)
    vs = variants(args.group, base, str(Path(args.artifacts).resolve()))
    if args.variants:
        vs = {k: v for k, v in vs.items() if k in args.variants}
    prefix = {"main": "", "ablation": "abl__", "ablation_core": "abl__", "sensitivity": ""}[args.group]

    parts: dict[str, list[str]] = {}
    for name, cfg in vs.items():
        parts.setdefault(cfg.paths.tracker, []).append(name)
    if len(parts) > 1:                                    # each inner tracker needs its own process
        codes = [subprocess.run([sys.executable, *sys.argv, "--variants", *names]).returncode for names in parts.values()]
        return max(codes, key=abs)

    from target_locker.backends import build_backends  # heavy imports only when running
    any_cfg = next(iter(vs.values()))
    seg, emb, det, timer = build_backends(any_cfg.apply({"search": {"use_reacquisition": True}}), REPO)
    same_as_main = main_equivalents(args.group, vs, base, str(Path(args.artifacts).resolve()))
    for name, cfg in vs.items():
        print(f"\n=== {args.dataset} / {prefix}{name} ({len(ds)} videos) ===", flush=True)
        factory = make_tracker_factory(cfg, seg, emb, det if cfg.search.use_reacquisition else None)
        t0 = time.time()
        if name in same_as_main and args.max_frames is None:
            k = reuse_results(out_root / same_as_main[name], out_root / f"{prefix}{name}", ds.names)
            if k:
                print(f"reused {k} videos from {same_as_main[name]} (same settings)", flush=True)
        res = run_dataset(factory, ds, out_root / f"{prefix}{name}", cfg, args.max_frames, timer=timer,
                          deadline=deadline)
        print(f"=== {name}: {res['done']} done, {len(res['failed'])} failed, {time.time() - t0:.0f}s", flush=True)
        if res["stopped_at_deadline"]:
            print("=== deadline reached; re-run the same command in the next session to continue", flush=True)
            break


if __name__ == "__main__":
    sys.exit(main())
