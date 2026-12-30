"""Test the published trackers SAMURAI-T and DAM4SAM-T on our videos (resumable, one process per tracker).

    python scripts/run_external.py --download
    python scripts/run_external.py --tracker samurai_t --dataset uav20l --data-root data/uav20l --protocol mini

Results: results/runs/<dataset>/external_<tracker>/, in the same format as our methods.
Exit code 1 if videos failed and none could be finished.
"""
import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from target_locker import data, external  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="only get the published code")
    ap.add_argument("--tracker", choices=list(external.CODE))
    ap.add_argument("--dataset")
    ap.add_argument("--data-root")
    ap.add_argument("--protocol", default="full", choices=["full", "mini"])
    ap.add_argument("--subsample", type=int, default=1)
    ap.add_argument("--shard", default=None, help="i/n: run every n-th video starting at i")
    ap.add_argument("--results", default=str(REPO / "results" / "runs"))
    ap.add_argument("--code-dir", default=str(REPO / "third_party" / "external"))
    ap.add_argument("--checkpoint", default=str(REPO / "checkpoints" / "sam2.1_hiera_tiny.pt"))
    ap.add_argument("--max-frames", type=int, default=None, help="debug: cap frames per video")
    ap.add_argument("--deadline", type=float, default=None, help="UNIX time after which no new video starts")
    args = ap.parse_args()
    if args.download:
        for name in external.CODE:
            print(name, external.download(name, args.code_dir))
        return 0
    if not (args.tracker and args.dataset and args.data_root):
        ap.error("--tracker, --dataset and --data-root are needed")

    ds = data.get_dataset(args.dataset, args.data_root)
    if args.protocol == "mini":
        ds = ds.subset(data.mini_protocol(ds.names, 1))
    ds = ds.subset(data.shard(data.subsample(ds.names, args.subsample), args.shard))
    out = Path(args.results) / args.dataset / f"external_{args.tracker}"
    print(f"\n=== {args.dataset} / {args.tracker} ({len(ds)} videos) ===", flush=True)
    if all((out / f"{n}_meta.json").exists() for n in ds.names):
        print("=== all done already", flush=True)
        return 0
    external.download(args.tracker, args.code_dir)
    t0 = time.time()
    tracker = external.TRACKERS[args.tracker](args.code_dir, args.checkpoint)
    info = {"tracker": args.tracker, "commit": external.CODE[args.tracker]["commit"]}
    done, failed = external.run_dataset(tracker, ds, out, info, args.max_frames, args.deadline,
                                        log=lambda s: print(s, flush=True))
    print(f"=== {args.tracker}: {done} new, {len(failed)} failed, {time.time() - t0:.0f}s", flush=True)
    if failed:
        print((out / f"{failed[-1]}_error.txt").read_text()[-2000:], flush=True)
    return 1 if failed and not done else 0


if __name__ == "__main__":
    sys.exit(main())
