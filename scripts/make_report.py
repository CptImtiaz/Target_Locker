"""Compute all metrics, statistics, tables and figures from stored runs.

    python scripts/make_report.py --results .../results/runs --out .../results/report \
        --dataset lasot=/content/data/lasot --dataset lasot_ext=/content/data/lasot_ext \
        --artifacts .../artifacts
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from target_locker import data  # noqa: E402
from target_locker.report import gt_cache, make_report  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", action="append", required=True, help="name=data_root (repeatable)")
    ap.add_argument("--artifacts", default=None)
    ap.add_argument("--bootstrap", type=int, default=10000)
    args = ap.parse_args()
    gts = {}
    for item in args.dataset:
        name, _, root = item.partition("=")
        ds = data.get_dataset(name, root)
        gts[name] = gt_cache(ds, Path(args.results) / name / "_gt.pkl")
    make_report(args.results, gts, args.out, args.artifacts, n_boot=args.bootstrap)
    print(f"report written to {args.out} (summary.md, tables/, figures/)")


if __name__ == "__main__":
    main()
