"""Main comparison, then the core ablations, on all GPUs of this machine.

    python scripts/run_plan.py --artifacts A --results R --data-root D --log-dir L --deadline 1798600861

Each GPU takes its own share of the videos (--shard i/N) through all datasets of a group. The ablations start only
when every GPU has finished the main comparison, because they reuse its target_locker results.
Finished videos are skipped. Exit code 1 if any part failed.
"""
import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATASETS = ("uav20l", "lasot_ext", "lasot")                          # small ones first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--data-root", required=True, help="folder with uav20l/, lasot_ext/, lasot/")
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--gpus", type=int, default=None, help="default: all visible GPUs")
    ap.add_argument("--protocol", default="mini")
    ap.add_argument("--ablation-subsample", type=int, default=2)
    ap.add_argument("--deadline", type=float, default=None, help="UNIX time after which no new video starts")
    ap.add_argument("--report-every", type=float, default=300, help="seconds between progress lines")
    ap.add_argument("--runner", default=str(REPO / "scripts" / "run_experiments.py"), help=argparse.SUPPRESS)
    args = ap.parse_args()
    n = args.gpus
    if n is None:
        import torch
        n = max(1, torch.cuda.device_count())
    logs = Path(args.log_dir)
    logs.mkdir(parents=True, exist_ok=True)
    procs, failed, stopping = {}, [], threading.Event()

    def late():
        return args.deadline is not None and time.time() > args.deadline

    def worker(gpu, group, sub):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
        for ds in DATASETS:
            if stopping.is_set() or late():
                return
            cmd = [sys.executable, args.runner, "--dataset", ds, "--data-root", f"{args.data_root}/{ds}",
                   "--group", group, "--protocol", args.protocol, "--subsample", str(sub),
                   "--artifacts", args.artifacts, "--results", args.results, "--shard", f"{gpu}/{n}"]
            if args.deadline is not None:
                cmd += ["--deadline", f"{args.deadline:.0f}"]
            with open(logs / f"gpu{gpu}.log", "a") as log:
                procs[gpu] = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
                code = procs[gpu].wait()
            if code not in (0, 3) and not stopping.is_set():
                failed.append(f"GPU {gpu}, {group}, {ds} (exit code {code})")

    def progress():
        done = len(list(Path(args.results).glob("*/*/*_meta.json")))
        print(time.strftime("%H:%M"), "finished video runs:", done, flush=True)
        for g in range(n):
            f = logs / f"gpu{g}.log"
            lines = [ln for ln in f.read_text(errors="replace").splitlines() if ln.startswith(("[", "==="))] if f.exists() else []
            print(f"   GPU {g}: {lines[-1][:150] if lines else 'loading the models'}", flush=True)

    try:
        for group, sub in (("main", 1), ("ablation_core", args.ablation_subsample)):
            if late():
                break
            threads = [threading.Thread(target=worker, args=(g, group, sub), daemon=True) for g in range(n)]
            for t in threads:
                t.start()
            shown = time.time()
            while any(t.is_alive() for t in threads):
                time.sleep(0.5)
                if time.time() - shown > args.report_every:
                    shown = time.time()
                    progress()
            if failed:
                break
    except KeyboardInterrupt:
        stopping.set()
        for p in procs.values():
            p.terminate()
        raise
    progress()
    if late():
        print("time is up: run the notebook again to continue")
    for f in failed:
        print("FAILED:", f)
        gpu = f.split(",")[0].split()[1]
        print("\n".join((logs / f"gpu{gpu}.log").read_text(errors="replace").splitlines()[-25:]))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
