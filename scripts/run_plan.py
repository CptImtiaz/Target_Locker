"""SAM 2.1-T and Target Locker, then SAMURAI-T and DAM4SAM-T, then the core ablations, on all GPUs of this machine.

    python scripts/run_plan.py --artifacts A --results R --data-root D --log-dir L --deadline 1798600861

Each GPU takes its own share of the videos (--shard i/N) through all datasets of a group. The next group starts
only when every GPU has finished the one before; the ablations reuse the target_locker results.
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
sys.path.insert(0, str(REPO))

from target_locker.data import DRONE_SETS  # noqa: E402
from target_locker.experiments import by_tracker, load_experiments  # noqa: E402
from target_locker.runner import drop_outdated  # noqa: E402

DATASETS = tuple(DRONE_SETS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--data-root", required=True, help="folder with uav20l/, visdrone/, dtb70/")
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--gpus", type=int, default=None, help="default: all visible GPUs")
    ap.add_argument("--protocol", default="mini")
    ap.add_argument("--ablation-subsample", type=int, default=2)
    ap.add_argument("--deadline", type=float, default=None, help="UNIX time after which no new video starts")
    ap.add_argument("--report-every", type=float, default=300, help="seconds between progress lines")
    ap.add_argument("--runner", default=str(REPO / "scripts" / "run_experiments.py"), help=argparse.SUPPRESS)
    ap.add_argument("--external-runner", default=str(REPO / "scripts" / "run_external.py"), help=argparse.SUPPRESS)
    args = ap.parse_args()
    n = args.gpus
    if n is None:
        import torch
        n = max(1, torch.cuda.device_count())
    logs = Path(args.log_dir)
    logs.mkdir(parents=True, exist_ok=True)
    old = drop_outdated(args.results)
    if old:
        print(f"{old} results of an older Target Locker version will be run again", flush=True)
    procs, failed, stopping = {}, [], threading.Event()

    def late():
        return args.deadline is not None and time.time() > args.deadline

    def worker(gpu, group, sub, names):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
        for ds in DATASETS:
            if stopping.is_set() or late():
                return
            external = group.startswith("external_")
            cmd = [sys.executable, args.external_runner if external else args.runner, "--dataset", ds,
                   "--data-root", f"{args.data_root}/{ds}", "--protocol", args.protocol, "--subsample", str(sub),
                   "--results", args.results, "--shard", f"{gpu}/{n}"]
            cmd += ["--tracker", group[len("external_"):]] if external else ["--group", group, "--artifacts", args.artifacts]
            if args.deadline is not None:
                cmd += ["--deadline", f"{args.deadline:.0f}"]
            if names:
                cmd += ["--variants", *names]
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
        exp = load_experiments()
        steps = [("main", 1, names) for names in by_tracker("main", exp).values()]
        steps += [(f"external_{t}", 1, None) for t in exp["external"]]
        steps += [("ablation_core", args.ablation_subsample, names) for names in by_tracker("ablation_core", exp).values()]
        if not late():                                 # once, before both GPUs need the published code
            subprocess.run([sys.executable, args.external_runner, "--download"])
        for group, sub, names in steps:
            if late():
                break
            threads = [threading.Thread(target=worker, args=(g, group, sub, names), daemon=True) for g in range(n)]
            for t in threads:
                t.start()
            shown = time.time()
            while any(t.is_alive() for t in threads):
                time.sleep(0.5)
                if time.time() - shown > args.report_every:
                    shown = time.time()
                    progress()
            if failed and group == "main":             # a failed published tracker does not stop the ablations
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
