"""Run one command on several GPUs: shard i gets CUDA_VISIBLE_DEVICES=i and '--shard i/N'.

    python scripts/parallel.py --gpus 2 --log-dir logs/main -- \
        python scripts/run_experiments.py --dataset lasot --data-root data/lasot --group main --hours 10

Each shard writes its own log; the launcher waits for all and exits non-zero if any failed.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    argv = sys.argv[1:]
    if "--" not in argv and any(a in ("-h", "--help") for a in argv):
        print(__doc__)
        return 0
    if "--" not in argv:
        sys.exit("usage: parallel.py [--gpus N] [--log-dir DIR] -- command ...")
    cut = argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", type=int, default=None, help="default: all visible GPUs")
    ap.add_argument("--log-dir", default="logs")
    args = ap.parse_args(argv[:cut])
    cmd = argv[cut + 1:]
    n = args.gpus
    if n is None:
        try:
            import torch
            n = max(1, torch.cuda.device_count())
        except Exception:
            n = 1
    logs = Path(args.log_dir)
    logs.mkdir(parents=True, exist_ok=True)
    procs = []
    for i in range(n):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i), PYTHONUNBUFFERED="1")
        log = open(logs / f"shard_{i}.log", "a")
        full = cmd + ["--shard", f"{i}/{n}"]
        print(f"[shard {i}/{n}] GPU {i}: {' '.join(full)}  (log: {logs / f'shard_{i}.log'})", flush=True)
        procs.append((subprocess.Popen(full, env=env, stdout=log, stderr=subprocess.STDOUT), log, i))
    while any(p.poll() is None for p, _, _ in procs):
        time.sleep(60)
        for _, _, i in procs:
            try:
                tail = (logs / f"shard_{i}.log").read_text().strip().splitlines()[-1:]
                if tail:
                    print(f"[shard {i}] {tail[0][:160]}", flush=True)
            except OSError:
                pass
    codes = [p.returncode for p, log, _ in procs]
    for _, log, _ in procs:
        log.close()
    print("exit codes:", codes)
    bad = [c for c in codes if c not in (0, 3)]          # 3 = stopped at deadline (resumable)
    sys.exit(bad[0] if bad else max(codes))


if __name__ == "__main__":
    main()
