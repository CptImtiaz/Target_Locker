"""Session-splitting helpers: shards, subsample, deadline resume, launcher, status."""
import json
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from target_locker import data
from target_locker.config import Config
from target_locker.experiments import load_experiments, make_tracker_factory
from target_locker.runner import run_dataset
from tests.fakes import FakeDetector, FakeEmbedder, FakeSegmenter, World, write_world_sequence

REPO = Path(__file__).resolve().parents[1]


class TestSplitting(unittest.TestCase):
    def test_shards_partition_the_list(self):
        names = [f"cat-{i}" for i in range(1, 12)]
        parts = [data.shard(names, f"{i}/3") for i in range(3)]
        self.assertEqual(sorted(sum(parts, [])), sorted(names))
        self.assertTrue(all(not set(a) & set(b) for a in parts for b in parts if a is not b))
        self.assertEqual(data.shard(names, None), names)
        with self.assertRaises(ValueError):
            data.shard(names, "3/3")

    def test_subsample_then_shard_is_stable(self):
        names = [f"cat-{i}" for i in range(1, 21)]
        self.assertEqual(data.subsample(names, 2), names[::2])
        self.assertEqual(data.subsample(names, 0), names)
        both = data.shard(data.subsample(names, 2), "0/2") + data.shard(data.subsample(names, 2), "1/2")
        self.assertEqual(sorted(both), sorted(names[::2]))

    def test_mini_protocol_keeps_every_uav20l_video(self):
        uav = ["bird1", "car1", "car16", "group1", "group2", "person14", "uav1"]
        self.assertEqual(data.mini_protocol(uav), uav)
        self.assertEqual(data.mini_protocol(["cat-10", "cat-2", "dog-3", "dog-1"]), ["cat-2", "dog-1"])

    def test_ablation_core_is_a_subset_of_ablation(self):
        exp = load_experiments()
        self.assertIn("full", exp["ablation_core"])
        self.assertTrue(set(exp["ablation_core"]) <= set(exp["ablation"]))


class TestDeadlineResume(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        for k in range(4):
            write_world_sequence(World(n=30, seed=k, sid=k + 1), cls.tmp / "data", f"box-{k + 1}")
        cls.ds = data.folder_dataset(cls.tmp / "data", "synthetic")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_deadline_stops_then_next_session_resumes(self):
        cfg = Config().apply({"runtime": {"device": "cpu"}, "search": {"use_reacquisition": False}})
        factory = make_tracker_factory(cfg, FakeSegmenter(None), FakeEmbedder(), FakeDetector(None))
        out = self.tmp / "runs" / "sam2_only"
        r = run_dataset(factory, self.ds, out, cfg, log=lambda *_: None, deadline=time.time() - 1)
        self.assertTrue(r["stopped_at_deadline"])
        self.assertEqual(len(list(out.glob("*_meta.json"))), 0)
        r = run_dataset(factory, self.ds.subset(self.ds.names[:2]), out, cfg, log=lambda *_: None)
        self.assertEqual(len(list(out.glob("*_meta.json"))), 2)
        r = run_dataset(factory, self.ds, out, cfg, log=lambda *_: None, deadline=time.time() + 3600)
        self.assertFalse(r["stopped_at_deadline"])
        self.assertEqual(r["done"], 4)        # 2 skipped as finished + 2 new
        self.assertEqual(len(list(out.glob("*_meta.json"))), 4)


class TestLauncherAndStatus(unittest.TestCase):
    def test_parallel_gives_each_shard_its_gpu_and_slice(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            probe = tmp / "probe.py"
            probe.write_text("import os, sys\nprint('GPU', os.environ['CUDA_VISIBLE_DEVICES'], 'ARGS', sys.argv[1:])\n"
                             "sys.exit(3 if sys.argv[-1] == '1/2' else 0)\n")
            r = subprocess.run([sys.executable, str(REPO / "scripts" / "parallel.py"), "--gpus", "2",
                                "--log-dir", str(tmp / "logs"), "--", sys.executable, str(probe), "--x"],
                               capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 3, r.stdout + r.stderr)   # deadline code passes through
            for i in range(2):
                log = (tmp / "logs" / f"shard_{i}.log").read_text()
                self.assertIn(f"GPU {i}", log)
                self.assertIn(f"'--shard', '{i}/2'", log)
            h = subprocess.run([sys.executable, str(REPO / "scripts" / "parallel.py"), "--help"],
                               capture_output=True, text=True)
            self.assertEqual(h.returncode, 0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_status_counts_finished_videos(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            root = tmp / "data" / "lasot"
            for k in range(2):
                write_world_sequence(World(n=10, seed=k, sid=k + 1), root / "box", f"box-{k + 1}")
            (root / "testing_set.txt").write_text("box-1\nbox-2\n")      # no download
            run = tmp / "work" / "results" / "runs" / "lasot" / "target_locker"
            run.mkdir(parents=True)
            (run / "box-1_meta.json").write_text("{}")
            r = subprocess.run([sys.executable, str(REPO / "scripts" / "status.py"), "--work", str(tmp / "work"),
                                "--data-root", str(tmp / "data"), "--protocol", "full"],
                               capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stderr)
            st = json.loads((tmp / "work" / "status.json").read_text())
            self.assertFalse(st["all_done"])
            self.assertFalse(st["training"]["identity_head"])
            if "lasot/target_locker" in st["runs"]:            # LaSOT layout recognised
                self.assertTrue(st["runs"]["lasot/target_locker"].startswith("1/"))
            self.assertTrue(any("uav20l" in s for s in st["left"]))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
