"""Published trackers: which memory entries may be released, vot-toolkit helpers, result files, report."""
import json
import random
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from target_locker import external as ex  # noqa: E402
from target_locker.report import comparable, display  # noqa: E402
from target_locker.runner import load_result  # noqa: E402


class Num:                                             # stands in for a one-value tensor
    def __init__(self, v): self.v = v
    def detach(self): return self
    float = cpu = detach
    def item(self): return self.v


def samurai_reads(outs, t):
    """The frames SAMURAI reads at frame t (published code): memory features, object pointers."""
    valid = []
    for i in range(t - 1, 1, -1):
        o = outs[i]
        if o["best_iou_score"].item() > 0.5 and o["object_score_logits"].item() > 0 and \
                (o["kf_score"] is None or o["kf_score"].item() > 0):
            valid.insert(0, i)
        if len(valid) >= 15:
            break
    if t - 1 not in valid:
        valid.append(t - 1)
    mem = [valid[k] for k in range(-6, 0) if k >= -len(valid)]
    return [(i, outs[i]["maskmem_features"]) for i in mem if i > 0], [outs[i]["obj_ptr"] for i in range(max(1, t - 15), t)]


def dam4sam_reads(outs, t, r=5):
    def ok(i): return i in outs and outs[i]["n_pixels_pos"] >= 1
    mem, i = [], t - 1
    while i > 0 and not ok(i): i -= 1
    if i > 0: mem.append(i)
    while i > 0 and len(mem) < 6:
        i = (i - 1) // r * r
        while i > 0 and not ok(i): i -= r
        if i > 0: mem.append(i)
    return [(i, outs[i]["maskmem_features"]) for i in mem], [outs[i]["obj_ptr"] for i in range(max(1, t - 15), t) if ok(i)]


class TestRelease(unittest.TestCase):
    def check(self, new, reads, release, seed):
        rng = random.Random(seed)
        full, slices = {}, {}
        state = {"output_dict": {"non_cond_frame_outputs": {}}, "output_dict_per_obj": {0: {"non_cond_frame_outputs": slices}}}
        kept, seen, largest = state["output_dict"]["non_cond_frame_outputs"], True, 0
        for t in range(1, 700):
            if t > 1:
                self.assertEqual(reads(kept, t), reads(full, t), f"frame {t}")
            if rng.random() < 0.02:                    # long absences
                seen = not seen
            full[t] = new(rng, t, seen)
            kept[t], slices[t] = dict(full[t]), 1
            if t % ex.RELEASE_EVERY == 0:
                release(state, t)
                largest = max(largest, sum("maskmem_features" in o for o in kept.values()))
        self.assertLess(largest, 80)
        self.assertLess(len(slices), 120)

    def test_samurai_reads_the_same_memory(self):
        def new(rng, t, seen):
            good = seen and rng.random() < 0.8
            return {"maskmem_features": f"m{t}", "obj_ptr": f"p{t}", "best_iou_score": Num(0.9 if good else 0.2),
                    "object_score_logits": Num(3.0 if seen else -3.0),
                    "kf_score": None if rng.random() < 0.2 else Num(rng.choice([0.0, 0.7]))}
        for seed in range(8):
            self.check(new, samurai_reads, ex.release_samurai, seed)

    def test_dam4sam_reads_the_same_memory(self):
        def new(rng, t, seen):
            return {"maskmem_features": f"m{t}", "obj_ptr": f"p{t}", "n_pixels_pos": int(seen and rng.random() < 0.9)}
        for seed in range(8):
            self.check(new, dam4sam_reads, lambda s, t: ex.release_dam4sam(s, t, 5), seed)


class TestHelpers(unittest.TestCase):
    def test_vot_helpers(self):                        # values from vot-toolkit 0.7.1
        m = np.zeros((20, 30), int)
        m[2:9, 4:15] = 1
        self.assertEqual(ex.Mask(m).convert(None), (4, 2, 10, 6))
        self.assertEqual(ex.Mask(m * 0).convert(None), (0, 0, 0, 0))
        self.assertAlmostEqual(ex.calculate_overlaps([(7, 27, 9, 10)], [(7, 12, 9, 25)])[0], 0.4)
        self.assertEqual(ex.calculate_overlaps([(0, 0, 0, 1)], [(0, 0, 18, 20)]), [0.0])


class FakeSeq:
    name, category = "box-1", "box"
    gt = np.array([[5, 5, 10, 10]] * 6, float)
    frames = types.SimpleNamespace(read=lambda i: np.full((40, 50, 3), i, np.uint8))

    def __len__(self): return 6


class FakeTracker:
    box_extra = 1
    broken = False

    def run(self, reader, n, box):
        self.frames = ex.Frames(reader, n)
        for i in range(n):
            assert self.frames.rgb(i)[0, 0, 0] == i
            if self.broken and i == 3:
                raise ValueError("no memory")
            m = np.full((40, 50), -5.0, np.float32)
            if i != 4:
                m[8:18, 10 + i:30 + i] = 5.0
            yield m


class TestResults(unittest.TestCase):
    def test_files_resume_and_failures(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("needs PyTorch")

        class Ds:
            names = ["box-1"]
            def __len__(self): return 1
            def load(self, _): return FakeSeq()
        with tempfile.TemporaryDirectory() as tmp:
            out, trk = Path(tmp) / "external_samurai_t", FakeTracker()
            trk.broken = True
            self.assertEqual(ex.run_dataset(trk, Ds(), out, {}, log=lambda *_: None), (0, ["box-1"]))
            self.assertFalse((out / "box-1_meta.json").exists())
            self.assertIn("no memory", (out / "box-1_error.txt").read_text())
            trk.broken = False
            self.assertEqual(ex.run_dataset(trk, Ds(), out, {"commit": "c"}, deadline=1, log=lambda *_: None), (0, []))
            self.assertEqual(ex.run_dataset(trk, Ds(), out, {"commit": "c"}, log=lambda *_: None), (1, []))
            self.assertEqual(ex.run_dataset(trk, Ds(), out, {"commit": "c"}, log=lambda *_: None), (0, []))
            self.assertFalse((out / "box-1_error.txt").exists())
            r = load_result(out, "box-1")
            np.testing.assert_allclose(r["boxes"][0], [5, 5, 10, 10])
            np.testing.assert_allclose(r["boxes"][2], [12, 8, 20, 10])
            self.assertTrue(np.isnan(r["boxes"][4]).all())         # empty mask = target not found
            self.assertEqual(r["conf"][4], 0)
            self.assertAlmostEqual(r["conf"][2], 1 / (1 + np.exp(-5)), places=4)
            self.assertEqual(json.loads((out / "box-1_meta.json").read_text())["frames"], 6)


class TestReportOrder(unittest.TestCase):
    def test_unfinished_trackers_do_not_shrink_the_tables(self):
        ev = {"target_locker": {"a": 1, "b": 1}, "sam2_only": {"a": 1, "b": 1}, "external_dam4sam_t": {"a": 1, "b": 1},
              "external_samurai_t": {"a": 1}, "abl__full": {"a": 1}}
        self.assertEqual(comparable(ev), (["sam2_only", "external_dam4sam_t", "target_locker"], ["external_samurai_t"]))
        self.assertEqual(display("external_samurai_t"), "SAMURAI-T")


class TestDam4SamSegmenter(unittest.TestCase):
    """The adapter between DAM4SAM's published tracker and Target Locker (the network itself is not needed)."""

    def test_box_masks_and_stop(self):
        import types
        import torch
        from target_locker.backends import Timer
        seg = object.__new__(ex.Dam4SamSegmenter)
        calls = []

        def initialize(img, mask, bbox):
            calls.append((img.size, mask, bbox))
            seg.logits = torch.full((1, 1, 40, 60), -9.0)
            seg.logits[0, 0, 5:15, 10:30] = 9.0

        def track(img):
            seg.trk.frame_index += 1
            seg.logits = torch.full((1, 1, 40, 60), -9.0)
        seg.trk = types.SimpleNamespace(initialize=initialize, track=track, frame_index=0, inference_state={"a": 1})
        seg.timer, seg.device, seg.logits = Timer(), "cpu", None
        frame = np.zeros((40, 60, 3), np.uint8)
        mask, q = seg.start(frame, bbox=(10, 5, 30, 15))
        self.assertEqual(calls, [((60, 40), None, [10.0, 5.0, 20.0, 10.0])])
        self.assertEqual((mask.shape, int(mask.sum())), ((40, 60), 200))
        self.assertGreater(q, 0.99)
        mask, q = seg.track(frame)
        self.assertEqual((int(mask.sum()), q), (0, 0.0))
        self.assertRaises(ValueError, seg.start, frame, None, (3, 3))
        seg.stop()
        self.assertEqual(seg.trk.inference_state, {})


if __name__ == "__main__":
    unittest.main()
