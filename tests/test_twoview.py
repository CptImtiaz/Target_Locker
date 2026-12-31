"""Two-view tracker with stand-ins for the networks."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from target_locker.config import Config  # noqa: E402
from target_locker.twoview import TwoViewLocker, Window  # noqa: E402

H, W = 360, 640
BACKGROUND = np.repeat(np.repeat(np.random.default_rng(0).integers(60, 150, (H // 8, W // 8, 3), np.uint8), 8, 0), 8, 1)


def frame(target, distractor=None):
    """Target is red, distractor is blue."""
    f = BACKGROUND.copy()
    for box, colour in ((target, (0, 0, 255)), (distractor, (255, 0, 0))):
        if box:
            x, y, s = box
            f[y:y + s, x:x + s] = colour
    return f


class Seg:
    """Segments the red pixels; ``blind``: sees nothing; ``fooled``: follows the blue object."""

    def __init__(self, top=True):
        self.blind = self.fooled = False
        self.shapes, self.other = set(), Seg(False) if top else None

    def second(self):
        return self.other

    def track(self, f):
        self.shapes.add(f.shape)
        m = (f[..., 0] > 200) & (f[..., 2] < 60) if self.fooled else (f[..., 2] > 200) & (f[..., 0] < 60)
        return (np.zeros(f.shape[:2], bool) if self.blind else m), 0.9

    def start(self, f, bbox=None, point=None):
        self.box = bbox
        return self.track(f)

    def stop(self):
        pass


class Emb:
    def image(self, crops):
        return np.array([[1.0, 0.0] if c[..., 2].mean() > c[..., 0].mean() else [0.0, 1.0] for c in crops], np.float32)

    def __getattr__(self, name):
        raise AttributeError(name)


class Det:
    boxes = []

    def detect(self, f, prompt):
        return [] if f.shape[:2] != (H, W) else self.boxes


def make(**kw):
    cfg = Config().apply({"views.enabled": True, "local.loss_threshold": 0.5, "local.trust_threshold": 0.8, **kw})
    seg, det = Seg(), Det()
    t = TwoViewLocker(cfg, seg, Emb(), det, 30.0)
    # identity: 1 for a red box, 0 otherwise
    t.identity.score = lambda f, boxes: (lambda s: (s, np.stack([s, 1 - s], 1).astype(np.float32)))(
        np.array([float(f[int((b[1] + b[3]) / 2), int((b[0] + b[2]) / 2), 2] > 200) for b in boxes]))
    t.identity.initialize = lambda *a: "object"
    return t, seg, det


class TestWindow(unittest.TestCase):
    def test_boxes_survive_the_way_into_the_window_and_back(self):
        win = Window((H, W), Config().views)
        for box in ((0, 0, 20, 20), (600, 330, 640, 360), (300, 100, 330, 140)):
            win.start(box)
            image = win.crop(frame((300, 100, 20)))
            self.assertEqual(image.shape[1::-1], win.out)
            np.testing.assert_allclose(win.to_frame(win.to_window(box)), box, atol=1e-6)
            self.assertTrue(0 <= win.x <= W - image.shape[1] and 0 <= win.y <= H - image.shape[0])

    def test_window_keeps_its_image_size_when_the_target_grows(self):
        win = Window((H, W), Config().views)
        win.start((300, 100, 320, 120))
        out, size = win.out, win.size
        win.follow((300, 100, 360, 160))
        self.assertGreater(win.size, size)
        self.assertEqual(win.crop(frame((300, 100, 60))).shape[1::-1], out)


class TestTwoViews(unittest.TestCase):
    def run_path(self, t, path, **kw):
        t.initialize(frame(path[0], **kw), bbox=(path[0][0], path[0][1], path[0][0] + path[0][2], path[0][1] + path[0][2]))
        return [t.step(frame(p, **kw)) for p in path[1:]]

    def test_window_follows_the_target_and_the_box_is_right(self):
        t, seg, _ = make()
        path = [(20 + 8 * i, 30 + 3 * i, 20) for i in range(60)]
        for r, (x, y, s) in zip(self.run_path(t, path), path[1:]):
            np.testing.assert_allclose(r.bbox, (x, y, x + s, y + s), atol=1.5)
        self.assertEqual(len(seg.second().shapes), 1)
        self.assertEqual(t.stats["agree"], 59)

    def test_unscaled_frames_are_used_and_boxes_are_in_the_scaled_frame(self):
        t, seg, _ = make()
        big = lambda f: np.repeat(np.repeat(f, 2, 0), 2, 1)
        t.native = big(frame((100, 100, 20)))
        t.initialize(frame((100, 100, 20)), bbox=(100, 100, 120, 120))
        t.native = big(frame((104, 100, 20)))
        r = t.step(frame((104, 100, 20)))
        self.assertEqual(seg.shapes, {(2 * H, 2 * W, 3)})
        np.testing.assert_allclose(r.bbox, (104, 100, 124, 120), atol=1)

    def test_identity_decides_when_the_views_disagree(self):
        for wrong in ("full", "zoom"):
            t, seg, _ = make()
            t.initialize(frame((300, 150, 20), (340, 150, 20)), bbox=(300, 150, 320, 170))
            (seg if wrong == "full" else seg.second()).fooled = True
            out = [t.step(frame((300, 150, 20), (340, 150, 20))) for _ in range(8)]
            for r in out:
                np.testing.assert_allclose(r.bbox, (300, 150, 320, 170), atol=1.5)

    def test_whole_frame_view_brings_the_window_to_a_far_target(self):
        t, seg, _ = make()
        t.initialize(frame((30, 30, 20)), bbox=(30, 30, 50, 50))
        out = [t.step(frame((560, 300, 20))) for _ in range(4)]
        np.testing.assert_allclose(out[-1].bbox, (560, 300, 580, 320), atol=1.5)
        self.assertGreater(t.stats["agree"], 0)

    def test_target_gone_no_box_and_the_detector_moves_the_window_but_locks_nothing_itself(self):
        t, seg, det = make()
        t.initialize(frame((30, 30, 20)), bbox=(30, 30, 50, 50))
        out = [t.step(frame(None)) for _ in range(12)]
        self.assertTrue(all(r.bbox is None and r.confidence == 0 for r in out))
        self.assertEqual(out[-1].state, "SEARCHING")
        seg.blind, moved = True, []                              # the whole-frame view misses the return
        t._search = lambda f: ({}, (560, 300, 580, 320))
        out = [t.step(frame((560, 300, 20))) for _ in range(4)]
        self.assertIsNone(out[0].bbox)
        np.testing.assert_allclose(out[-1].bbox, (560, 300, 580, 320), atol=1.5)
        self.assertEqual(t.state, "LOCKED")
        self.assertEqual(sum(r.state == "REACQUIRED" for r in out), 1)

    def test_a_clearly_different_object_is_hidden_when_only_one_view_shows_it(self):
        t, seg, _ = make()
        t.initialize(frame((30, 30, 20)), bbox=(30, 30, 50, 50))
        seg.fooled = True
        out = [t.step(frame(None, (500, 300, 20))) for _ in range(3)]
        self.assertTrue(all(r.bbox is None for r in out))

    def test_large_target_uses_the_whole_frame_only_and_gets_a_window_when_it_shrinks(self):
        t, seg, _ = make()
        t.initialize(frame((200, 60, 200)), bbox=(200, 60, 400, 260))
        self.assertIsNone(t.zoom)
        r = t.step(frame((210, 60, 200)))
        np.testing.assert_allclose(r.bbox, (210, 60, 410, 260), atol=1)
        for _ in range(12):
            r = t.step(frame((210, 60, 20)))
        self.assertIsNotNone(t.zoom)
        np.testing.assert_allclose(r.bbox, (210, 60, 230, 80), atol=1.5)

    def test_drift_repair_restarts_the_wrong_view_on_the_target(self):
        for wrong in ("full", "zoom"):
            for repair in (0, 5):
                t, seg, _ = make(**{"views.repair_after": repair})
                t.initialize(frame((300, 150, 20), (340, 150, 20)), bbox=(300, 150, 320, 170))
                bad = seg if wrong == "full" else seg.second()
                bad.fooled, first = True, bad.box
                start = bad.start

                def restart(f, bbox=None, point=None):
                    bad.fooled = False
                    return start(f, bbox=bbox)
                bad.start = restart
                for _ in range(20):
                    r = t.step(frame((300, 150, 20), (340, 150, 20)))
                np.testing.assert_allclose(r.bbox, (300, 150, 320, 170), atol=1.5)
                self.assertEqual((t.stats["repairs"], bad.fooled), (1, False) if repair else (0, True))

    def test_motion_decides_between_two_objects_that_look_the_same(self):
        for weight, expected in ((0.0, False), (0.2, True)):
            t, seg, _ = make(**{"views.motion": weight})
            path = [(100 + 4 * i, 150, 20) for i in range(40)]
            t.initialize(frame(path[0]), bbox=(100, 150, 120, 170))
            for p in path[1:30]:
                t.step(frame(p))
            t._score = lambda f, boxes: [(0.9, (0.9, np.zeros(2, np.float32), None)) for _ in boxes]
            seg.second().fooled, t.lead = True, "zoom"          # the window's view jumps to a twin
            for p in path[30:36]:
                r = t.step(frame(p, (p[0] + 50, 150, 20)))
            self.assertEqual(abs(r.bbox[0] - p[0]) < 3, expected)

    def test_easy_frames_skip_the_whole_frame_view_and_trouble_brings_it_back(self):
        t, seg, _ = make(**{"views.full_every": 3})
        path = [(100 + 2 * i, 150, 20) for i in range(60)]
        out = self.run_path(t, path)
        self.assertGreater(t.stats["full_skipped"], 25)
        for r, p in zip(out, path[1:]):
            np.testing.assert_allclose(r.bbox, (p[0], 150, p[0] + 20, 170), atol=1.5)
        before = t.stats["full_skipped"]
        out = [t.step(frame((560, 300, 20))) for _ in range(5)]
        self.assertEqual(t.stats["full_skipped"], before)
        np.testing.assert_allclose(out[-1].bbox, (560, 300, 580, 320), atol=1.5)

    def test_view_head_is_used_with_its_own_thresholds(self):
        import tempfile
        from target_locker.viewhead import ViewHead
        with tempfile.TemporaryDirectory() as tmp:
            head = ViewHead(2, 4)
            head.low, head.trust = 0.3, 0.7
            head.save(f"{tmp}/h.pt")
            cfg = Config().apply({"views.enabled": True, "views.head": f"{tmp}/h.pt", "runtime.device": "cpu"})
            emb = Emb()
            emb.embed = emb.image
            t = TwoViewLocker(cfg, Seg(), emb, Det(), 30.0)
        t.identity.initialize = lambda f, b, *a: setattr(t.identity, "anchor", np.array([1.0, 0.0], np.float32)) or "object"
        t.initialize(frame((300, 150, 20), (340, 150, 20)), bbox=(300, 150, 320, 170))
        self.assertAlmostEqual(t._identity_at(0), 0.3)
        good, bad = t._score(frame((300, 150, 20), (340, 150, 20)), [(300, 150, 320, 170), (340, 150, 360, 170)])
        self.assertGreater(good[0], 0.95)
        self.assertLess(bad[0], 0.3)
        for _ in range(9):
            r = t.step(frame((300, 150, 20), (340, 150, 20)))
        self.assertEqual(r.state, "LOCKED")


class BoxHeadTest(unittest.TestCase):
    """The box head as an untrained network: it copies half of the difference seen in frame 0."""

    def run_it(self, hide=0.0, **kw):
        import tempfile
        import torch
        from target_locker.boxhead import BoxHead
        with tempfile.TemporaryDirectory() as d:
            head = BoxHead()
            head.hide_below = hide
            head.save(f"{d}/b.pt")
            t, _, _ = make(**{"views.box_head": f"{d}/b.pt", "views.hide_absent": True, "runtime.device": "cpu", **kw})
        maps = [torch.zeros(1, c, s, s) for c, s in ((32, 256), (64, 128), (256, 64))]
        for seg in (t.seg, t.seg.second()):
            seg.features = lambda: (maps, torch.zeros(1, 1, H, W))
        t.native = frame((100, 100, 40))
        t.initialize(frame((100, 100, 40)), bbox=(92, 92, 148, 148))          # looser than the 40-pixel object
        t.native = frame((104, 100, 40))
        return t, t.step(frame((104, 100, 40)))

    def test_reported_box_becomes_looser(self):
        for kw in ({"views.window": 5.0}, {"views.max_window": 0.0}):         # with and without the second view
            t, r = self.run_it(**kw)
            self.assertEqual(t.zoom is None, "views.max_window" in kw)
            half = 40 * np.sqrt(56 / 40) / 2
            np.testing.assert_allclose(r.bbox, (124 - half, 120 - half, 124 + half, 120 + half), atol=1.0)
            self.assertLess(t.last_seen[0][2] - t.last_seen[0][0], 43)          # the tracking itself is unchanged

    def test_hides_a_target_that_is_gone(self):
        t, r = self.run_it(hide=1.1)                                            # above every probability
        self.assertIsNone(r.bbox)
        self.assertEqual(t.stats["gone"], 1)


if __name__ == "__main__":
    unittest.main()
