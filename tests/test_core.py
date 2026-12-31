"""Unit tests: config, geometry, camera, memory, fusion, tracker state machine and ablation switches."""
import unittest

import numpy as np

from target_locker.camera import CameraMotion
from target_locker.config import Config, load_config
from target_locker.distractor import DistractorMemory
from target_locker.experiments import load_experiments
from target_locker.geometry import iou_xyxy, validate, geometry
from target_locker.memory import ConstantVelocityKalman, ObjectMemory
from target_locker.policy import Candidate, RecoveryGate
from target_locker.tracker import TargetLocker
from tests.fakes import FakeDetector, FakeEmbedder, FakeSegmenter, World, run_world

STRICT = {"local": {"loss_threshold": 0.9, "trust_threshold": 0.95}, "decision": {"min_appearance": 0.9}}


class TestConfig(unittest.TestCase):
    def test_overrides(self):
        cfg = Config().apply({"fusion": {"use_motion": False}, "decision.confirmations": 3})
        self.assertFalse(cfg.fusion.use_motion)
        self.assertEqual(cfg.decision.confirmations, 3)
        self.assertTrue(Config().fusion.use_motion)          # original untouched
        with self.assertRaises(KeyError):
            Config().apply({"fusion": {"no_such_key": 1}})

    def test_load_with_cli_overrides(self):
        cfg = load_config(None, ["search.top_k=5", "fusion.mode=learned"])
        self.assertEqual(cfg.search.top_k, 5)
        self.assertEqual(cfg.fusion.mode, "learned")

    def test_every_experiment_variant_is_a_valid_config(self):
        exp = load_experiments(artifacts="/tmp/art")
        for group in ("main", "ablation"):
            for name, ov in exp[group].items():
                Config().apply(ov or {})                     # raises on unknown keys
        for key in exp["sensitivity"]["sweeps"]:
            Config().apply({key: exp["sensitivity"]["sweeps"][key][0]})
        self.assertIn("target_locker", exp["main"])
        self.assertGreaterEqual(len(exp["ablation"]), 15)


class TestGeometry(unittest.TestCase):
    def test_iou(self):
        self.assertAlmostEqual(iou_xyxy((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertAlmostEqual(iou_xyxy((0, 0, 10, 10), (5, 0, 15, 10)), 1 / 3)
        self.assertEqual(iou_xyxy((0, 0, 1, 1), (5, 5, 6, 6)), 0.0)

    def test_shadow_rejected_reference_frozen(self):
        ref = np.zeros((200, 200), bool); ref[50:90, 50:70] = True
        shadow = ref.copy(); shadow[85:95, 20:160] = True         # long horizontal leak
        ok, reason = validate(shadow, geometry(ref))
        self.assertFalse(ok)
        self.assertIn(reason, ("axis_expansion", "elongated_mask", "low_mask_fill"))
        self.assertTrue(validate(ref, geometry(ref))[0])


class TestCameraAndMemory(unittest.TestCase):
    def test_phase_correlation_measures_pan(self):
        rng = np.random.default_rng(0)
        import cv2
        img = cv2.GaussianBlur((rng.random((360, 640, 3)) * 255).astype(np.uint8), (9, 9), 3)
        cam = CameraMotion()
        cam.update(img)
        cam.update(np.roll(img, 30, axis=1))                      # scene moves +30 px in x
        self.assertAlmostEqual(cam.last_shift[0], 30, delta=3)
        self.assertGreater(cam.shift_magnitude(img.shape), 0.03)
        cam2 = CameraMotion(); cam2.update(img); cam2.update(img)
        self.assertLess(abs(cam2.last_shift[0]), 1.0)             # static camera -> no shift

    def test_kalman_prediction(self):
        k = ConstantVelocityKalman(q=10, r=1)
        for t in range(10):
            k.update((100 + 20 * t, 50), t / 10)                   # 200 px/s in x
        mean, cov = k.predict(1.5)
        self.assertAlmostEqual(mean[0], 100 + 200 * 1.5, delta=10)
        _, cov2 = k.predict(3.0)
        self.assertGreater(cov2[0, 0], cov[0, 0])                 # uncertainty grows with time

    def test_camera_compensated_motion_cue(self):
        f = np.zeros((200, 400, 3), np.uint8)
        m = ObjectMemory(10)
        for t in range(5):                                         # static object, camera pans 10 px / frame
            m.observe(f, t, (100 + 10 * t, 50, 120 + 10 * t, 70), None, 0.99, cam_offset=(10 * t, 0))
        cue_here, _, pred = m.motion((150, 50, 170, 70), 5, cam_offset=(50, 0))
        cue_far, _, _ = m.motion((300, 50, 320, 70), 5, cam_offset=(50, 0))
        self.assertGreater(cue_here, cue_far)
        self.assertAlmostEqual(pred[0], 160, delta=3)

    def test_untrusted_frames_do_not_update(self):
        f = np.zeros((100, 100, 3), np.uint8)
        m = ObjectMemory(30)
        self.assertTrue(m.observe(f, 0, (10, 10, 20, 20), None, force=True))
        self.assertFalse(m.observe(f, 1, (10, 10, 20, 20), None, 0.5, trust_threshold=0.82))
        self.assertEqual(len(m.positions), 1)


class TestPolicy(unittest.TestCase):
    def test_gate_needs_k_consistent_wins(self):
        g = RecoveryGate(confirmations=2)
        a = Candidate((10, 10, 30, 30), 0.9, 0.9)
        self.assertIsNone(g.consider(a))
        self.assertIs(g.consider(Candidate((12, 10, 32, 30), 0.9, 0.9)).bbox, (12, 10, 32, 30))
        g.reset()
        g.consider(a)
        self.assertIsNone(g.consider(Candidate((200, 200, 220, 220), 0.9, 0.9)))   # jump resets the count
        self.assertIsNotNone(RecoveryGate(confirmations=1).consider(a))

    def test_distractor_memory(self):
        d = DistractorMemory(2)
        self.assertTrue((d.similarity(np.eye(3)) == -1).all())
        d.add(np.array([1.0, 0, 0]))
        self.assertAlmostEqual(d.similarity(np.array([[1.0, 0, 0]]))[0], 1.0)


class TestTracker(unittest.TestCase):
    def _run(self, overrides=None, **world_kw):
        w = World(**world_kw)
        seg, det = FakeSegmenter(w), FakeDetector(w)
        cfg = Config().apply(STRICT).apply(overrides or {})
        tl = TargetLocker(cfg, seg, FakeEmbedder(), det if cfg.search.use_reacquisition else None, fps=30)
        return w, tl, run_world(tl, w, seg, det)

    def test_occlusion_abstains_then_reacquires_true_target(self):
        w, tl, res = self._run()
        states = "".join(r.state[0] for r in res)
        self.assertIn("S", states[40:70])                         # searching while occluded
        self.assertTrue(all(r.bbox is None for r in res[41:70]))  # never locks the look-alike
        reacq = [r for r in res if r.state == "REACQUIRED"]
        self.assertEqual(len(reacq), 1)
        self.assertGreater(iou_xyxy(reacq[0].bbox, w.box("target", reacq[0].index)), 0.5)
        self.assertLessEqual(reacq[0].index, 74)                  # within 2 search rounds after reappearance
        self.assertGreater(iou_xyxy(res[-1].bbox, w.box("target", w.n - 1)), 0.5)
        self.assertGreaterEqual(tl.summary()["distractors"]["stored"], 1)   # look-alike mined as negative
        self.assertGreater(tl.summary()["decisions"].get("weak_appearance", 0), 0)

    def test_without_abstention_only_reinit_verification_stops_the_lookalike(self):
        _, full, _ = self._run()
        w, tl, res = self._run({"decision": {"use_abstention": False}})
        self.assertEqual(full.stats["rejected_reacquisitions"], 0)
        self.assertGreater(tl.stats["rejected_reacquisitions"], 0)   # look-alike reached SAM2 re-init
        # with the last safety layer also weakened, the look-alike is locked
        _, weak, res2 = self._run({"decision": {"use_abstention": False},
                                   "local": {"loss_threshold": 0.5, "trust_threshold": 0.95}})
        wrong = [r for r in res2 if r.state == "REACQUIRED" and iou_xyxy(r.bbox, w.box("lookalike", r.index)) > 0.5]
        self.assertTrue(wrong)

    def test_sam2_only_baseline_never_searches(self):
        _, tl, res = self._run({"local": {"use_verification": False, "use_geometry_validator": False},
                                "search": {"use_reacquisition": False}})
        self.assertNotIn("S", "".join(r.state[0] for r in res))
        self.assertEqual(tl.stats["identity_checks"], 0)

    def test_every_ablation_runs(self):
        exp = load_experiments(artifacts="/nonexistent")
        for name, ov in exp["ablation"].items():
            ov = {k: v for k, v in (ov or {}).items() if k != "paths"}
            if (ov.get("fusion") or {}).get("mode") == "learned":
                ov["fusion"] = dict(ov["fusion"], mode="heuristic")   # no trained model in unit tests
            _, tl, res = self._run(ov)
            self.assertEqual(len(res), 120, name)

    def test_appearance_only_and_camera_pan(self):
        _, tl, res = self._run({"fusion": {"mode": "appearance_only"}}, pan=2.0)
        self.assertEqual(len(res), 120)


class SwitchedSegmenter(FakeSegmenter):
    """FakeSegmenter whose tracked mask is replaced on chosen frames: 'odd' (thin bar), 'empty', 'lookalike'."""

    def __init__(self, world, change):
        super().__init__(world)
        self.change = change

    def track(self, frame):
        mask, q = super().track(frame)
        kind = self.change.get(self.i) if self.obj is not None else None
        if kind == "empty":
            mask = np.zeros_like(mask)
        elif kind == "lookalike":
            mask = self._mask("lookalike", self.i)
        elif kind in ("odd", "odd_background"):
            x1, y1, x2, y2 = map(int, self.world.box("target", self.i))
            mask = np.zeros_like(mask)
            if kind == "odd":
                mask[y1:y2, x1:x1 + 8] = True             # right object, very different shape
            else:
                mask[200:204, 10:200] = True              # background strip
        return mask, q


class TestLossNeedsTwoSigns(unittest.TestCase):
    def _run(self, change, overrides=None):
        w = World(occlude=None)
        seg, det = SwitchedSegmenter(w, change), FakeDetector(w)
        tl = TargetLocker(Config().apply(STRICT).apply(overrides or {}), seg, FakeEmbedder(), det, fps=30)
        return w, tl, run_world(tl, w, seg, det)

    def test_odd_shape_with_good_identity_keeps_the_track(self):
        _, tl, res = self._run({i: "odd" for i in range(21, 60)})
        self.assertGreater(tl.stats["geometry_rejections"], 0)
        self.assertEqual(tl.stats["loss_events"], 0)
        self.assertTrue(all(r.bbox is not None for r in res))

    def test_odd_shape_with_low_identity_is_a_loss_at_once(self):
        _, tl, res = self._run({i: "odd_background" for i in range(21, 60)})
        self.assertEqual(next(e["frame"] for e in tl.events if e["event"] == "lost"), 21)

    def test_short_empty_mask_is_not_a_loss_but_a_long_one_is(self):
        _, tl, res = self._run({21: "empty", 22: "empty"})
        self.assertEqual(tl.stats["loss_events"], 0)
        self.assertIsNone(res[21].bbox)
        self.assertIsNotNone(res[23].bbox)
        _, tl, _ = self._run({i: "empty" for i in range(21, 40)})
        self.assertEqual(next(e["frame"] for e in tl.events if e["event"] == "lost"), 23)

    def test_low_identity_alone_needs_repeated_checks(self):
        _, tl, _ = self._run({24: "lookalike"})
        self.assertEqual((tl.stats["identity_rejections"], tl.stats["loss_events"]), (1, 0))
        n = len(tl.memory.positions)
        _, tl, _ = self._run({i: "lookalike" for i in range(24, 60)}, {"memory": {"trusted_update_only": False}})
        lost = next(e["frame"] for e in tl.events if e["event"] == "lost")
        self.assertEqual(lost, 32)                                # checks at 24, 28, 32
        self.assertFalse([p for p in tl.memory.positions if 24 <= p[0] < 32])
        self.assertGreater(n, 0)

    def test_failed_reinit_without_identity_evidence_is_not_a_distractor(self):
        w = World()
        seg, det = FakeSegmenter(w), FakeDetector(w)
        tl = TargetLocker(Config().apply(STRICT), seg, FakeEmbedder(), det, fps=30)
        tl._valid_mask = lambda mask, prev, init, f=tl._valid_mask: f(mask, prev, init) and tl.state == "LOCKED"
        run_world(tl, w, seg, det)
        self.assertGreater(tl.stats["rejected_reacquisitions"], 0)
        self.assertEqual(tl.distractors.summary()["stored"], 0)


class TestSearch(unittest.TestCase):
    KEEP = {"search": {"keep_sam2": True, "resume_level": 0.0}}

    def _run(self, change, overrides, detector=True, occlude=None):
        w = World(occlude=occlude)
        seg, det = SwitchedSegmenter(w, change), FakeDetector(w)
        if not detector:
            det.detect = lambda frame, prompt: []
        tl = TargetLocker(Config().apply(STRICT).apply(overrides), seg, FakeEmbedder(), det, fps=30)
        return w, tl, run_world(tl, w, seg, det)

    def test_sam2_resumes_its_track_when_the_target_returns(self):
        w, tl, res = self._run({}, self.KEEP, detector=False, occlude=(40, 70))
        self.assertEqual((tl.stats["loss_events"], tl.stats["resumed_tracks"]), (1, 1))
        self.assertTrue(all(r.bbox is None for r in res[40:70]))
        self.assertIsNotNone(res[71].bbox)                      # second good frame in a row
        _, tl, res = self._run({}, {}, detector=False, occlude=(40, 70))
        self.assertTrue(all(r.bbox is None for r in res[70:]))  # without it nothing is found

    def test_sam2_on_another_object_does_not_resume(self):
        _, tl, res = self._run({i: "lookalike" for i in range(24, 120)}, self.KEEP, detector=False)
        self.assertEqual((tl.stats["loss_events"], tl.stats["resumed_tracks"]), (1, 0))
        self.assertIsNone(res[-1].bbox)

    def test_unconfirmed_box_is_shown_but_not_trusted(self):
        show = {"search": {"keep_sam2": True, "show_unconfirmed": True, "resume_confirmations": 999}}
        w, tl, res = self._run({}, show, detector=False, occlude=(40, 70))
        self.assertTrue(all(r.bbox is None for r in res[40:70]))
        late = res[72:]                                         # it is back, but never confirmed
        self.assertTrue(all(r.state == "SEARCHING" and r.bbox is not None and 0 < r.confidence < 0.5 for r in late))
        self.assertEqual(tl.stats["confirmed_reacquisitions"], 0)
        _, tl, res = self._run({i: "lookalike" for i in range(24, 120)}, show, detector=False)
        self.assertIsNone(res[-1].bbox)                         # low identity: nothing is shown

    def test_detector_still_finds_it_when_sam2_is_wrong(self):
        w, tl, res = self._run({i: "empty" for i in range(21, 40)}, {"search": {"keep_sam2": True, "resume_confirmations": 999}})
        self.assertGreater(tl.stats["confirmed_reacquisitions"], tl.stats["resumed_tracks"])
        self.assertGreater(iou_xyxy(res[-1].bbox, w.box("target", w.n - 1)), 0.9)

    def test_small_target_is_also_searched_in_a_crop(self):
        w = World(occlude=(40, 70))
        seg, det = FakeSegmenter(w), FakeDetector(w)
        shapes = []

        def detect(frame, prompt):
            shapes.append((frame.shape[:2], prompt))
            if frame.shape[0] == w.h:
                return []                                       # too small in the full frame
            stripe = np.argwhere((frame == 240).all(2))         # only the target has it; 10 px below its top
            if len(stripe) < 20:
                return []
            (y, x0), x1 = stripe.min(0), stripe[:, 1].max() + 1
            return [((float(x0), float(y - 10), float(x1), float(y + 30)), 0.9)]
        det.detect = detect
        tl = TargetLocker(Config().apply(STRICT).apply(
            {"search": {"zoom_below": 0.5, "zoom_window": 0.5, "extra_prompt": "object"}}), seg, FakeEmbedder(), det, fps=30)
        res = run_world(tl, w, seg, det)
        self.assertIn((120, 160), {s for s, _ in shapes})
        self.assertTrue(all(p.endswith(". object") for _, p in shapes))
        self.assertGreater(iou_xyxy(res[-1].bbox, w.box("target", w.n - 1)), 0.9)


class TestOutdatedResults(unittest.TestCase):
    def test_only_old_target_locker_results_are_dropped(self):
        import json
        import tempfile
        from pathlib import Path
        from target_locker.runner import METHOD_VERSION, drop_outdated
        with tempfile.TemporaryDirectory() as tmp:
            for variant, method in (("sam2_only", None), ("external_samurai_t", None), ("target_locker", None),
                                    ("abl__full", METHOD_VERSION)):
                d = Path(tmp) / "uav20l" / variant
                d.mkdir(parents=True)
                (d / "a.txt").write_text("1,2,3,4")
                (d / "a_meta.json").write_text(json.dumps({} if method is None else {"method": method}))
            self.assertEqual(drop_outdated(tmp), 1)
            left = {p.parent.name for p in Path(tmp).glob("*/*/a*")}
            self.assertEqual(left, {"sam2_only", "external_samurai_t", "abl__full"})


if __name__ == "__main__":
    unittest.main()
