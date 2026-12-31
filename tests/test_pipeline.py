"""End-to-end on synthetic videos: data loading -> training -> calibration -> benchmark -> report -> Grad-CAM."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from target_locker import data, training
from target_locker.config import Config
from target_locker.experiments import build_config, make_tracker_factory
from target_locker.report import gt_cache, make_report
from target_locker.runner import import_external, run_dataset
from tests.fakes import FakeDetector, FakeEmbedder, FakeSegmenter, World, write_world_sequence


def synthetic_videos(root, n_seq=12):
    rng = np.random.default_rng(0)
    names = []
    for k in range(n_seq):
        color = tuple(int(c) for c in rng.integers(20, 235, 3))
        w = World(n=120, seed=k, color=color, sid=k + 1, occlude=(40 + k, 70 + k))
        name = f"box-{k + 1}"
        write_world_sequence(w, root, name)
        names.append(name)
    return names


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.root = cls.tmp / "data"
        cls.names = synthetic_videos(cls.root)
        cls.ds = data.folder_dataset(cls.root, "synthetic")
        cls.art = cls.tmp / "artifacts"
        cls.cfg = Config().apply({"runtime": {"device": "cpu"}})

    @classmethod
    def tearDownClass(cls):
        import os
        if os.environ.get("TL_KEEP_TMP"):
            print("kept", cls.tmp)
        else:
            shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_0_loader_and_attributes(self):
        seq = self.ds.load("box-1")
        self.assertEqual(len(seq), 120)
        self.assertEqual(seq.absent.sum(), 30)
        self.assertTrue(seq.attributes["FOC"])
        self.assertEqual(seq.frames.read(5).shape, (240, 320, 3))
        self.assertEqual(data.mini_protocol(["a-1", "a-2", "b-3", "b-1"]), ["a-1", "b-1"])

    def test_1_full_pipeline(self):
        emb, art = FakeEmbedder(), self.art
        art.mkdir(parents=True, exist_ok=True)
        seqs = [self.ds.load(n) for n in self.names]
        # stage 1-2: identity head
        res = training.collect_identity_embeddings(seqs, emb, frames_per_seq=10, jitters=2, log=lambda *_: None)
        np.savez_compressed(art / "identity_embeddings.npz", **res)
        res["cat"] = np.arange(len(res["seq"])) * 0 + (res["seq"] % 2)       # two pseudo categories
        np.savez_compressed(art / "identity_embeddings.npz", **res)
        rep = training.train_identity_head(art / "identity_embeddings.npz", art, epochs=4, steps_per_epoch=15,
                                           n_cat=2, n_seq=3, n_per=4, val_fraction=0.34, device="cpu",
                                           log=lambda *_: None)
        self.assertTrue((art / "identity_head.pt").exists())
        self.assertGreaterEqual(rep["trained"]["auroc_lookalike"], rep["raw"]["auroc_lookalike"] - 1e-6)
        # stage 3-5: fusion data, fusion model, calibration
        from target_locker.heads import IdentityHead
        head = IdentityHead.load(art / "identity_head.pt")
        out = training.collect_fusion_data(seqs, emb, FakeDetector(None), self.cfg, art / "rows.csv.gz", head,
                                           probes_per_seq=6, min_spacing=8, raw_out_path=art / "rows_raw.csv.gz",
                                           log=lambda *_: None)
        self.assertGreater(out["rows"]["head"], 20)
        self.assertGreater(out["rows"]["raw"], 20)
        frep = training.train_fusion(art / "rows.csv.gz", art, log=lambda *_: None)
        self.assertIn(frep["selected"], ("logistic", "mlp"))
        self.assertGreater(frep["results"][frep["selected"]]["auroc"], 0.5)
        for g in ("motion", "color"):
            training.train_fusion(art / "rows.csv.gz", art, feature_names=training.knockout(g),
                                  tag=f"fusion_no_{g}", log=lambda *_: None)
        cal = training.calibrate(art / "identity_val_scores.npz", art / "fusion_val_rounds.json",
                                 art / "calibration.json")
        self.assertLess(cal["local.loss_threshold"], cal["local.trust_threshold"])

        # benchmark: main variants with fakes
        results = self.tmp / "runs" / "synthetic"
        seg, det = FakeSegmenter(None), FakeDetector(None)
        variants = {
            "sam2_only": {"local": {"use_verification": False, "use_geometry_validator": False},
                          "search": {"use_reacquisition": False}},
            "rules_only": {},                      # training-free fusion: not a main method, must stay out of the tables
            "target_locker": {"paths": {"identity_head": str(art / "identity_head.pt"),
                                        "fusion_model": str(art / "fusion.pt"),
                                        "calibration": str(art / "calibration.json")},
                              "fusion": {"mode": "learned"}},
        }
        for name, ov in variants.items():
            cfg = build_config(self.cfg, ov).apply({"name": name})
            factory = make_tracker_factory(cfg, seg, emb, det)
            r = run_dataset(factory, self.ds, results / name, cfg, log=lambda *_: None)
            self.assertEqual(r["failed"], [], name)
        # ablation + sensitivity folders follow the same layout
        cfg = build_config(self.cfg, variants["target_locker"]).apply({"decision": {"use_abstention": False}})
        run_dataset(make_tracker_factory(cfg, seg, emb, det), self.ds, results / "abl__no_abstention", cfg, log=lambda *_: None)
        cfg = build_config(self.cfg, variants["target_locker"])
        run_dataset(make_tracker_factory(cfg, seg, emb, det), self.ds, results / "abl__full", cfg, log=lambda *_: None)
        for v in (1, 3):
            cfg = build_config(self.cfg, variants["target_locker"], ("decision.confirmations", v))
            run_dataset(make_tracker_factory(cfg, seg, emb, det), self.ds,
                        results / f"sens__decision.confirmations={v}", cfg, log=lambda *_: None)
        # external baseline import (here: copy of a run)
        n = import_external(results / "rules_only", results / "external_copy", self.names)
        self.assertEqual(n, len(self.names))
        # resumability: second call does nothing
        r = run_dataset(make_tracker_factory(cfg, seg, emb, det), self.ds, results / "rules_only", cfg,
                        log=lambda *_: None)
        self.assertEqual(r["done"], len(self.names))

        # report
        gts = {"synthetic": gt_cache(self.ds, results / "_gt.pkl")}
        out_dir = self.tmp / "report"
        stats = make_report(self.tmp / "runs", gts, out_dir, art, n_boot=500, log=lambda *_: None)
        for f in ("synthetic_main.md", "synthetic_main.tex", "synthetic_stats.csv", "synthetic_ablation.md",
                  "synthetic_sensitivity.md", "identity_head.md", "fusion_scoring.md", "fusion_knockout.md"):
            self.assertTrue((out_dir / "tables" / f).exists(), f)
        for f in ("synthetic_success.pdf", "synthetic_lt_pr_re.png", "synthetic_cd_main.pdf",
                  "synthetic_ablation_auc.pdf", "identity_score_histograms.pdf", "fusion_roc.pdf",
                  "synthetic_reliability.pdf", "synthetic_risk_coverage.pdf", "synthetic_sensitivity.pdf"):
            self.assertTrue((out_dir / "figures" / f).exists(), f)
        self.assertIn("auc", stats["synthetic"])
        main = (out_dir / "tables" / "synthetic_main.csv").read_text()
        self.assertIn("Target Locker (ours)", main)
        summary = (out_dir / "summary.md").read_text()
        self.assertIn("Statistical tests", summary)
        json.loads((out_dir / "stats.json").read_text())
        # sanity: the trained + calibrated model makes no more wrong re-acquisitions than the training-free rules
        import csv
        rows = {r["Method"]: r for r in csv.DictReader(open(out_dir / "tables" / "synthetic_main.csv"))}
        print((out_dir / "tables" / "synthetic_main.md").read_text())
        self.assertEqual(set(rows), {"SAM2.1-T", "Target Locker (ours)", "copy"})
        from target_locker.report import evaluate_run

        def wrong(run):
            res = evaluate_run(results / run, gts["synthetic"]).values()
            return sum(x["wrong_reacquisitions"] for x in res) / max(1, sum(x["n_reacquisitions"] for x in res))
        self.assertLessEqual(wrong("target_locker"), wrong("rules_only"))

        # cross-dataset section: report the same runs as a second dataset
        second = self.tmp / "runs" / "synthetic_b"
        for run in ("sam2_only", "target_locker"):
            shutil.copytree(results / run, second / run, ignore=shutil.ignore_patterns("_eval.pkl"))
        gts["synthetic_b"] = gts["synthetic"]
        third = self.tmp / "runs" / "synthetic_c"
        for run in ("sam2_only", "target_locker"):
            shutil.copytree(results / run, third / run, ignore=shutil.ignore_patterns("_eval.pkl"))
        gts["synthetic_c"] = gts["synthetic"]
        out2 = self.tmp / "report2"
        stats2 = make_report(self.tmp / "runs", gts, out2, None, n_boot=300, log=lambda *_: None)
        self.assertIn("cross_dataset", stats2)
        for f in ("cross_dataset.md", "cross_dataset.tex", "cross_dataset_gains.csv"):
            self.assertTrue((out2 / "tables" / f).exists(), f)
        for f in ("cross_dataset_slopes.pdf", "cross_dataset_bars.pdf", "cross_dataset_gain_forest.pdf"):
            self.assertTrue((out2 / "figures" / f).exists(), f)
        self.assertIn("Cross-dataset comparison", (out2 / "summary.md").read_text())
        header = (out2 / "tables" / "cross_dataset.csv").read_text().splitlines()[0]
        self.assertIn("synthetic_c AUC", header)
        self.assertIn("AUC gap synthetic_c - synthetic", header)

    def test_1b_dataset_report(self):
        from target_locker.dataset_viz import dataset_report
        gts = {"synthetic": gt_cache(self.ds, self.tmp / "gt_ds.pkl")}
        out = self.tmp / "ds_report"
        stats = dataset_report({"synthetic": self.ds}, gts, out, log=lambda *_: None)
        s = stats["synthetic"]
        self.assertEqual((s["videos"], s["frames"]), (12, 1440))
        self.assertAlmostEqual(s["absent_frames_pct"], 25.0)
        self.assertEqual(s["absence_events"], 12)
        self.assertEqual(s["attributes"]["FOC"], 12)
        self.assertTrue((out / "tables" / "dataset_statistics.tex").exists())
        for f in ("dataset_distributions", "dataset_attributes", "synthetic_visibility_timelines",
                  "synthetic_examples", "synthetic_preprocessing_box-1"):
            self.assertTrue((out / "figures" / f"{f}.pdf").exists(), f)

    def test_1c_uav20l_layout(self):
        import cv2, zipfile
        base = self.tmp / "uav_src" / "UAV123"
        (base / "anno" / "UAV20L").mkdir(parents=True)
        (base / "data_seq" / "UAV123" / "car16").mkdir(parents=True)
        (base / "data_seq" / "UAV123" / "bike1_short").mkdir(parents=True)   # UAV123-only video, not extracted
        rows = ["10,10,20,30"] * 5 + ["NaN,NaN,NaN,NaN"] * 3 + ["12,10,20,30"] * 4
        (base / "anno" / "UAV20L" / "car16.txt").write_text("\n".join(rows))
        for i in range(12):
            cv2.imwrite(str(base / "data_seq" / "UAV123" / "car16" / f"{i + 1:06d}.jpg"), np.zeros((60, 80, 3), np.uint8))
        cv2.imwrite(str(base / "data_seq" / "UAV123" / "bike1_short" / "000001.jpg"), np.zeros((8, 8, 3), np.uint8))
        zp = self.tmp / "Dataset_UAV123.zip"
        with zipfile.ZipFile(zp, "w") as zf:
            for f in (self.tmp / "uav_src").rglob("*"):
                if f.is_file():
                    zf.write(f, f.relative_to(self.tmp / "uav_src"))
        root = self.tmp / "uav20l"
        self.assertEqual(data.extract_uav20l(zp, root), ["car16"])
        self.assertFalse((root / "UAV123" / "data_seq" / "UAV123" / "bike1_short").exists())
        ds = data.get_dataset("uav20l", root)
        seq = ds.load("car16")
        self.assertEqual(seq.category, "car")
        self.assertEqual(seq.absent.tolist(), [False] * 5 + [True] * 3 + [False] * 4)
        self.assertTrue(np.isfinite(seq.gt).all())
        self.assertTrue(seq.attributes["OV"])

    def test_1d_visdrone_and_dtb70(self):
        import cv2, zipfile
        from target_locker import fetch
        jpg = cv2.imencode(".jpg", np.zeros((60, 80, 3), np.uint8))[1].tobytes()
        zp, part, row = self.tmp / "vis.zip", fetch.VISDRONE_PART, "10,10,20,30\n"
        with zipfile.ZipFile(zp, "w") as zf:
            for v, n in (("uav0000001_00000_s", 5), ("uav0000001_00100_s", 4)):
                zf.writestr(f"{part}annotations/{v}.txt", row * n)
                for i in range(n):
                    zf.writestr(f"{part}sequences/{v}/img{i + 1:07d}.jpg", jpg)
            zf.writestr(part.replace("test-dev", "train") + "annotations/uav0000009_00000_s.txt", row)   # not a test video
        root = self.tmp / "visdrone"
        fetch.fetch_visdrone(root, self.tmp, limit=1, source=zp)
        self.assertEqual(len(data.get_dataset("visdrone", root).names), 1)
        fetch.fetch_visdrone(root, self.tmp, source=zp)
        ds = data.get_dataset("visdrone", root)
        self.assertEqual([len(s) for s in ds], [5, 4])
        self.assertFalse(ds.load(ds.names[0]).absent.any())
        self.assertEqual(data.mini_protocol(ds.names), ds.names)
        bad = self.tmp / "bad.zip"
        with zipfile.ZipFile(bad, "w") as zf:                                    # one frame is missing
            zf.writestr(f"{part}annotations/x.txt", row * 2)
            zf.writestr(f"{part}sequences/x/img0000001.jpg", jpg)
        with self.assertRaises(RuntimeError):
            fetch.fetch_visdrone(self.tmp / "bad", self.tmp, tries=1, source=bad)
        self.assertFalse((self.tmp / "bad" / "annotations" / "x.txt").exists())

        zp = self.tmp / "dtb.zip"
        with zipfile.ZipFile(zp, "w") as zf:
            zf.writestr("DTB70/Car6/groundtruth_rect.txt", row * 2 + "0,0,0,0\n" * 2 + row)
            for i in range(5):
                zf.writestr(f"DTB70/Car6/img/{i + 1:05d}.jpg", jpg)
        fetch.get_dtb70(self.tmp / "dtb70", zp)
        fetch.get_dtb70(self.tmp / "dtb70_link", self.tmp / "dtb70" / "DTB70")       # attached folder
        for root in ("dtb70", "dtb70_link"):
            seq = data.get_dataset("dtb70", self.tmp / root).load("Car6")
            self.assertEqual(seq.absent.tolist(), [False, False, True, True, False])
            self.assertEqual(seq.category, "Car")
            self.assertTrue(seq.attributes["OV"])
            self.assertFalse(seq.attributes["FOC"])

    def test_2_gradcam_on_tiny_vit(self):
        from target_locker.explain import SiglipGradCAM, gradcam_figure, parameter_table

        class Layer(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.lin = torch.nn.Linear(8, 8)

            def forward(self, x):
                return (torch.tanh(self.lin(x)),)

        class Vision(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.patch = torch.nn.Linear(3 * 4 * 4, 8)
                self.encoder = torch.nn.Module(); self.encoder.layers = torch.nn.ModuleList([Layer(), Layer()])

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.vision_model = Vision(); self.text_model = torch.nn.Linear(2, 2)

            def get_image_features(self, pixel_values):
                p = pixel_values.unfold(2, 4, 4).unfold(3, 4, 4)          # B,3,4,4,4,4
                tok = p.permute(0, 2, 3, 1, 4, 5).reshape(pixel_values.shape[0], 16, 48)
                h = self.vision_model.patch(tok)
                for layer in self.vision_model.encoder.layers:
                    h = layer(h)[0]
                return h.mean(1)

        class Emb:
            model = Model()

            @staticmethod
            def _features(out):
                return out

            def pixel_values(self, crops):
                import cv2
                x = cv2.resize(crops[0], (16, 16)).astype(np.float32) / 255
                return torch.tensor(x).permute(2, 0, 1)[None]

        emb = Emb()
        ref = torch.nn.functional.normalize(emb.model.get_image_features(emb.pixel_values([np.zeros((20, 20, 3), np.uint8)])), dim=-1)
        crop = (np.random.default_rng(0).random((30, 40, 3)) * 255).astype(np.uint8)
        cam, s = SiglipGradCAM(emb)(crop, ref[0].detach().numpy())
        self.assertEqual(cam.shape, (30, 40))
        self.assertTrue(0 <= cam.min() and cam.max() <= 1)
        gradcam_figure([{"label": "x", "crop": crop, "cams": {"raw": (cam, s)}}], self.tmp / "gc")
        self.assertTrue((self.tmp / "gc.pdf").exists())
        self.assertIn("_total", parameter_table(emb=emb))


if __name__ == "__main__":
    unittest.main()
