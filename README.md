# Target Locker

**Memory-guided, abstention-aware re-acquisition for long-term single-object tracking.**
SAM2.1 tracking + Grounding DINO full-frame search + SigLIP 2 identity verification +
a trusted multi-cue memory (appearance, motion, geometry, colour) + a distractor memory, with an
explicit *abstain* decision and a two-search confirmation gate before re-locking.

The three foundation models stay **frozen**. Only two small parts are trained:

| Trained part | What it learns | Size |
|---|---|---|
| Identity head | residual adapter on SigLIP 2 embeddings: *same instance* close, *look-alike of the same category* far | ~0.8 M params |
| Fusion model | p(candidate is the target) from 15 cue features (logistic regression or a small MLP) + temperature | < 2 k params |

The operating thresholds (lost / trusted / accept) are then **calibrated from validation data**
instead of being hand-set.

---

## 1. Repository

```
target_locker/        the method and the experiment code (importable package)
  tracker.py            LOCKED -> SEARCHING -> REACQUIRED state machine (frame-by-frame API)
  backends.py           SAM2.1 camera predictor, SigLIP 2, Grounding DINO (GPU)
  identity.py           anchor + trusted gallery, optional identity head, category inference
  memory.py             Kalman motion (camera-compensated), geometry, colour memory
  fusion.py             cue features, heuristic / learned scoring, abstention rules
  distractor.py         negative cache of known look-alikes
  camera.py             phase-correlation camera shift
  geometry.py           mask-leak (shadow) guard, box utilities
  heads.py              IdentityHead, FusionModel (the trained parts)
  training.py           data collection, training, calibration
  data.py               LaSOT, LaSOT_ext, UAV20L, VisDrone-SOT, DTB70, generic folder datasets; GT-derived attributes
  runner.py             benchmark runner (resumable), external-result import
  metrics.py            OPE, long-term, re-acquisition, calibration metrics
  stats.py              Wilcoxon + Holm, bootstrap CIs, effect sizes, Friedman + Nemenyi
  plots.py, report.py   all paper tables (CSV / Markdown / LaTeX) and figures (PDF / PNG)
  explain.py            Grad-CAM for identity verification, parameters / FLOPs
  dataset_viz.py        dataset statistics, example frames, preprocessing-steps figure
  video.py, video_io.py demo video rendering
configs/default.yaml      base configuration
configs/experiments.yaml  main comparison, 15 ablations, 6 sensitivity sweeps
scripts/                  prepare_data, dataset_stats, train, run_experiments, make_report, gradcam, complexity,
                          parallel (one shard per GPU), status (what is left)
notebooks/                Target_Locker_Experiments.ipynb (Colab, full test sets),
                          Colab_Target_Locker.ipynb (budget plan on one Colab GPU, re-run per session),
                          Kaggle_Target_Locker.ipynb (the same tests on Kaggle T4 x2, results on Google Drive),
                          App_Interface.ipynb (demo)
app/app_interface.py      Colab click-to-track app
third_party/sam2_streaming  SAM2 real-time camera predictor (Apache-2.0)
tests/                    38 CPU tests incl. an end-to-end run on synthetic videos
```

Every value that used to be hard-coded (more than 40 thresholds and weights) is in
`target_locker/config.py`, so ablations and calibration change configuration, not code.

## 2. What was fixed relative to the first prototype

| # | Problem in the prototype | Fix |
|---|---|---|
| 1 | Distractor-memory penalty was computed, then ignored by the fusion step | negative similarity is a fusion input, a learned feature and an abstention rule (`distractor_match`) |
| 2 | Camera-motion "confidence" was the phase-correlation peak, identical for a static and a panning camera | the shift is accumulated and motion memory works in camera-compensated coordinates; the peak is used only as the shift's reliability |
| 3 | Appearance score `(cos+1)/2` squeezed into ~0.80-0.97, so motion/colour dominated | rescaled against the target's own trusted similarity (heuristic) or learned directly (learned fusion) |
| 4 | Geometry reference = oldest item of a sliding window (drifted) | frozen first-frame shape plus the median of trusted shapes |
| 5 | Velocity from the last two points only | constant-velocity Kalman filter, uncertainty grows with time since the last trusted frame |
| 6 | **SAM2 received OpenCV BGR frames** (it expects RGB) | frames converted to RGB |
| 7 | SAM2 rebuilt and checkpoint re-read at every re-initialisation attempt | network built once, state reset |
| 8 | `rerank()` unused, wrong label, fusion decisions not logged | removed / corrected; every search round is logged with all features |
| 9 | One failed mask-shape check stopped SAM2, and a rejected re-initialisation stored the true target as a distractor | a loss needs two signs (odd shape and low identity, or 3 low identity checks / empty masks in a row); only a failed identity check creates a distractor |

Bugs 1-4 were confirmed by running the original code before the rewrite.

## 3. Quick start (Colab)

For the budget plan (section 8), open `notebooks/Colab_Target_Locker.ipynb` in Colab and choose Run all once per session.
For the full test sets, open `notebooks/Target_Locker_Experiments.ipynb` in Colab with a GPU and run the cells top to bottom.
Everything is resumable and saved to Google Drive. The same steps from a shell:

```bash
pip install -r requirements.txt
wget -P checkpoints https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
python -m pytest -q tests                                  # CPU, ~1 min

# training on LaSOT *training* videos only
python scripts/train.py --stage all --lasot-root data/lasot_train --artifacts artifacts

# experiments
python scripts/prepare_data.py --dataset uav20l   --root data/uav20l --uav-zip Dataset_UAV123.zip   # manual download
python scripts/prepare_data.py --dataset visdrone --root data/visdrone                              # 12 GB, automatic
python scripts/prepare_data.py --dataset dtb70    --root data/dtb70                                 # 1.4 GB, needs kagglehub

for ds in uav20l visdrone dtb70; do
  python scripts/run_experiments.py --dataset $ds --data-root data/$ds --group main        --artifacts artifacts
  python scripts/run_experiments.py --dataset $ds --data-root data/$ds --group ablation    --protocol mini --artifacts artifacts
  python scripts/run_experiments.py --dataset $ds --data-root data/$ds --group sensitivity --protocol mini --artifacts artifacts
done

# analysis
python scripts/complexity.py --artifacts artifacts --results results/runs/uav20l/target_locker --out artifacts/complexity.json
python scripts/gradcam.py    --dataset uav20l --data-root data/uav20l --artifacts artifacts --out results/report/figures
python scripts/make_report.py --results results/runs --out results/report --artifacts artifacts \
       --dataset uav20l=data/uav20l --dataset visdrone=data/visdrone --dataset dtb70=data/dtb70
```

The report folder then holds `summary.md`, `tables/` (CSV, Markdown, LaTeX `booktabs`) and
`figures/` (PDF + PNG, 300 dpi).

## 4. Experimental protocol

**Datasets.** The identity head and the fusion are trained on LaSOT *training* videos only; the box correction also uses the VisDrone-SOT *training* videos. The test uses 125 drone videos, all of them:

| Test set | Videos | Frames | Labelled returns of the target | Download |
|---|---|---|---|---|
| UAV20L (Mueller et al., ECCV 2016) | 20 | 58,670 | 38, in 9 videos | manual: `Dataset_UAV123.zip` from the KAUST UAV123 page |
| VisDrone-SOT2019 test-dev (Du et al., ICCVW 2019) | 35 | 32,922 | none: every frame has a box | automatic (Hugging Face `huseyincavus/visdrone2019-sot`, only the test-dev part) |
| DTB70 (Li and Yeung, AAAI 2017) | 70 | 15,777 | 3, in 3 videos | automatic (Kaggle `galaxythereal/dtb70-sot`) |

All are initialised from the first-frame box (one-pass protocol). NaN rows (UAV20L) and `0,0,0,0` rows (DTB70)
become the absence label. Re-acquisition is therefore measured on 41 returns, almost all of them in UAV20L.

**Generalisation.** No drone video is used for training, so all three sets test an unseen viewpoint and domain.

**No test leakage.** The identity head uses the first 8 *training* videos of every LaSOT category.
The fusion data use 2 *other* training videos per category. Validation for early stopping,
temperature scaling and threshold calibration is a sequence-held-out part of those training videos.
The loss rule was revised after a first run on 5 UAV20L videos (bike1, bird1, car1, car16, car3); report this.

**Mini protocol.** One video per category for LaSOT and LaSOT_ext, whose loaders are kept. It keeps every drone video.

**Method version 5** (called "version 12" in the test notebooks). Target Locker runs the published DAM4SAM-T code and
corrects its box (`target_locker/boxhead.py`, `weights/box_head.pt`). A mask box ends exactly at the object, while
annotated boxes are often looser. The given first box shows by how much, and the correction applies about half of that
difference in every frame. It has eight learned numbers, trained on VisDrone-SOT *training* and LaSOT *training* videos
(`notebooks/Kaggle_Box_Correction_Training.ipynb`) and checked on videos used for neither training nor choosing: mean
overlap 0.624 -> 0.697 on the 11 VisDrone validation videos and 0.836 -> 0.837 on 40 LaSOT videos. The SigLIP2 identity
check can hide a doubtful box. The enlarged second view and the detector search (Grounding DINO, trained fusion, memory)
are switched off, because they gave no gain so far; the ablation `with_search` switches them on.

Quick check on 10 short drone clips (4,284 frames; not the final test):

| Method | AUC | F-score | Found again | Box while absent | FPS (T4) |
|---|---|---|---|---|---|
| SAM2.1-T | 70.7 | 73.6 | 5/8 | 31.0% | 5.6 |
| SAMURAI-T | 74.4 | 74.8 | 7/8 | 33.8% | 4.9 |
| DAM4SAM-T | 76.1 | 77.0 | 7/8 | 25.6% | 5.5 |
| Target Locker, method version 4 | 75.4 | 75.8 | 7/8 | 31.6% | 3.8 |
| Target Locker, method version 5 | **77.0** | **77.8** | 7/8 | **24.6%** | 5.1 |

AUC per dataset against DAM4SAM-T: VisDrone-SOT 76.7 against 71.3, UAV20L 74.8 against 75.5, DTB70 78.8 against 80.1. The
gain comes from VisDrone only, and with 10 clips the average difference is not statistically certain. These clips belong
to the final test videos and were used to find weaknesses of earlier versions; report this. Papers must cite DAM4SAM,
report that the correction was trained on VisDrone-SOT too, and compare with DAM4SAM-T alone and with DAM4SAM-T plus the
same correction (`no_identity_check`).

**Variants (`configs/experiments.yaml`).**

| Group | Variants |
|---|---|
| Main | `sam2_only` (SAM2.1-T as is), `target_locker` (ours), and two published trackers run with their own code: SAMURAI-T and DAM4SAM-T |
| Ablation (vs `full`) | plain SAM2.1-T as inner tracker; no unconfirmed box; no zoom; inner tracker stops during a search; no identity head; heuristic fusion; no calibration; no appearance / motion / geometry / colour cue (fusion retrained without that cue); no distractor memory; no abstention; gate k=1; gate k=3; no geometry validator; no camera compensation; memory updated from untrusted frames; no re-acquisition |
| Sensitivity | verify period, search period, detector threshold, acceptance probability, probability margin, Kalman process noise |

### Preprocessing (standard protocol, no test-time augmentation)

| Step | Applied to | Detail |
|---|---|---|
| Resize | every frame | long side <= 960 px; predicted boxes are scaled back to the original resolution before scoring |
| Colour | model inputs | OpenCV BGR -> RGB (the prototype passed BGR to SAM2) |
| SAM2.1 input | tracker | 1024x1024 (stretched), ImageNet mean/std |
| Grounding DINO input | re-acquisition search | short side 800, long side <= 1333, ImageNet mean/std |
| Identity crop | verification | box + 12% padding -> SigLIP 2 224x224, mean/std 0.5 |
| Box jitter | training crops only | +-15% scale, +-10% shift |
| Absence label | annotations | `full_occlusion` OR `out_of_view`; frame 1 (initialisation) is not scored |

No test videos are filtered and no test frames are enhanced or augmented.
`scripts/dataset_stats.py` draws every step for one real frame (`<dataset>_preprocessing_<video>.pdf`)
and writes the dataset statistics table (videos, frames, lengths, absent-frame share, absence events,
box sizes, attribute counts), distribution plots, attribute bars, visibility timelines and example frames.

## 5. Metrics

| Metric | Definition |
|---|---|
| AUC, P, P_norm | one-pass success AUC over 21 IoU thresholds, precision at 20 px, normalised precision at 0.2 (LaSOT toolkit conventions) |
| Pr, Re, F | long-term tracking precision / recall / F-score over the presence-confidence threshold (Lukezic et al., 2021), evaluated with the absence labels of the dataset |
| Coverage | fraction of visible frames with IoU >= 0.5 |
| RSR, RSR-long | re-acquisition success: after an absence of >= 10 frames (>= 100 for "long"), the target is relocked (IoU >= 0.5) within 5 s of reappearing |
| Delay | median frames from reappearance to the first correct frame |
| WRR | wrong re-acquisition rate: re-locks onto background, a look-alike, or while the target is absent |
| CWR/1k | confident wrong-object runs (>= 10 frames with confidence >= 0.5 on a wrong object) per 1000 frames, an identity-switch proxy that needs no distractor labels |
| Abs-FP | fraction of target-absent frames in which a box is still output |
| ECE, AURC | calibration error and area under the risk-coverage curve of the top candidate in every search round (selective-prediction view of re-acquisition) |
| FPS | measured end-to-end; per-component latency, calls per frame, GFLOPs from `complexity.py` |

**Attributes** (derived from the annotations, because the official attribute files are not distributed
with the Hugging Face copy): FOC full occlusion, OV out of view, SV area ratio > 4, ARC aspect-ratio
change > 2, FM centre moves more than the box size between frames, LR a box smaller than 1000 px²,
LONG > 3000 frames, LONG_ABS an absence of >= 100 frames.

### Cross-dataset comparison

With several datasets evaluated, the report adds a section showing how each method performs on each one:
a side-by-side table (AUC, P_norm, F, RSR, WRR on UAV20L, VisDrone-SOT and DTB70) with the AUC difference
(each dataset minus UAV20L) and the mean rank over datasets; slope charts (each method's change from
dataset to dataset); grouped bars per dataset; and a forest plot of Target Locker's paired AUC gain over
each baseline on each dataset, with 95% CIs and Holm-corrected Wilcoxon p-values. The
"AUC gap" columns compare how hard the drone sets are, not training against test domain.

## 6. Statistics

All comparisons are paired over the same videos: two-sided Wilcoxon signed-rank test, Holm-Bonferroni
correction within each family, effect sizes (r = Z/sqrt(N) and the matched-pairs rank-biserial
correlation, plus Cohen's d_z), win/tie/loss counts, and paired bootstrap 95% CIs (10,000 resamples).
For several methods: Friedman test with the Iman-Davenport correction and the Nemenyi critical
difference, drawn as a CD diagram (Demsar, JMLR 2006).

## 7. Figures produced

Success, precision and normalised-precision plots; long-term Pr-Re curves with iso-F lines; AUC per
attribute; reliability diagrams; risk-coverage curves; CD diagrams (main and ablations); ablation
forest plot with 95% CIs; sensitivity curves; identity-head training curves; same-instance vs
look-alike similarity histograms and ROC (raw SigLIP 2 vs head); fusion ROC (appearance-only vs
rule-based vs learned); logistic coefficients (cue importance); Grad-CAM panels (anchor, same
target, look-alike; raw vs head).

## 8. Compute planning

The 125 drone videos have 107,369 frames, so the 4 main methods process about 430,000 frames. At 5 frames per
second on a T4 that is about 24 GPU hours, or 12 hours on two T4s. Runs resume at the video
level, so the work can be spread over several Colab sessions.

**Budget plan (one Colab GPU, several sessions).** `notebooks/Colab_Target_Locker.ipynb` trains on LaSOT train.
Its test cells still use the earlier plan (LaSOT, LaSOT_ext, UAV20L); run the tests with the Kaggle notebook. Results are kept on Google Drive, and each session continues where
the last one stopped. `scripts/status.py` lists what is left. On a machine with several GPUs,
`scripts/parallel.py` gives each one its share of the videos (`--shard i/n`).

**Two GPUs on Kaggle.** `notebooks/Kaggle_Target_Locker.ipynb` runs the 4 main methods on the 125 drone videos, 7 core
ablations on every 2nd of them, and the report, on Kaggle's GPU T4 x2, with the results on the same Google Drive folder (`target_locker/drive_sync.py`, `scripts/run_plan.py`). Do not run it together
with the Colab notebook. The `full` ablation has the settings of `target_locker`, so its finished results are reused.

## 9. Honest notes

* The numbers reported in the tests come from **synthetic videos with fake backends**. They check that
  the code is correct, not how well the method performs. Real results come only from the benchmark runs.
* Motion is modelled in image coordinates (camera translation compensated, no rotation or zoom).
* Physically identical objects cannot always be told apart; the design abstains instead of guessing.
* SAMURAI-T and DAM4SAM-T are run by `scripts/run_external.py` with their published code (fixed commits), the same
  SAM 2.1-Tiny weights, videos, start boxes and metrics. The changes needed to run them are listed in
  `target_locker/external.py`; none alters the method. Hole filling is off for all methods. Raw results of other
  trackers can still be imported (`run_experiments.py --group external`).

## Acknowledgements

SAM 2 (Meta, Apache-2.0; real-time camera predictor from `segment-anything-2-real-time`),
SigLIP 2 (Google), Grounding DINO (IDEA Research), LaSOT / LaSOT_ext (Fan et al.).
