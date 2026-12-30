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
  data.py               LaSOT, LaSOT_ext, UAV20L, generic folder datasets; GT-derived attributes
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

# data (Hugging Face: l-lt/LaSOT, l-lt/LaSOT-ext), one category zip at a time
python scripts/prepare_data.py --dataset lasot     --root data/lasot
python scripts/prepare_data.py --dataset lasot_ext --root data/lasot_ext

# training on LaSOT *training* videos only
python scripts/train.py --stage all --lasot-root data/lasot_train --artifacts artifacts

# experiments
python scripts/prepare_data.py --dataset uav20l   --root data/uav20l --uav-zip Dataset_UAV123.zip   # manual download

for ds in lasot lasot_ext uav20l; do
  python scripts/run_experiments.py --dataset $ds --data-root data/$ds --group main        --artifacts artifacts
  python scripts/run_experiments.py --dataset $ds --data-root data/$ds --group ablation    --protocol mini --artifacts artifacts
  python scripts/run_experiments.py --dataset $ds --data-root data/$ds --group sensitivity --protocol mini --artifacts artifacts
done

# analysis
python scripts/complexity.py --artifacts artifacts --results results/runs/lasot/target_locker --out artifacts/complexity.json
python scripts/gradcam.py    --data-root data/lasot --artifacts artifacts --out results/report/figures
python scripts/make_report.py --results results/runs --out results/report --artifacts artifacts \
       --dataset lasot=data/lasot --dataset lasot_ext=data/lasot_ext --dataset uav20l=data/uav20l
```

The report folder then holds `summary.md`, `tables/` (CSV, Markdown, LaTeX `booktabs`) and
`figures/` (PDF + PNG, 300 dpi).

## 4. Experimental protocol

**Datasets (three test benchmarks).**

| Dataset | Videos | Role | Download |
|---|---|---|---|
| LaSOT test (Fan et al., CVPR 2019) | 280, 70 categories, ~2,500 frames each | main long-term benchmark | automatic (Hugging Face `l-lt/LaSOT`) |
| LaSOT_ext (Fan et al., IJCV 2021) | 150, 15 new categories, many look-alikes | unseen categories, distractors | automatic (Hugging Face `l-lt/LaSOT-ext`) |
| UAV20L (Mueller et al., ECCV 2016) | 20 long aerial videos (~2,900 frames each) | unseen domain (drone view), out-of-view | manual: `Dataset_UAV123.zip` from the KAUST UAV123 page, then `prepare_data.py --dataset uav20l --uav-zip ...` |

All are initialised from the first-frame box (one-pass protocol). In UAV20L, out-of-view frames are
NaN rows in the annotation and become the absence label.

**Generalisation.** Training uses LaSOT only, so LaSOT_ext tests unseen categories and UAV20L an
unseen viewpoint and domain.

**No test leakage.** The identity head uses the first 8 *training* videos of every LaSOT category.
The fusion data use 2 *other* training videos per category. Validation for early stopping,
temperature scaling and threshold calibration is a sequence-held-out part of those training videos.
LaSOT_ext categories never appear in training, so LaSOT_ext also measures generalisation to unseen
categories.

**Mini protocol.** The first test video of every category (70 LaSOT, 15 LaSOT_ext). It is used for the
many ablation and sensitivity runs; the main comparison uses the full sets.

**Variants (`configs/experiments.yaml`).**

| Group | Variants |
|---|---|
| Main | `sam2_only` (SAM2.1-T as is), `target_locker` (ours), and two published trackers run with their own code: SAMURAI-T and DAM4SAM-T |
| Ablation (vs `full`) | no identity head; heuristic fusion; no calibration; no appearance / motion / geometry / colour cue (fusion retrained without that cue); no distractor memory; no abstention; gate k=1; gate k=3; no geometry validator; no camera compensation; memory updated from untrusted frames; no re-acquisition |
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
| Pr, Re, F | long-term tracking precision / recall / F-score over the presence-confidence threshold (Lukezic et al., 2021), evaluated with the LaSOT absence labels |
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

With both datasets evaluated, the report adds a section showing how each method performs on each one:
a side-by-side table (AUC, P_norm, F, RSR, WRR on LaSOT, LaSOT_ext and UAV20L) with the generalisation gap
(each dataset minus LaSOT) and the mean rank over datasets; slope charts (each method's change from
dataset to dataset); grouped bars per dataset; and a forest plot of Target Locker's paired AUC gain over
each baseline on each dataset, with 95% CIs and Holm-corrected Wilcoxon p-values. LaSOT_ext categories
and UAV20L's aerial domain are never seen in training, so the gaps measure generalisation.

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

LaSOT videos average about 2,500 frames, so the full test set is roughly 700k frames per variant.
Run the speed check in the notebook (300 frames) and multiply. The main comparison on both full sets
is the expensive part; ablations and sensitivity use the mini protocol. Runs resume at the video
level, so the work can be spread over several Colab sessions.

**Budget plan (one Colab GPU, several sessions).** `notebooks/Colab_Target_Locker.ipynb` trains on LaSOT train,
then runs the 4 main methods on LaSOT mini (70) + LaSOT_ext mini (15) + UAV20L (20), then 7 core ablations on
every 2nd of those videos, then the report. Results are kept on Google Drive, and each session continues where
the last one stopped. `scripts/status.py` lists what is left. On a machine with several GPUs,
`scripts/parallel.py` gives each one its share of the videos (`--shard i/n`).

**Two GPUs on Kaggle.** `notebooks/Kaggle_Target_Locker.ipynb` continues the same tests on Kaggle's GPU T4 x2 with the
results on the same Google Drive folder (`target_locker/drive_sync.py`, `scripts/run_plan.py`). Do not run it together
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
