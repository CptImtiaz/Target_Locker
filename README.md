# Target Locker: DAM4SAM-T with re-detection and identity checking

A single-object tracker for long videos and drone videos. DAM4SAM-T (SAM 2.1 tiny) tracks as published;
the new parts step in when it loses the target, returns on another object, or moves to a lookalike.

**Status: experimental. The new parts are trained (`weights/head.pt`); the comparison with DAM4SAM-T is not finished,
so there are no tracking results yet.**

| Part | File | Trained |
|---|---|---|
| Re-detector, identity vectors, presence score (on frozen SAM 2 features) | `tl2/head.py` | yes |
| Lost / found states, lookalike memory, memory gate, look back in time | `tl2/tracker.py` | no |
| Camera motion and expected place of the target | `tl2/motion.py` | no |
| Stacked score maps, enlarged crop for small targets and for the search | `tl2/tracker.py` | no |
| Correction of the reported box | `tl2/boxhead.py` | yes (weights included) |

## Run
Open `notebooks/New_Tracker.ipynb` on Kaggle (GPU T4 x2, Internet on) and use *Save & Run All*. It contains the code,
downloads the data, trains, tests against DAM4SAM-T and writes all metrics and statistics.
`SMALL_TEST = True` uses 14 clips, `False` uses 54.

After a change in `tl2/`, run `python scripts/build_notebook.py`. Quick checks: `python tests/check_report.py`,
`python tests/check_motion.py`.

## Trained weights
`weights/head.pt`: about 4,200 steps, 12 picture pairs per step, 90 minutes on two T4 GPUs, 700 training videos.
To test without training again, add it to the Kaggle notebook as an input (file name `head.pt`).

Check on 78 held-out training videos (600 pairs), full log in `results/training_log.txt`:

| | Result |
|---|---|
| Target found as first choice (IoU > 0.5) | 51.7% |
| Same, targets under 32 px (of 1024) | 8.9% |
| Visible or gone right (50 = guessing) | 73.1% |
| Identity AUROC, target or lookalike (50 = guessing) | 88.1% |

These numbers test the trained parts alone, not the tracker.

## Data
* Training: LaSOT and VisDrone-SOT **training** videos only; the videos of all test clips are left out.
* Test clips: LaSOT and VisDrone training videos not used for training, and UAVDT multi-object test videos, where all
  vehicles are labelled, so switches to lookalikes can be counted. These clips are for development, not final results.

DAM4SAM is downloaded at a fixed commit from https://github.com/jovanavidenovic/DAM4SAM; its code is not copied here.
