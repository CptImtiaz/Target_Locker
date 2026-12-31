# Target Locker: DAM4SAM-T with re-detection and identity checking

A single-object tracker for long videos and drone videos. DAM4SAM-T (SAM 2.1 tiny) tracks as published;
the new parts step in when it loses the target, returns on another object, or moves to a lookalike.

**Status: experimental. Version 1 was tested on 14 development clips. Version 2 is written but has no test results yet.**

| 14 development clips | DAM4SAM-T | Version 1 (all parts) |
|---|---|---|
| AUC | 55.79 | 58.85 (p = 0.14 after Holm correction) |
| Long-term F-score | 58.81 | 62.94 (p = 0.008) |
| Returns found before the target leaves again | 18 of 32 | 20 of 32 |

Most of the gain in version 1 comes from the box correction. Its re-detector never restarted the tracker.

**Version 2** (no new training) changes the search and the lookalike memory:

| Part | Setting | What it does |
|---|---|---|
| Clean lookalike memory | `clean` | stores only objects that are clearly different from the target |
| Memory search | `memory_search`, `release` | a second DAM4SAM memory, written from an enlarged view, searches the picture part by part; unsure returns are on trial |
| Second look | `second_look` | the enlarged memory also checks the target during normal tracking |

| Part | File | Trained |
|---|---|---|
| Re-detector, identity vectors, presence score (on frozen SAM 2 features) | `tl2/head.py` | yes |
| Lost / found states, lookalike memory, memory gate, look back in time | `tl2/tracker.py` | no |
| Camera motion and expected place of the target | `tl2/motion.py` | no |
| Version 2: enlarged memory and search | `tl2/zoom.py`, `tl2/tracker.py` | no |
| Stacked score maps, enlarged crop for small targets and for the search | `tl2/tracker.py` | no |
| Correction of the reported box | `tl2/boxhead.py` | yes (weights included) |

## Run
Open `notebooks/New_Tracker_V2.ipynb` on Kaggle (GPU T4 x2, Internet on) and use *Save & Run All*. It contains the code,
downloads the clips and the trained head, tests DAM4SAM-T, version 1 and version 2, and writes all metrics and statistics.
`SMALL_TEST = True` uses 26 clips, `False` uses 66. `notebooks/New_Tracker.ipynb` is the version 1 notebook, which also trains the head.

After a change in `tl2/`, run `python scripts/build_notebook.py`. Quick checks: `python tests/check_report.py`,
`python tests/check_motion.py`.

## Trained weights
`weights/head.pt`: about 4,200 steps, 12 picture pairs per step, 90 minutes on two T4 GPUs, 700 training videos.
The version 2 notebook downloads it by itself.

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
* `clips/long_clips.json`: 12 LaSOT training videos with absences of 101 to 465 pictures, new in version 2.

DAM4SAM is downloaded at a fixed commit from https://github.com/jovanavidenovic/DAM4SAM; its code is not copied here.
