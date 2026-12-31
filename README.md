# Target Locker: DAM4SAM-T with re-detection and identity checking

A single-object tracker for long videos and drone videos. DAM4SAM-T (SAM 2.1 tiny) tracks as published;
the new parts step in when it loses the target, returns on another object, or moves to a lookalike.

**Status: experimental. The new parts are not trained yet and there are no accuracy results yet.**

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

## Data
* Training: LaSOT and VisDrone-SOT **training** videos only; the videos of all test clips are left out.
* Test clips: LaSOT and VisDrone training videos not used for training, and UAVDT multi-object test videos, where all
  vehicles are labelled, so switches to lookalikes can be counted. These clips are for development, not final results.

DAM4SAM is downloaded at a fixed commit from https://github.com/jovanavidenovic/DAM4SAM; its code is not copied here.
