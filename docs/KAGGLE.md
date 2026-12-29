# Running Target Locker on Kaggle (GPU T4 x2, 30 h budget)

This guide is written for whoever runs the experiments (you, or Claude Code with your Kaggle access).
Everything runs from one notebook, `notebooks/Kaggle_Target_Locker.ipynb`. You run it once per session,
and each run carries on from where the last one stopped.

## Why it is split into sessions

* A Kaggle session ends after **12 hours**. The free GPU quota is **30 hours per week**.
* The full plan (4 methods, 16 ablations, 21 sensitivity settings, full LaSOT + LaSOT_ext + UAV20L) needs
  roughly 1.1 million frames for each method. That is far more than 30 GPU hours.
* So the notebook runs the **30-hour budget plan** below. Every step skips work that is already done,
  new videos stop starting at 11 h 15 min, and the results are saved in `/kaggle/working/tl`. That folder
  is the notebook output, and the next session takes it in as an input.

## The 30-hour budget plan

| Part | Videos | Why this size |
|---|---|---|
| Training (identity head, fusion, calibration) | LaSOT **train** split: 8 videos/category for the identity head, the next 2 for fusion (every 2nd category) | only the small heads are trained; SAM 2.1, SigLIP 2 and Grounding DINO stay frozen |
| Main comparison: SAM2-only, Model 4, Model 5 heuristic, Target Locker | LaSOT mini (1 per category = 70), LaSOT_ext mini (15), UAV20L (all 20) | 3 datasets, so cross-dataset results are real; each method sees the same videos |
| Core ablations (7): full, no identity head, heuristic fusion, no distractor memory, no abstention, no motion cue, untrusted memory updates | every 2nd video of the main set | the 7 changes reviewers ask about most |
| Report, statistics, Grad-CAM, complexity | from the runs above | < 1 h |

These settings are at the top of the notebook (`PROTOCOL`, `ABLATION_SUBSAMPLE`, `SESSION_HOURS`).
In the paper, state the protocol: "a stratified subset: the first sequence of every LaSOT / LaSOT_ext category, and all
of UAV20L". The other 9 ablations and the sensitivity sweeps are left for a later run (or Colab).

Expected sessions (look at `speed.json` after session 1 for the real fps):

| Session | Work | GPU hours |
|---|---|---|
| 1 | setup, training, test-data extraction, publishing the test data, speed check, dataset statistics | 6-10 |
| 2 | main comparison | ~11 |
| 3 | rest of main comparison, core ablations, report | 6-11 |

If `status.json` still lists work as left after session 3, run one more session next week, or raise
`ABLATION_SUBSAMPLE` to 3.

## One-time setup

1. **Kaggle API token.** In Kaggle, open Settings, then API, then "Create New Token". Put `kaggle.json` in
   `~/.kaggle/` on the machine that runs Claude Code (`chmod 600`). **Never paste the key into a chat.**
2. **UAV20L.** UAV20L is part of UAV123. Its licence asks for a manual download, so it is not downloaded automatically.
   * Official page: https://cemse.kaust.edu.sa/ivul/uav123 (mirror: https://ivul.kaust.edu.sa/benchmark-and-simulator-uav-tracking-dataset)
   * On that page, click **GoogleDrive** (or FTP) next to "The complete UAV123 & UAV20L datasets (~13.7GB)".
     The password is `uav123`. You get `Dataset_UAV123.zip`. Do not take the `UAV123_10fps` version.
   * On Kaggle, open Datasets, then New Dataset. Upload the zip, set it to **Private**, and name it `uav123`.
     The notebook finds `Dataset_UAV123.zip`, or Kaggle's unzipped copy, by itself.
   * Cite: M. Mueller, N. Smith, B. Ghanem, "A Benchmark and Simulator for UAV Tracking", ECCV 2016.
3. **Optional secrets** for publishing the extracted test data, so that later sessions do not download
   ~200 GB again: in the notebook editor, open Add-ons, then Secrets, and add `KAGGLE_USERNAME` and `KAGGLE_KEY`.
4. **Phone verification** must be done on the Kaggle account. Without it, GPU and internet are unavailable.

## Commands (Claude Code, Kaggle CLI 2.x)

```bash
pip install -U kaggle
cd Target_Locker
# 1. set your username in kaggle/kernel-metadata.json ("id" and "dataset_sources")
cp notebooks/Kaggle_Target_Locker.ipynb kaggle/
kaggle kernels push -p kaggle --accelerator NvidiaTeslaT4        # NvidiaTeslaT4 = "GPU T4 x2"
kaggle kernels status <user>/target-locker                       # queued / running / complete / error
```

When a session is **complete**:

```bash
mkdir -p out && kaggle kernels output <user>/target-locker -p out   # downloads tl/ (status.json, results, report)
cat out/tl/status.json
```

Before the **next** session, add the previous output and the test data as inputs, then push again:

```json
"kernel_sources":  ["<user>/target-locker"],
"dataset_sources": ["<user>/uav123", "<user>/target-locker-testdata"]
```

```bash
kaggle kernels push -p kaggle --accelerator NvidiaTeslaT4
```

Repeat until `status.json` says `"all_done": true`. The final tables and figures are in `out/tl/results/report/`.

## Rules for the person running it

* Do not change `PROTOCOL` or `ABLATION_SUBSAMPLE` partway through. Every method must see the same videos.
* Do not delete `tl/results/runs`. Finished videos are skipped because their `*_meta.json` files exist.
* Exit code 3 from a step means "stopped at the deadline". It is not an error. The next session continues from there.
* A session that fails early still costs quota. Check `kaggle kernels status` after about 10 minutes.
* Only the LaSOT **train** split is used for training. Never point training at the test, LaSOT_ext or UAV20L data.
