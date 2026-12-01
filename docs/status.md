# Status (2026-11-13)

> **Since then:** production is the single-window detector since 2026-11-27
> (`experiments/production_v3/run_switch.sh`, run `competition2019_v3`). Its
> models are the GitHub release `models-v2` of chirpdetector (2026-12-01), the
> defaults of chirpdetector 2.1.0. The rest of this page describes the state
> of 2026-11-13.

The v2 pipeline is finished: the libraries, the training data, the final
detector and decoder, their evaluations, the human benchmark, and the
production run over the 2019/2020 tube competition recordings
(`/mnt/data1/chirp_v2/detections/competition2019_v2_20261113/`: 50
recordings, none failed). The pretrained models are published as the GitHub
release `models-v1` of chirpdetector. Both packages are documented in
Markdown (`packages/*/docs/README.md`); the results with their reports are in the
[README](../README.md#results), every step to reproduce them in
[experiments/README.md](../experiments/README.md).

## What is final

| | final | where |
|---|---|---|
| chirp template library | v4, 13,548 templates (12,692 pass the default QC), fish-disjoint splits `splits_v1` | `$CHIRP_DATA/templates/v4` |
| background library | v2, 1,342 segments: inactive-period windows, v1 and v2 chirp screens, recording gate | `$CHIRP_DATA/background/v2`, `configs/background/v2.toml` |
| training scenes | train_v4: 3,000 one-minute hybrid scenes (seeds 5000-7999) | `$CHIRP_DATA/scenes/train_v4`, `configs/scenes/train_v4_*.toml` |
| detector dataset | sim_v4, 81,000 tiles (content sha256 `d65588ab3d02…`) | `$CHIRP_DATA/datasets/sim_v4` (trained from a fast-disk copy in `~/chirp_v2_fast`, moved to the data drive 2026-11-16) |
| detector | dual-head RT-DETRv2-r18, weights `9fcdef3c…`, epoch 16 | `$CHIRP_DATA/runs/dualhead_r18_sim_v4_r1/final/bundle`; release `models-v1` |
| box-only reference | YOLO26s, same data | `$CHIRP_DATA/runs/yolo26s_sim_v4_r1/final/bundle` |
| decoder | weights `c0801c56…`, on the dual-head's boxes; calibrated and raw estimates (the manuscript's chirp-parameter figure uses the calibrated ones). Since 2026-11-27 the calibration is refitted without template 1598 (octave error in template library v4; 61/1598/391 read 2× EODf): `chirpdetector train params-recalibrate`, same weights; the 2019 detections carry it via `experiments/production/recalibrate_params.py` (`*_recal1` runs, trial copies replaced). Library fix (octave QC flag, rebuild, retrain) after submission | `$CHIRP_DATA/params/runs/v4-dualhead-sim-v4-r2-recal1/bundle` (source: `.../v4-dualhead-sim-v4-r2/bundle`, release `models-v1`) |
| post-processing | harmonic copies and duplicates flagged; re-attribution automatic (on for the emitter head) | `chirpdetector.postprocess` |
| production config | store 0.05, operate 0.5, assignment 20 Hz at onset, 10-s track gaps | `configs/detect/competition2019_v2.toml` |
| default detector in code | `dualhead` (training config); YOLO26 is `type = "ultralytics-yolo"`; the pipeline defaults to the released models | chirpdetector `main` |

## Decisions

The decisions and their reasons are in [plan.md](plan.md) (1-24); in
short:

1. YOLO26 (AGPL) is acceptable as the first baseline.
2. The author hand-labels emitters with a dedicated tool.
3. Re-detection uses the 2020 production tracks.
4. The 2023 Label Studio labels are dropped.
5. Chirps in the simulator are real templates, not parametric models.
6. The long analysis window stays; shorter windows only as extra channels.
7. Boxes are each chirp's footprint, with visibility-based ignore regions.
8. Reproducing the v1 training set is not a goal.
9. v1 is tagged `paper-chirp-competition-v1` in both repositories.
10. Template handling follows the MSc thesis (baseline-relative, equalised, amplitude from the frequency trace).
11. Scenes are multichannel wav with annotated spectrograms.
12. Click removal becomes a preprocessing step if it leaves chirps intact.
13. Template library: keep the 320-440 Hz group, drop templates < 5 ms, harvest long chirps.
14. Scenes use real background segments (hybrid scenes).
15. Electrode spacing and reference are unknown; detection must not rely on positions or channel order.
16. Everything in physical units; any sampling rate.
17. Click removal always uses the electrode-coincidence guard (>= 9 electrodes).
18. Library v4: fish-first sampling, brief events cut, clean templates only.
19. The detector predicts box and emitter EODf (dual-head); no log-mel models.
20. Hybrid scenes only for training, selection and testing.
21. Background library v2: inactive period, two chirp screens, recording gate.
22. Fish-disjoint template splits; train_v4/sim_v4.
23. Final models: the dual-head detector and its decoder; YOLO26s as box-only reference.
24. Harmonic copies and duplicates are flagged and dropped after assignment, never silently.

## Open items

For the author:

- **Host the libraries.** gridtools needs the template library v4 (and the
  background library v2 for hybrid scenes) to simulate anything; both exist
  only on this machine. A stranger cannot run `gridtools sim run` until they
  are published (e.g. Zenodo), and the shipped scene config should then
  point to the published location. The author decided on 2026-11-13 to
  hold the template library back for now (it is derived from unpublished
  recordings).
- **The v1 -> v2 diff** per trial and fish (plan, goal 3 and phase P6) is not
  written yet; the production run it needs is complete.
- **Real emitter ground truth** does not exist; assignment accuracy and
  confidence are simulation numbers.
- **The released bundle's `metrics.json`** holds the evaluation on the 335
  original labels (precision 0.868); the 365-label numbers are in
  `$CHIRP_DATA/eval/real_labels_365`. Re-attaching would change the release
  zip and its checksum.
- **Front-end ablation.** Decision 6 asked whether the extra windows help;
  no ablation report was found among the run directories.
- **Reproducing P4-P6 from a fresh clone** (plan P7) is not tested. Both
  packages are released as `v2.0.0` (tags on GitHub, 2026-11-13);
  chirpdetector requires gridtools `v2.0.0`, and installing chirpdetector
  from GitHub pulls the pretrained models on first use. The docs are
  Markdown in each repository; the v1 `gh-pages` sites are deleted.

Found while documenting (not fixed; code behaviour):

- `chirpdetector run` can write a `candidates.csv` row with a negative
  `t_start_s` (a chirp in the first 0.1 s), which `label-emitters` refuses.
- `label-benchmark build` stores `--scenes` as given, so a relative path
  breaks the candidates file (the labeller resolves it against the file's
  directory). Absolute paths work.
- `chirpdetector render` prints the PNG name with `.00s.png` while the file
  is written without it (`Path.with_suffix` on a name containing `.00s`).
- `python -m gridtools.background review` fails on a library with no
  segments (no `review/index.html`).
- The `[optim]` defaults of the detector training config are tuned for
  YOLO26, now that the dual-head model is the default; the docs and the
  docstring point to `examples/train_dualhead.toml`.
- gridtools' shipped `default.toml` still uses background library v1 at
  `prob = 0.6`; the final data used v2 at `prob = 1.0`.
- Defaults that are paths of this machine: chirpdetector `[run] out`,
  `label-emitters --out`/`--labeler`, `label-summary`, `evaluate params
  --library`/`--recordings`, `data build-real` (the four recordings);
  gridtools `[chirps] library`, `[background] library`, `sim run --out`,
  `sim compare --calibration`, the background source roots.
- Resuming a dual-head fit (`[model] resume`) leaves the EMA model at the
  default `emitter_unit = 1.0` (found 2026-11-25, front-end ablation
  revisited): `_dualhead_engine.fit` builds the model and `ModelEMA` (a deep
  copy) before `_load_state` restores the unit (205/224 = 0.9152), and sets it
  on the model only. The EMA is validated and exported, so after a resume the
  logged emitter MAE / assignment / fitness, the best-epoch choice and every
  exported checkpoint decode the emitter offset 1.093x too large (val MAE
  2.9 -> 5.2 Hz, assignment 0.91 -> 0.83); training itself is unaffected.
  Fix: `ema.ema.emitter_unit = model.emitter_unit` after `_load_state` (or
  build the EMA after it). Workaround used:
  `experiments/ablation_scenarios/make_bc_bundles.py` (repairs the field in
  per-epoch snapshots).
