# SciPilot

Crash-simulation surrogates built on one solver-independent data format. This repository holds the
canonical crash schema, solver adapters (curated VTP, OpenRadioss decks), run-level splits, field and
engineering metrics, baselines and MeshGraphNet models, plus the first benchmark results on the
OpenRadioss bumper beam.

Status: Milestone 1 of the execution plan (foundation). The next model, v0, adds a rigid-motion head,
retrieval of nearest training runs and an ensemble for uncertainty.

## Layout

```
scipilot/
  core/            units (kg-mm-ms), paths
  schemas/         CrashCase: the one format every adapter produces
  ingestion/       adapter contract, bumper-beam VTP adapter, OpenRadioss deck parser, deck-to-mesh mapping
  preprocessing/   run-level splits, typed graph (mesh, rigid, joint edges), rigidity test, packing
  validation/      field metrics, crash KPIs, ranking agreement
  physics_ai/      baselines (zero motion, mean field, parameter kNN), MeshGraphNet, data, training
scripts/           kaggle_fetch_bumperbeam.py: pinned, checksum-verified download of the bumper-beam data
notebooks/         the Kaggle notebook that produced the November results
results/           result files of each benchmark run
tests/             unit tests (synthetic inputs only)
train_bumperbeam.py  command-line training entry point
```

## Install and test

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build on GPU machines
pip install -e ".[dev]"
pytest                                  # 58 tests, under 30 s on a CPU
```

PhysicsNeMo is optional (`pip install -e ".[physicsnemo]"`); it is imported only when its model is used.

## Where data and outputs go

Set `SCIPILOT_WORK` to a working folder (default `/kaggle/working`, so the Kaggle notebook runs
unchanged):

```bash
export SCIPILOT_WORK=$HOME/scipilot_work
python scripts/kaggle_fetch_bumperbeam.py --out $SCIPILOT_WORK/bumperbeam
```

Raw data, packed arrays and checkpoints are never committed (see `.gitignore`).

## Running on Kaggle

1. Settings: Accelerator GPU T4 x2, Internet on.
2. In a cell: `!git clone https://github.com/<you>/scipilot.git && pip install -e scipilot`
3. Run the notebook in `notebooks/` or call `train_bumperbeam.py` directly.

## Results: bumper beam, 10 November 2026

Data: 131 OpenRadioss runs (shell thickness 1.2-2.0 mm, pole offset -500 to +500 mm), 83 training runs,
split fingerprint `6a8843168e18c9a6`. Metric: mean node position error (mm) over all real nodes, frames
10-100 ms. Full numbers in `results/bumperbeam_v1_2026-11-10/`.

| Set | kNN (k = 2) | MeshGraphNet (ours) | MeshGraphNet (PhysicsNeMo) |
| --- | --- | --- | --- |
| Validation (15 runs) | **3.25** | 5.27 | 5.34 |
| In-range test (7) | **3.94** | 5.68 | 5.62 |
| Thickness extrapolation (16) | **8.75** | 9.95 | 9.08 |
| Pole extrapolation (10) | 11.35 | **9.13** | 9.28 |

Engineering KPIs on validation (mean absolute error; spread = standard deviation of the true values):

| KPI | kNN | MeshGraphNet (ours) | Spread |
| --- | --- | --- | --- |
| Max crush (mm) | 12.9 | 25.8 | 28.7 |
| Rigid-body travel (mm) | 3.5 | 24.3 | 24.9 |
| Energy absorbed (J) | 14 | 83 | 84 |
| Design-ranking agreement | 0.88-0.93 | 0.53-0.64 | (0.5 = chance) |

Findings:

- kNN is better inside the training range (MeshGraphNet better on 1 of 15 validation runs, sign test
  p = 0.001). The MeshGraphNet's edge in pole extrapolation (7 of 10 runs) is not significant (p = 0.34).
- The MeshGraphNet's KPI errors are as large as the real differences between designs: it does not
  learn the rigid-body motion, so it cannot rank designs. This motivates the separate rigid-motion head
  in model v0.
- One seed only; differences between the two MeshGraphNets are within noise.

## Evaluation harness

`scipilot/eval/` turns per-run results into one report: field error, paired sign
tests against the kNN baseline, crash-KPI errors against the spread of the truth,
ranking agreement, worst runs, and Gate 2 status from the execution plan.

```bash
# from saved result files (works anywhere, no data needed)
python -m scipilot.eval.harness --results results/bumperbeam_v1_2026-11-10 \
    --splits splits/bumperbeam_v0.1.json \
    --reference results/bumperbeam_v1_2026-11-10/reference_numbers.json \
    --out reports/baseline_v1.md

# from raw predictions and checkpoints (Kaggle, needs the bumper data)
python scripts/eval_bumperbeam.py --out $SCIPILOT_WORK/scipilot/artifacts/eval_v1 \
    --reference results/bumperbeam_v1_2026-11-10/reference_numbers.json
```

- `splits/bumperbeam_v0.1.json` is frozen (fingerprint `6a8843168e18c9a6`). The
  harness refuses a split file whose fingerprint does not match its contents, and
  refuses results scored on any other runs.
- The command exits with code 1 if a reproduction check fails, so CI catches drift.
- Checked on Kaggle on 13 Dec 2026 from the saved checkpoints (torch 2.11.0+cu130): every
  field error and every kNN number reproduced to 0.01. One neural KPI moved by 0.0105 mm
  (GPU fp16 scatter-add is not bit-for-bit repeatable), so neural KPIs use a 0.05 tolerance.
- If `bumperbeam_disp_v1.npy` is lost, `scripts/rebuild_disp_bumperbeam.py` rebuilds it from
  the VTPs and refuses to save unless it matches the saved description and baseline score.
- Current report: [`reports/baseline_v1.md`](reports/baseline_v1.md). No model passes
  Gate 2 yet: kNN meets 4 of 8 targets, both MeshGraphNets meet 0.

## Solver runs and shards (Milestone 1, week 3)

**Solver.** Siemens shut down OpenRadioss on 1 Oct 2026 and removed its GitHub repository.
We use **OpenCourant**, the community continuation (same code, AGPLv3), pinned to build
`latest-20261011` with its published SHA-256 (`scripts/kaggle_openradioss_run.py`).

- `scipilot/solver/radioss_edit.py` writes a design into the starter deck (beam thickness on
  properties 2 and 7, pole moved along y). For Run100 exactly 4 deck lines change.
- `scipilot/ingestion/radioss_timehistory.py` reads `T01.csv` (named DEF variables; forces are
  stored as impulses) and the engine log, and runs the QA gate: normal termination, energy
  error < 5 %, hourglass < 10 % of internal energy, added mass < 2 %.
- **Run100 rerun (13 Dec 2026, Kaggle CPU, 4 threads):** 780 s wall, 0.87 core-hours,
  100,001 cycles. QA: energy error 0.3 %, hourglass 0 %, added mass 0.02 % (pass). Mean node
  displacement difference from the published run: 0.006 mm at 10 ms, about 0.14 mm at 100 ms.
  Summary: [`results/openradioss_run100_2026-12-13.json`](results/openradioss_run100_2026-12-13.json).

**Shards.** `scipilot/data/shards.py` stores every dataset the same way: Zarr v3 shards plus a
manifest with licence, units, splits and the measured error of each field's codec.
`scripts/convert_bumperbeam_shards.py` wrote the bumper beam as 131 cases in 9 shards
(151 MB); worst displacement difference from the source: 0.0029 mm (limit 0.01 mm).

`scripts/convert_zenodo_shards.py` reads the Zenodo crash-box workbook (record 22025565,
CC BY 4.0; 96 tubes = 6 cross-section codes x 16 thicknesses 1.0-2.5 mm): energy and
displacement curves plus KPIs (peak displacement and energy, rebound, mean crush force).
The two off-grid rows per simulation are exact peaks; simulation 78's displacement peak row
contradicts its curve, so the curve maximum is used and a warning is stored with the case.
Units are not stated in the file (ms, J, mm assumed). Frozen split
`splits/zenodo_crashbox_v0.1.json` (fingerprint `6194b440251a7b71`): 64 train, 11 val,
6 thickness extrapolation (2.5 mm), 15 unseen cross-section (shape code 5). Shards: 5.4 MB.

**Gate 1: passed (13 Dec 2026).** Tests green ✅ · harness reproduces 10 Nov ✅ · bumper
shards ✅ · Zenodo shards ✅ · one solver run timed ✅.

## Model v0 (Milestone 2, week 4)

`scipilot/model/`: about 14M parameters. Prediction = rigid-body motion r(t) + deformation d(x, t).
- `geometry.py`: patches of ~64 nodes that never cross a part; 8 nearest patches per node;
  spot welds and rigid-body groups.
- `v0.py`: patch tokens (PointNet per patch) and context tokens (parts, welds, rigid body, load);
  trunk of 8 blocks, width 256 (Transolver physics attention, 64 slices, + cross-attention to
  context); rigid-motion head; field decoder (local attention to 8 patches, then time FiLM).
  Both heads are exactly zero at t = 0.
- `train_v0.py`: rigid/deformation split, per-axis target scales, importance sampling of query
  nodes, AdamW + warm-up + cosine, fp16 on GPU, full-mesh evaluation in mm.
- `scripts/overfit_v0.py`: Kaggle check: memorise 1 run (< 1.0 mm) then 8 runs (< 2.0 mm).
  Passed for 8 runs (1.80 mm) on 13 Dec after 5 rounds: one shared target scale, 4 runs per step,
  free-flight rigid motion, learning rate 1e-3 ([`results/v0_overfit_2026-12-13.json`](results/v0_overfit_2026-12-13.json)).
- `retrieval.py` (week 5): the 2 nearest training runs in scaled design space (never itself);
  their per-patch deformation histories and rigid-motion curves become context tokens.
- `scripts/train_v0.py` (week 5): 83 training runs, validation every 1000 steps keeps `best.pt`,
  resumes from `last.pt` after a cut-off, reports val field error, KPI errors and ranking next to kNN.

## Data licence

The bumper-beam generator deck is CC BY-NC 4.0 (Altair Engineering) and the dataset card declares no
licence: results and models trained on it are for non-commercial research only.
