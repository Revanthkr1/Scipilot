# Bumper-beam baseline report

Split fingerprint `6a8843168e18c9a6`. Source: `results/bumperbeam_v1_2026-11-10`.
Errors in mm. Mean over runs, ± std over runs (population std).

## Reproduction checks

- aggregates equal the notebook's saved values: **pass**
- headline numbers match the reference to 0.01: **pass**

## 1. Field error: mean node position error

| model | val (n=15) | test interp (n=7) | extrap thickness (n=16) | extrap pole (n=10) |
|---|---:|---:|---:|---:|
| knn_k2 | 3.25 ± 2.08 | 3.94 ± 1.79 | 8.75 ± 4.33 | 11.35 ± 3.91 |
| scipilot_mgn | 5.27 ± 1.69 | 5.68 ± 1.80 | 9.95 ± 1.95 | 9.13 ± 2.08 |
| physicsnemo_mgn | 5.34 ± 1.69 | 5.62 ± 1.70 | 9.08 ± 1.58 | 9.28 ± 2.33 |

Relative L2 error (mean over runs):

| model | val (n=15) | test interp (n=7) | extrap thickness (n=16) | extrap pole (n=10) |
|---|---:|---:|---:|---:|
| knn_k2 | 0.033 | 0.040 | 0.094 | 0.119 |
| scipilot_mgn | 0.060 | 0.055 | 0.137 | 0.097 |
| physicsnemo_mgn | 0.061 | 0.055 | 0.128 | 0.098 |

## 2. Paired comparison against `knn_k2`

Runs where the model beats the reference, two-sided sign test p-value, and the mean difference (model − reference, mm) with a 95% bootstrap interval. Negative = model better.

| model | val (n=15) | test interp (n=7) | extrap thickness (n=16) | extrap pole (n=10) |
|---|---:|---:|---:|---:|
| scipilot_mgn | 1/15, p=<0.001, +2.02 [+1.32, +2.63] | 1/7, p=0.125, +1.74 [+0.65, +2.91] | 5/16, p=0.210, +1.21 [-0.19, +2.55] | 7/10, p=0.344, -2.23 [-4.41, -0.01] |
| physicsnemo_mgn | 1/15, p=<0.001, +2.10 [+1.33, +2.74] | 1/7, p=0.125, +1.68 [+0.33, +3.04] | 5/16, p=0.210, +0.33 [-1.25, +1.80] | 8/10, p=0.109, -2.08 [-4.16, +0.04] |

## 3. Crash KPIs

Mean absolute error; in brackets the spread (std) of the true KPI over the set. An error close to the spread means the model tells designs apart no better than guessing the mean.

**max_crush_mm**

| model | val (n=15) | test interp (n=7) | extrap thickness (n=16) | extrap pole (n=10) |
|---|---:|---:|---:|---:|
| knn_k2 | 12.92 (28.71) | 15.17 (27.22) | 9.03 (12.93) | 12.76 (23.91) |
| scipilot_mgn | 25.79 (28.71) | 23.56 (27.22) | 41.78 (12.93) | 22.47 (23.91) |
| physicsnemo_mgn | 24.68 (28.71) | 24.56 (27.22) | 34.67 (12.93) | 25.18 (23.91) |

**rigid_body_max_travel_mm**

| model | val (n=15) | test interp (n=7) | extrap thickness (n=16) | extrap pole (n=10) |
|---|---:|---:|---:|---:|
| knn_k2 | 3.47 (24.86) | 2.46 (22.47) | 11.28 (8.09) | 16.95 (22.55) |
| scipilot_mgn | 24.29 (24.86) | 23.03 (22.47) | 42.50 (8.09) | 21.21 (22.55) |
| physicsnemo_mgn | 24.40 (24.86) | 24.85 (22.47) | 39.21 (8.09) | 21.77 (22.55) |

**rigid_body_final_speed_m_s**

| model | val (n=15) | test interp (n=7) | extrap thickness (n=16) | extrap pole (n=10) |
|---|---:|---:|---:|---:|
| knn_k2 | 0.06 (0.28) | 0.05 (0.28) | 0.08 (0.02) | 0.03 (0.04) |
| scipilot_mgn | 0.29 (0.28) | 0.27 (0.28) | 0.54 (0.02) | 0.34 (0.04) |
| physicsnemo_mgn | 0.32 (0.28) | 0.24 (0.28) | 0.55 (0.02) | 0.54 (0.04) |

**rebound_speed_m_s**

| model | val (n=15) | test interp (n=7) | extrap thickness (n=16) | extrap pole (n=10) |
|---|---:|---:|---:|---:|
| knn_k2 | 0.06 (0.28) | 0.04 (0.27) | 0.08 (0.02) | 0.03 (0.04) |
| scipilot_mgn | 0.29 (0.28) | 0.26 (0.27) | 0.54 (0.02) | 0.34 (0.04) |
| physicsnemo_mgn | 0.32 (0.28) | 0.24 (0.27) | 0.55 (0.02) | 0.54 (0.04) |

**energy_absorbed_J**

| model | val (n=15) | test interp (n=7) | extrap thickness (n=16) | extrap pole (n=10) |
|---|---:|---:|---:|---:|
| knn_k2 | 14.30 (83.82) | 12.02 (62.27) | 37.66 (11.85) | 11.10 (18.22) |
| scipilot_mgn | 83.34 (83.82) | 62.18 (62.27) | 182.20 (11.85) | 123.96 (18.22) |
| physicsnemo_mgn | 93.88 (83.82) | 58.97 (62.27) | 191.98 (11.85) | 177.44 (18.22) |

**Ranking agreement** (share of design pairs put in the right order; 1.0 = always picks the better design)

| model | KPI | val | test interp | extrap thickness | extrap pole |
|---|---|---:|---:|---:|---:|
| knn_k2 | max_crush_mm | 0.92 | 0.95 | 0.76 | 0.87 |
| knn_k2 | rigid_body_max_travel_mm | 0.93 | 0.90 | 0.71 | 0.87 |
| knn_k2 | energy_absorbed_J | 0.88 | 0.95 | 0.53 | 0.84 |
| scipilot_mgn | max_crush_mm | 0.57 | 0.67 | 0.86 | 0.62 |
| scipilot_mgn | rigid_body_max_travel_mm | 0.53 | 0.57 | 0.91 | 0.60 |
| scipilot_mgn | energy_absorbed_J | 0.64 | 0.57 | 0.56 | 0.53 |
| physicsnemo_mgn | max_crush_mm | 0.70 | 0.76 | 0.93 | 0.56 |
| physicsnemo_mgn | rigid_body_max_travel_mm | 0.50 | 0.57 | 0.90 | 0.60 |
| physicsnemo_mgn | energy_absorbed_J | 0.63 | 0.52 | 0.59 | 0.53 |

## 4. Worst runs (highest mean position error)

| model | val (n=15) | test interp (n=7) | extrap thickness (n=16) | extrap pole (n=10) |
|---|---:|---:|---:|---:|
| knn_k2 | Run128, Run195, Run105 | Run230, Run225, Run229 | Run142, Run183, Run190 | Run119, Run148, Run213 |
| scipilot_mgn | Run195, Run128, Run206 | Run229, Run230, Run227 | Run174, Run142, Run183 | Run148, Run172, Run179 |
| physicsnemo_mgn | Run128, Run195, Run201 | Run229, Run227, Run230 | Run174, Run142, Run183 | Run148, Run172, Run179 |

## 5. Gate 2 status (execution plan, model v0 targets)

Gate 2 passes with at least 6 of 8 targets met, and both the ranking and the rigid-travel targets must be among them. Uncertainty targets need an ensemble, so they read n/a for single models.

| target | knn_k2 | scipilot_mgn | physicsnemo_mgn |
|---|---|---|---|
| val field error ≤ 3.3 mm | ✅ 3.25 | ❌ 5.27 | ❌ 5.34 |
| interp field error ≤ 4.0 mm | ✅ 3.94 | ❌ 5.68 | ❌ 5.62 |
| thickness extrap field error ≤ 8.0 mm | ❌ 8.75 | ❌ 9.95 | ❌ 9.08 |
| pole extrap field error ≤ 8.5 mm | ❌ 11.4 | ❌ 9.13 | ❌ 9.28 |
| val KPI ranking ≥ 0.85 (worst of 3 KPIs) | ✅ 0.876 | ❌ 0.533 | ❌ 0.505 |
| val rigid-travel MAE ≤ 5 mm | ✅ 3.47 | ❌ 24.3 | ❌ 24.4 |
| 90% interval coverage 80–95% | n/a | n/a | n/a |
| worst 10% runs in top 20% σ ≥ 60% | n/a | n/a | n/a |
| **gate** | **fail** (4/8) | **fail** (0/8) | **fail** (0/8) |
