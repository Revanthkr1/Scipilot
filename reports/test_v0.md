# Model v0 on the frozen test sets

Split fingerprint `6a8843168e18c9a6`. Source: `/kaggle/working/eval_v0`.
Errors in mm. Mean over runs, ± std over runs (population std).

## Reproduction checks

- aggregates equal the notebook's saved values: **pass**

## 1. Field error: mean node position error

| model | val (n=15) | test interp (n=7) | extrap thickness (n=16) | extrap pole (n=10) |
|---|---:|---:|---:|---:|
| knn_k2 | 3.25 ± 2.08 | 3.94 ± 1.79 | 8.75 ± 4.33 | 11.35 ± 3.91 |
| scipilot_mgn | 5.27 ± 1.69 | 5.68 ± 1.80 | 9.95 ± 1.95 | 9.13 ± 2.08 |
| physicsnemo_mgn | 5.34 ± 1.69 | 5.62 ± 1.70 | 9.08 ± 1.58 | 9.28 ± 2.33 |
| v0_s0_noret | 2.45 ± 0.46 | 3.11 ± 1.15 | 3.03 ± 0.66 | 6.21 ± 1.43 |
| v0_s1_noret | 2.18 ± 0.36 | 2.79 ± 1.61 | 2.82 ± 0.58 | 6.07 ± 1.55 |
| v0_s2_noret | 2.40 ± 0.32 | 3.01 ± 1.27 | 2.85 ± 0.54 | 5.66 ± 1.43 |
| v0_ensemble | 2.18 ± 0.36 | 2.81 ± 1.38 | 2.76 ± 0.59 | 5.77 ± 1.44 |

Relative L2 error (mean over runs):

| model | val (n=15) | test interp (n=7) | extrap thickness (n=16) | extrap pole (n=10) |
|---|---:|---:|---:|---:|
| knn_k2 | 0.033 | 0.040 | 0.094 | 0.119 |
| scipilot_mgn | 0.060 | 0.055 | 0.137 | 0.097 |
| physicsnemo_mgn | 0.061 | 0.055 | 0.128 | 0.098 |
| v0_s0_noret | 0.023 | 0.028 | 0.031 | 0.061 |
| v0_s1_noret | 0.021 | 0.026 | 0.029 | 0.061 |
| v0_s2_noret | 0.022 | 0.027 | 0.029 | 0.058 |
| v0_ensemble | 0.021 | 0.026 | 0.028 | 0.058 |

## 2. Paired comparison against `knn_k2`

Runs where the model beats the reference, two-sided sign test p-value, and the mean difference (model − reference, mm) with a 95% bootstrap interval. Negative = model better.

| model | val (n=15) | test interp (n=7) | extrap thickness (n=16) | extrap pole (n=10) |
|---|---:|---:|---:|---:|
| scipilot_mgn | 1/15, p=<0.001, +2.02 [+1.32, +2.63] | 1/7, p=0.125, +1.74 [+0.65, +2.91] | 5/16, p=0.210, +1.21 [-0.19, +2.55] | 7/10, p=0.344, -2.23 [-4.41, -0.01] |
| physicsnemo_mgn | 1/15, p=<0.001, +2.10 [+1.33, +2.74] | 1/7, p=0.125, +1.68 [+0.33, +3.04] | 5/16, p=0.210, +0.33 [-1.25, +1.80] | 8/10, p=0.109, -2.08 [-4.16, +0.04] |
| v0_s0_noret | 9/15, p=0.607, -0.80 [-1.84, +0.11] | 5/7, p=0.453, -0.83 [-1.47, -0.17] | 16/16, p=<0.001, -5.71 [-7.76, -3.81] | 9/10, p=0.021, -5.14 [-6.97, -3.21] |
| v0_s1_noret | 9/15, p=0.607, -1.07 [-2.19, -0.10] | 6/7, p=0.125, -1.14 [-1.56, -0.62] | 16/16, p=<0.001, -5.93 [-7.98, -3.99] | 9/10, p=0.021, -5.28 [-7.25, -3.22] |
| v0_s2_noret | 9/15, p=0.607, -0.85 [-1.96, +0.12] | 6/7, p=0.125, -0.93 [-1.47, -0.30] | 16/16, p=<0.001, -5.90 [-7.94, -3.97] | 9/10, p=0.021, -5.70 [-7.66, -3.65] |
| v0_ensemble | 10/15, p=0.302, -1.07 [-2.16, -0.13] | 6/7, p=0.125, -1.12 [-1.63, -0.51] | 16/16, p=<0.001, -5.98 [-8.01, -4.07] | 9/10, p=0.021, -5.58 [-7.53, -3.53] |

## 3. Crash KPIs

Mean absolute error; in brackets the spread (std) of the true KPI over the set. An error close to the spread means the model tells designs apart no better than guessing the mean.

**max_crush_mm**

| model | val (n=15) | test interp (n=7) | extrap thickness (n=16) | extrap pole (n=10) |
|---|---:|---:|---:|---:|
| knn_k2 | 12.92 (28.71) | 15.17 (27.22) | 9.03 (12.93) | 12.76 (23.91) |
| scipilot_mgn | 25.79 (28.71) | 23.55 (27.22) | 41.78 (12.93) | 22.47 (23.91) |
| physicsnemo_mgn | 24.68 (28.71) | 24.56 (27.22) | 34.67 (12.93) | 25.18 (23.91) |
| v0_s0_noret | 1.76 (28.71) | 1.41 (27.22) | 3.29 (12.93) | 18.35 (23.91) |
| v0_s1_noret | 1.68 (28.71) | 1.86 (27.22) | 4.36 (12.93) | 19.07 (23.91) |
| v0_s2_noret | 2.42 (28.71) | 2.67 (27.22) | 1.86 (12.93) | 16.10 (23.91) |
| v0_ensemble | 2.63 (28.71) | 2.99 (27.22) | 1.98 (12.93) | 20.07 (23.91) |

**rigid_body_max_travel_mm**

| model | val (n=15) | test interp (n=7) | extrap thickness (n=16) | extrap pole (n=10) |
|---|---:|---:|---:|---:|
| knn_k2 | 3.47 (24.86) | 2.46 (22.47) | 11.28 (8.09) | 16.95 (22.55) |
| scipilot_mgn | 24.29 (24.86) | 23.03 (22.47) | 42.50 (8.09) | 21.21 (22.55) |
| physicsnemo_mgn | 24.40 (24.86) | 24.85 (22.47) | 39.21 (8.09) | 21.77 (22.55) |
| v0_s0_noret | 0.93 (24.86) | 0.92 (22.47) | 2.50 (8.09) | 5.25 (22.55) |
| v0_s1_noret | 0.59 (24.86) | 0.38 (22.47) | 2.45 (8.09) | 3.79 (22.55) |
| v0_s2_noret | 0.66 (24.86) | 0.37 (22.47) | 1.82 (8.09) | 3.14 (22.55) |
| v0_ensemble | 0.58 (24.86) | 0.36 (22.47) | 2.12 (8.09) | 4.05 (22.55) |

**rigid_body_final_speed_m_s**

| model | val (n=15) | test interp (n=7) | extrap thickness (n=16) | extrap pole (n=10) |
|---|---:|---:|---:|---:|
| knn_k2 | 0.06 (0.28) | 0.05 (0.28) | 0.08 (0.02) | 0.03 (0.04) |
| scipilot_mgn | 0.29 (0.28) | 0.27 (0.28) | 0.54 (0.02) | 0.34 (0.04) |
| physicsnemo_mgn | 0.32 (0.28) | 0.24 (0.28) | 0.55 (0.02) | 0.54 (0.04) |
| v0_s0_noret | 0.03 (0.28) | 0.04 (0.28) | 0.04 (0.02) | 0.11 (0.04) |
| v0_s1_noret | 0.05 (0.28) | 0.04 (0.28) | 0.09 (0.02) | 0.07 (0.04) |
| v0_s2_noret | 0.06 (0.28) | 0.04 (0.28) | 0.05 (0.02) | 0.06 (0.04) |
| v0_ensemble | 0.04 (0.28) | 0.04 (0.28) | 0.03 (0.02) | 0.07 (0.04) |

**rebound_speed_m_s**

| model | val (n=15) | test interp (n=7) | extrap thickness (n=16) | extrap pole (n=10) |
|---|---:|---:|---:|---:|
| knn_k2 | 0.06 (0.28) | 0.04 (0.27) | 0.08 (0.02) | 0.03 (0.04) |
| scipilot_mgn | 0.29 (0.28) | 0.26 (0.27) | 0.54 (0.02) | 0.34 (0.04) |
| physicsnemo_mgn | 0.32 (0.28) | 0.24 (0.27) | 0.55 (0.02) | 0.54 (0.04) |
| v0_s0_noret | 0.03 (0.28) | 0.04 (0.27) | 0.05 (0.02) | 0.25 (0.04) |
| v0_s1_noret | 0.05 (0.28) | 0.04 (0.27) | 0.09 (0.02) | 0.15 (0.04) |
| v0_s2_noret | 0.06 (0.28) | 0.04 (0.27) | 0.06 (0.02) | 0.14 (0.04) |
| v0_ensemble | 0.04 (0.28) | 0.04 (0.27) | 0.05 (0.02) | 0.18 (0.04) |

**energy_absorbed_J**

| model | val (n=15) | test interp (n=7) | extrap thickness (n=16) | extrap pole (n=10) |
|---|---:|---:|---:|---:|
| knn_k2 | 14.30 (83.81) | 12.04 (62.27) | 37.66 (11.81) | 11.14 (18.21) |
| scipilot_mgn | 83.32 (83.81) | 62.18 (62.27) | 182.20 (11.81) | 123.95 (18.21) |
| physicsnemo_mgn | 93.86 (83.81) | 58.96 (62.27) | 191.97 (11.81) | 177.43 (18.21) |
| v0_s0_noret | 11.19 (83.81) | 13.49 (62.27) | 19.28 (11.81) | 55.04 (18.21) |
| v0_s1_noret | 15.60 (83.81) | 14.91 (62.27) | 47.26 (11.81) | 34.70 (18.21) |
| v0_s2_noret | 20.09 (83.81) | 12.55 (62.27) | 21.60 (11.81) | 26.76 (18.21) |
| v0_ensemble | 14.81 (83.81) | 13.59 (62.27) | 17.16 (11.81) | 32.85 (18.21) |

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
| v0_s0_noret | max_crush_mm | 0.95 | 1.00 | 0.96 | 0.96 |
| v0_s0_noret | rigid_body_max_travel_mm | 0.99 | 1.00 | 0.96 | 0.89 |
| v0_s0_noret | energy_absorbed_J | 0.91 | 1.00 | 0.53 | 0.40 |
| v0_s1_noret | max_crush_mm | 0.99 | 1.00 | 0.95 | 1.00 |
| v0_s1_noret | rigid_body_max_travel_mm | 0.98 | 1.00 | 0.97 | 0.91 |
| v0_s1_noret | energy_absorbed_J | 0.93 | 1.00 | 0.58 | 0.53 |
| v0_s2_noret | max_crush_mm | 0.99 | 1.00 | 0.95 | 0.93 |
| v0_s2_noret | rigid_body_max_travel_mm | 0.99 | 1.00 | 0.97 | 0.89 |
| v0_s2_noret | energy_absorbed_J | 0.91 | 1.00 | 0.57 | 0.11 |
| v0_ensemble | max_crush_mm | 0.97 | 1.00 | 0.97 | 0.98 |
| v0_ensemble | rigid_body_max_travel_mm | 0.99 | 1.00 | 0.97 | 0.89 |
| v0_ensemble | energy_absorbed_J | 0.93 | 1.00 | 0.57 | 0.29 |

## 4. Worst runs (highest mean position error)

| model | val (n=15) | test interp (n=7) | extrap thickness (n=16) | extrap pole (n=10) |
|---|---:|---:|---:|---:|
| knn_k2 | Run128, Run195, Run105 | Run230, Run225, Run229 | Run142, Run183, Run190 | Run119, Run148, Run213 |
| scipilot_mgn | Run195, Run128, Run206 | Run229, Run230, Run227 | Run174, Run142, Run183 | Run148, Run172, Run179 |
| physicsnemo_mgn | Run128, Run195, Run201 | Run229, Run227, Run230 | Run174, Run142, Run183 | Run148, Run172, Run179 |
| v0_s0_noret | Run188, Run128, Run184 | Run230, Run228, Run229 | Run220, Run174, Run127 | Run148, Run119, Run185 |
| v0_s1_noret | Run184, Run201, Run192 | Run230, Run225, Run228 | Run220, Run174, Run208 | Run148, Run172, Run185 |
| v0_s2_noret | Run128, Run201, Run184 | Run230, Run227, Run228 | Run220, Run174, Run208 | Run148, Run172, Run185 |
| v0_ensemble | Run188, Run184, Run201 | Run230, Run228, Run225 | Run220, Run174, Run208 | Run148, Run172, Run185 |

## 5. Gate 2 status (execution plan, model v0 targets)

Gate 2 passes with at least 6 of 8 targets met, and both the ranking and the rigid-travel targets must be among them. Uncertainty targets need an ensemble, so they read n/a for single models.

| target | knn_k2 | scipilot_mgn | physicsnemo_mgn | v0_s0_noret | v0_s1_noret | v0_s2_noret | v0_ensemble |
|---|---|---|---|---|---|---|---|
| val field error ≤ 3.3 mm | ✅ 3.25 | ❌ 5.27 | ❌ 5.34 | ✅ 2.45 | ✅ 2.18 | ✅ 2.4 | ✅ 2.18 |
| interp field error ≤ 4.0 mm | ✅ 3.94 | ❌ 5.68 | ❌ 5.62 | ✅ 3.11 | ✅ 2.79 | ✅ 3.01 | ✅ 2.81 |
| thickness extrap field error ≤ 8.0 mm | ❌ 8.75 | ❌ 9.95 | ❌ 9.08 | ✅ 3.03 | ✅ 2.82 | ✅ 2.85 | ✅ 2.76 |
| pole extrap field error ≤ 8.5 mm | ❌ 11.4 | ❌ 9.13 | ❌ 9.28 | ✅ 6.21 | ✅ 6.07 | ✅ 5.66 | ✅ 5.77 |
| val KPI ranking ≥ 0.85 (worst of 3 KPIs) | ✅ 0.876 | ❌ 0.533 | ❌ 0.505 | ✅ 0.914 | ✅ 0.933 | ✅ 0.914 | ✅ 0.933 |
| val rigid-travel MAE ≤ 5 mm | ✅ 3.47 | ❌ 24.3 | ❌ 24.4 | ✅ 0.925 | ✅ 0.592 | ✅ 0.661 | ✅ 0.583 |
| 90% interval coverage 80–95% | n/a | n/a | n/a | n/a | n/a | n/a | ❌ 0.773 |
| worst 10% runs in top 20% σ ≥ 60% | n/a | n/a | n/a | n/a | n/a | n/a | ✅ 1 |
| **gate** | **fail** (4/8) | **fail** (0/8) | **fail** (0/8) | **PASS** (6/8) | **PASS** (6/8) | **PASS** (6/8) | **PASS** (7/8) |