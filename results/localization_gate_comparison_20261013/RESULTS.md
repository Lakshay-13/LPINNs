# Four-way RL-PINN localization-gate comparison

Completed: 2026-10-13 03:45 IST. All four methods use the same ten seeds and checkpoints at 100k, 500k, 1M, and 3M. The single learned Gaussian (K=1) and affine sigmoid are loaded from their paired reference campaign; nonlinear and sparse nonlinear gates use their saved runs. The prior coverage-2 sparse run is excluded.

All neural-gate arms produce a separate B×16 gate for each of the six field networks and potential network V, then multiply it into that network's first hidden activations. The affine arm uses Dense(P,16)→sigmoid; the nonlinear arms use Dense(P,32)→tanh→Dense(32,16)→sigmoid. The sparse arm adds soft penalties with activity budget 0.5 and coverage floor 5: 100×mean_j relu(mean_x(G[x,j])−0.5)² and 100×mean_x relu(5−sum_j G[x,j])². It is trained end-to-end with the original RL-PINN losses.

## Combined figures

![Four-method checkpoint metrics](fourway_metric_trajectories.png)

![Four-method validation loss](fourway_validation_loss.png)

The validation-loss x-axis is linear in optimizer epochs. The saved curve points are the 50-epoch warm-up and 100k, 500k, 1M, and 3M validation checkpoints; y is logarithmic to show the full loss range. Per-iteration optimizer training losses were not recorded.

![Four-method elapsed time](fourway_runtime.png)

![Four-method paired potential curves](fourway_potential_curves.png)

![Final 3M potential predictions with both domain RMSEs](three_m_potential_predictions.png)

![Final 3M gate activation heatmaps](three_m_gate_activation_heatmaps.png)

For an easier per-seed view with one row per first-layer neuron, see the [10 seed-specific neuron gate maps](per_seed_neuron_maps_3m/README.md).

![Final 3M validation-MSE trajectory with linear iteration axis](three_m_validation_mse_trajectory.png)

![Sparse gate constraint diagnostics](sparse_constraint_diagnostics_3m.png)

![Sparse gate probability profiles](sparse_gate_profiles_3m.png)

![Paired sparse minus previous method comparisons](sparse_paired_differences.png)

Potential predictions were reconstructed from all saved checkpoints. The maximum absolute difference between reconstructed and recorded current potential RMSE was 1.64e-07.

The thin potential curves are individual seeds; the bold curve is the mean prediction and the dashed curve is theory. The 3M potential figure reports both per-seed RMSE over φ∈[0,1.8] and over φ∈[0,1.6]. The activation heatmap shows each of the 16 first-layer gate probabilities over the coordinate domain for every seed/network. The loss figure connects the saved validation-MSE checkpoints, including the 50-epoch warm-up point; optimizer-epoch x is linear and MSE y is logarithmic. Per-iteration optimizer training losses were not recorded, so no dense trace is interpolated.

## 3M potential RMSE by domain (mean ± sample SD, n=10)

RMSE is computed per seed from the saved 100-point potential curve, then summarized across the ten matched seeds. The [0,1.6] calculation includes 89 grid points and includes φ=1.6.

| Method | RMSE φ∈[0,1.8] | RMSE φ∈[0,1.6] |
|---|---:|---:|
| Single Gaussian (K=1) | 2.810 ± 0.696 | 0.760 ± 0.450 |
| Affine sigmoid | 1.849 ± 0.096 | 0.509 ± 0.060 |
| Nonlinear sigmoid | 1.800 ± 0.015 | 0.343 ± 0.068 |
| Sparse nonlinear .5/5 | 1.791 ± 0.020 | 0.487 ± 0.042 |

## Results (mean ± sample SD, n=10)

Lower is better. The win-count columns compare the sparse arm against each earlier method on matched seeds.

| Epoch | Metric | Single Gaussian (K=1) | Affine sigmoid | Nonlinear sigmoid | Sparse nonlinear | Sparse lower than K=1 / affine / nonlinear |
|---:|---|---:|---:|---:|---:|---:|
| 100k | Potential RMSE, current | 1.544 ± 0.247 | 2.520 ± 0.749 | 1.670 ± 0.043 | 1.926 ± 0.293 | 2/10 / 8/10 / 3/10 |
| 100k | Potential RMSE, best-so-far | 1.544 ± 0.247 | 2.520 ± 0.749 | 1.670 ± 0.043 | 1.926 ± 0.293 | 2/10 / 8/10 / 3/10 |
| 100k | Validation MSE, current | 9.678e-04 ± 3.70e-04 | 2.224e-03 ± 7.91e-04 | 4.528e-04 ± 1.02e-04 | 1.421e-03 ± 4.21e-04 | 4/10 / 9/10 / 0/10 |
| 100k | Validation MSE, best-so-far | 9.676e-04 ± 3.69e-04 | 2.220e-03 ± 7.95e-04 | 4.525e-04 ± 1.04e-04 | 1.421e-03 ± 4.21e-04 | 4/10 / 9/10 / 0/10 |
| 500k | Potential RMSE, current | 2.481 ± 0.856 | 1.742 ± 0.117 | 1.829 ± 0.013 | 1.724 ± 0.042 | 10/10 / 5/10 / 10/10 |
| 500k | Potential RMSE, best-so-far | 2.481 ± 0.856 | 1.742 ± 0.117 | 1.829 ± 0.013 | 1.724 ± 0.042 | 10/10 / 5/10 / 10/10 |
| 500k | Validation MSE, current | 1.703e-04 ± 6.36e-05 | 4.151e-04 ± 9.59e-05 | 1.079e-04 ± 2.68e-05 | 3.271e-04 ± 1.82e-04 | 1/10 / 8/10 / 0/10 |
| 500k | Validation MSE, best-so-far | 1.700e-04 ± 6.37e-05 | 4.157e-04 ± 9.66e-05 | 1.079e-04 ± 2.68e-05 | 2.597e-04 ± 4.93e-05 | 1/10 / 10/10 / 0/10 |
| 1M | Potential RMSE, current | 2.850 ± 0.971 | 1.798 ± 0.092 | 1.831 ± 0.015 | 1.785 ± 0.028 | 10/10 / 4/10 / 9/10 |
| 1M | Potential RMSE, best-so-far | 2.850 ± 0.971 | 1.798 ± 0.092 | 1.831 ± 0.015 | 1.785 ± 0.028 | 10/10 / 4/10 / 9/10 |
| 1M | Validation MSE, current | 8.889e-05 ± 2.50e-05 | 2.628e-04 ± 4.57e-05 | 9.241e-05 ± 8.17e-05 | 1.548e-04 ± 5.05e-05 | 1/10 / 9/10 / 1/10 |
| 1M | Validation MSE, best-so-far | 8.845e-05 ± 2.52e-05 | 2.600e-04 ± 4.36e-05 | 6.301e-05 ± 1.89e-05 | 1.407e-04 ± 2.58e-05 | 1/10 / 10/10 / 0/10 |
| 3M | Potential RMSE, current | 2.810 ± 0.696 | 1.849 ± 0.096 | 1.800 ± 0.015 | 1.791 ± 0.020 | 10/10 / 7/10 / 5/10 |
| 3M | Potential RMSE, best-so-far | 2.810 ± 0.696 | 1.848 ± 0.095 | 1.800 ± 0.015 | 1.791 ± 0.020 | 10/10 / 7/10 / 5/10 |
| 3M | Validation MSE, current | 3.606e-05 ± 5.57e-06 | 1.439e-04 ± 4.98e-05 | 1.898e-05 ± 6.10e-06 | 5.191e-05 ± 9.95e-06 | 1/10 / 10/10 / 0/10 |
| 3M | Validation MSE, best-so-far | 3.605e-05 ± 5.57e-06 | 1.228e-04 ± 1.97e-05 | 1.896e-05 ± 6.09e-06 | 5.190e-05 ± 9.94e-06 | 1/10 / 10/10 / 0/10 |

## Does the sparse gate perform better?

At 3M, the best ten-seed mean potential RMSE is Sparse nonlinear .5/5 (1.791).
Sparse minus Single Gaussian (K=1): mean paired difference -1.019, 95% paired t interval [-1.509, -0.529], sparse lower in 10/10 seeds.
Sparse minus Affine sigmoid: mean paired difference -0.058, 95% paired t interval [-0.125, 0.010], sparse lower in 7/10 seeds.
Sparse minus Nonlinear sigmoid: mean paired difference -0.009, 95% paired t interval [-0.028, 0.011], sparse lower in 5/10 seeds.

At 3M, the best ten-seed mean legacy validation MSE is Nonlinear sigmoid (1.898e-05).
Sparse minus Single Gaussian (K=1): mean paired difference 1.585e-05, 95% paired t interval [5.528e-06, 2.617e-05], sparse lower in 1/10 seeds.
Sparse minus Affine sigmoid: mean paired difference -9.195e-05, 95% paired t interval [-1.242e-04, -5.974e-05], sparse lower in 10/10 seeds.
Sparse minus Nonlinear sigmoid: mean paired difference 3.293e-05, 95% paired t interval [2.449e-05, 4.137e-05], sparse lower in 0/10 seeds.

A lower mean alone is not enough to call a winner; inspect the paired intervals and both metrics. Potential RMSE and legacy validation MSE can disagree. These four arms do not include an ungated control, so they do not establish whether localization beats the baseline PINN.

## Where each method shines

- **100k:** Potential RMSE, current: Single Gaussian (K=1); Potential RMSE, best-so-far: Single Gaussian (K=1); Validation MSE, current: Nonlinear sigmoid; Validation MSE, best-so-far: Nonlinear sigmoid.
- **500k:** Potential RMSE, current: Sparse nonlinear .5/5; Potential RMSE, best-so-far: Sparse nonlinear .5/5; Validation MSE, current: Nonlinear sigmoid; Validation MSE, best-so-far: Nonlinear sigmoid.
- **1M:** Potential RMSE, current: Sparse nonlinear .5/5; Potential RMSE, best-so-far: Sparse nonlinear .5/5; Validation MSE, current: Single Gaussian (K=1); Validation MSE, best-so-far: Nonlinear sigmoid.
- **3M:** Potential RMSE, current: Sparse nonlinear .5/5; Potential RMSE, best-so-far: Sparse nonlinear .5/5; Validation MSE, current: Nonlinear sigmoid; Validation MSE, best-so-far: Nonlinear sigmoid.

## Sparse constraints at 3M

Across all 70 seed/network pairs, mean gate probability was 0.411; mean gate mass per input was 6.575. The largest measured single-neuron mean activity was 0.542; 56% of seed/network pairs had at least one neuron above the 0.5 activity budget. The mean fraction of probe inputs below the coverage floor was 0.019% (maximum 0.217%).

These are soft penalties, so a threshold can be exceeded; the diagnostics show the observed levels instead of assuming exact constraint satisfaction. The field diagnostic probes 101 u values with each seed's median σ and Va; the V diagnostic uses the fixed 101-point φ grid.

## Runtime

Median recorded short rate probes: Single Gaussian (K=1) 66.88 epochs/s/worker; affine sigmoid 41.22 epochs/s/worker; Nonlinear sigmoid 59.28 epochs/s/worker; Sparse nonlinear .5/5 49.17 epochs/s/worker. This is descriptive, not a controlled full-run speed benchmark. Per-seed elapsed time includes setup and checkpoint evaluation; worker scheduling differed across campaigns.
Median per-seed time to 3M: Single Gaussian (K=1) 18.72 h; Affine sigmoid 20.35 h; Nonlinear sigmoid 13.49 h; Sparse nonlinear .5/5 14.56 h.

## Artifacts and limitations

Sparse checkpoints and per-seed diagnostics are under `repro_runs/sparse_nonlinear_activity050_coverage5_10seed_20261011/`; nonlinear checkpoints are under `repro_runs/nonlinear_tanh_sigmoid_10seed_rlpinn_20261007/`. The original Gaussian/affine reference campaign was not changed.

Potential RMSE evaluates V on the saved 100-point φ grid over [0,1.8] and on the subset through φ=1.6; legacy validation MSE uses the saved historical validation metric. They measure different outcomes and are reported independently. The activity/coverage terms are soft penalties, not hard constraints; this four-arm comparison also lacks an ungated baseline.
