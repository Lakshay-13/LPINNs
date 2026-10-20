# Four-way RL-PINN localization-gate comparison

Completed: 2026-10-11 16:44 IST. All four methods use the same ten seeds and checkpoints at 100k, 500k, 1M, and 3M. The single learned Gaussian (K=1) and affine sigmoid are loaded from their paired reference campaign; nonlinear and sparse nonlinear gates use their saved runs.

All neural-gate arms produce a separate B×16 gate for each of the six field networks and potential network V, then multiply it into that network's first hidden activations. The affine arm uses Dense(P,16)→sigmoid; the nonlinear arms use Dense(P,32)→tanh→Dense(32,16)→sigmoid. The sparse arm adds two soft penalties: 100×mean_j relu(mean_x(G[x,j])−0.25)^2 for mean activity and 100×mean_x relu(2−sum_j G[x,j])^2 for input coverage. It is trained end-to-end with the original RL-PINN losses.

## Final 3M figures

![Four-method first-layer gate activation heatmaps at 3M](three_m_gate_activation_heatmaps.png)

![Four-method potential predictions at 3M](three_m_potential_predictions.png)

![Validation MSE through the 3M checkpoint](three_m_validation_mse_trajectory.png)

![Per-seed validation MSE at 3M](three_m_validation_mse_endpoint.png)

These figures show the same ten matched seeds for all four methods. In the activation heatmaps, each row is one neuron and each block of 16 rows is one seed, in the seed order listed in the reference campaign configuration. Field profiles vary u from 0 to 1 at median σ and Va; V profiles vary φ from 0 to 1.8. Potential panels show individual seed predictions, their mean, and theory.

The run saved **legacy-grid validation unweighted MSE** at 50, 100k, 500k, 1M, and 3M. The loss figures show those exact saved checkpoint values (current and best-so-far); **per-iteration optimizer training-loss traces were not recorded**. These validation-MSE plots are not training-loss curves, and no values were interpolated.

## Supporting multi-checkpoint and sparse diagnostics

![Four-method checkpoint metrics](fourway_metric_trajectories.png)

![Four-method elapsed time](fourway_runtime.png)

![Sparse gate constraint diagnostics](sparse_constraint_diagnostics_3m.png)

![Paired sparse minus previous method comparisons](sparse_paired_differences.png)

The potential predictions in the earlier all-checkpoint graph were reconstructed from saved checkpoints. The maximum absolute difference between reconstructed and recorded current potential RMSE was 1.64e-07. The sparse-only gate profile graph is retained as a higher-resolution view of that method: `sparse_gate_profiles_3m.png`.

## Results (mean ± sample SD, n=10)

Lower is better. The win-count columns compare the sparse arm against each earlier method on matched seeds.

| Epoch | Metric | Single Gaussian (K=1) | Affine sigmoid | Nonlinear sigmoid | Sparse nonlinear | Sparse lower than K=1 / affine / nonlinear |
|---:|---|---:|---:|---:|---:|---:|
| 100k | Potential RMSE, current | 1.544 ± 0.247 | 2.520 ± 0.749 | 1.670 ± 0.043 | 1.956 ± 0.325 | 1/10 / 9/10 / 3/10 |
| 100k | Potential RMSE, best-so-far | 1.544 ± 0.247 | 2.520 ± 0.749 | 1.670 ± 0.043 | 1.956 ± 0.325 | 1/10 / 9/10 / 3/10 |
| 100k | Validation MSE, current | 9.678e-04 ± 3.70e-04 | 2.224e-03 ± 7.91e-04 | 4.528e-04 ± 1.02e-04 | 1.499e-03 ± 4.88e-04 | 2/10 / 8/10 / 0/10 |
| 100k | Validation MSE, best-so-far | 9.676e-04 ± 3.69e-04 | 2.220e-03 ± 7.95e-04 | 4.525e-04 ± 1.04e-04 | 1.499e-03 ± 4.88e-04 | 2/10 / 8/10 / 0/10 |
| 500k | Potential RMSE, current | 2.481 ± 0.856 | 1.742 ± 0.117 | 1.829 ± 0.013 | 1.756 ± 0.043 | 10/10 / 4/10 / 10/10 |
| 500k | Potential RMSE, best-so-far | 2.481 ± 0.856 | 1.742 ± 0.117 | 1.829 ± 0.013 | 1.756 ± 0.043 | 10/10 / 4/10 / 10/10 |
| 500k | Validation MSE, current | 1.703e-04 ± 6.36e-05 | 4.151e-04 ± 9.59e-05 | 1.079e-04 ± 2.68e-05 | 2.672e-04 ± 4.08e-05 | 1/10 / 9/10 / 0/10 |
| 500k | Validation MSE, best-so-far | 1.700e-04 ± 6.37e-05 | 4.157e-04 ± 9.66e-05 | 1.079e-04 ± 2.68e-05 | 2.642e-04 ± 4.13e-05 | 1/10 / 9/10 / 0/10 |
| 1M | Potential RMSE, current | 2.850 ± 0.971 | 1.798 ± 0.092 | 1.831 ± 0.015 | 1.802 ± 0.025 | 10/10 / 3/10 / 9/10 |
| 1M | Potential RMSE, best-so-far | 2.850 ± 0.971 | 1.798 ± 0.092 | 1.831 ± 0.015 | 1.802 ± 0.025 | 10/10 / 3/10 / 9/10 |
| 1M | Validation MSE, current | 8.889e-05 ± 2.50e-05 | 2.628e-04 ± 4.57e-05 | 9.241e-05 ± 8.17e-05 | 1.504e-04 ± 2.69e-05 | 0/10 / 10/10 / 1/10 |
| 1M | Validation MSE, best-so-far | 8.845e-05 ± 2.52e-05 | 2.600e-04 ± 4.36e-05 | 6.301e-05 ± 1.89e-05 | 1.502e-04 ± 2.69e-05 | 0/10 / 10/10 / 0/10 |
| 3M | Potential RMSE, current | 2.810 ± 0.696 | 1.849 ± 0.096 | 1.800 ± 0.015 | 1.802 ± 0.030 | 10/10 / 6/10 / 4/10 |
| 3M | Potential RMSE, best-so-far | 2.810 ± 0.696 | 1.848 ± 0.095 | 1.800 ± 0.015 | 1.802 ± 0.030 | 10/10 / 6/10 / 4/10 |
| 3M | Validation MSE, current | 3.606e-05 ± 5.57e-06 | 1.439e-04 ± 4.98e-05 | 1.898e-05 ± 6.10e-06 | 6.104e-05 ± 1.30e-05 | 0/10 / 10/10 / 0/10 |
| 3M | Validation MSE, best-so-far | 3.605e-05 ± 5.57e-06 | 1.228e-04 ± 1.97e-05 | 1.896e-05 ± 6.09e-06 | 6.079e-05 ± 1.30e-05 | 0/10 / 10/10 / 0/10 |

## Does the sparse gate perform better?

At 3M, the best ten-seed mean potential RMSE is Nonlinear sigmoid (1.800).
Sparse minus Single Gaussian (K=1): mean paired difference -1.008, 95% paired t interval [-1.503, -0.513], sparse lower in 10/10 seeds.
Sparse minus Affine sigmoid: mean paired difference -0.046, 95% paired t interval [-0.106, 0.013], sparse lower in 6/10 seeds.
Sparse minus Nonlinear sigmoid: mean paired difference 0.003, 95% paired t interval [-0.023, 0.028], sparse lower in 4/10 seeds.

At 3M, the best ten-seed mean legacy validation MSE is Nonlinear sigmoid (1.898e-05).
Sparse minus Single Gaussian (K=1): mean paired difference 2.498e-05, 95% paired t interval [1.563e-05, 3.433e-05], sparse lower in 0/10 seeds.
Sparse minus Affine sigmoid: mean paired difference -8.282e-05, 95% paired t interval [-1.215e-04, -4.417e-05], sparse lower in 10/10 seeds.
Sparse minus Nonlinear sigmoid: mean paired difference 4.206e-05, 95% paired t interval [3.371e-05, 5.041e-05], sparse lower in 0/10 seeds.

A lower mean alone is not enough to call a winner; inspect the paired intervals and both metrics. Potential RMSE and legacy validation MSE can disagree. These four arms do not include an ungated control, so they do not establish whether localization beats the baseline PINN.

## Where each method shines

- **100k:** Potential RMSE, current: Single Gaussian (K=1); Potential RMSE, best-so-far: Single Gaussian (K=1); Validation MSE, current: Nonlinear sigmoid; Validation MSE, best-so-far: Nonlinear sigmoid.
- **500k:** Potential RMSE, current: Affine sigmoid; Potential RMSE, best-so-far: Affine sigmoid; Validation MSE, current: Nonlinear sigmoid; Validation MSE, best-so-far: Nonlinear sigmoid.
- **1M:** Potential RMSE, current: Affine sigmoid; Potential RMSE, best-so-far: Affine sigmoid; Validation MSE, current: Single Gaussian (K=1); Validation MSE, best-so-far: Nonlinear sigmoid.
- **3M:** Potential RMSE, current: Nonlinear sigmoid; Potential RMSE, best-so-far: Nonlinear sigmoid; Validation MSE, current: Nonlinear sigmoid; Validation MSE, best-so-far: Nonlinear sigmoid.

## Sparse constraints at 3M

Across all 70 seed/network pairs, mean gate probability was 0.198; mean gate mass per input was 3.163. The largest measured single-neuron mean activity was 0.278; 40% of seed/network pairs had at least one neuron above 0.25. The mean fraction of probe inputs below the coverage floor was 0.022% (maximum 0.362%).

These are soft penalties, so a threshold can be exceeded; the diagnostics show the observed levels instead of assuming exact constraint satisfaction. The field diagnostic probes 101 u values with each seed's median σ and Va; the V diagnostic uses the fixed 101-point φ grid.

## Runtime

Median recorded short rate probes: Single Gaussian (K=1) 66.88 epochs/s/worker; affine sigmoid 41.22 epochs/s/worker; Nonlinear sigmoid 59.28 epochs/s/worker; Sparse nonlinear sigmoid 50.87 epochs/s/worker. This is descriptive, not a controlled full-run speed benchmark. Per-seed elapsed time includes setup and checkpoint evaluation; worker scheduling differed across campaigns.
Median per-seed time to 3M: Single Gaussian (K=1) 18.72 h; Affine sigmoid 20.35 h; Nonlinear sigmoid 13.49 h; Sparse nonlinear sigmoid 14.86 h.

## Artifacts and limitations

Sparse checkpoints and per-seed diagnostics are under `repro_runs/sparse_nonlinear_activity025_coverage2_10seed_20261010/`; nonlinear checkpoints are under `repro_runs/nonlinear_tanh_sigmoid_10seed_rlpinn_20261007/`. The original Gaussian/affine reference campaign was not changed.

Potential RMSE evaluates V on a 100-point φ grid; legacy validation MSE uses the saved historical validation metric. They measure different outcomes and are reported independently.
