# Three-way localization comparison: Gaussian, affine sigmoid, nonlinear sigmoid

Completed: 2026-10-10 02:49 IST. This comparison uses the same ten seeds and 100k, 500k, 1M, and 3M checkpoints as the completed Gaussian-versus-affine-sigmoid campaign.

The new arm uses a separate per-network gate head, Dense(P, 32) → tanh → Dense(32, 16) → sigmoid, for each of the six field networks and global potential network V. It produces a B×16 gate matrix for each input batch and multiplies it into that network's first hidden activations. Gate parameters train end-to-end through the same RL-PINN losses; no gate-specific loss was added. The earlier Gaussian and affine-sigmoid runs are read-only comparators and were not rerun.

The only architecture change from the affine sigmoid arm is the 32-unit tanh context layer before the output sigmoid. The ODE, data, batch/collocation flow, hidden PINN layers, boundary transform, optimizer, seeds, and epoch milestones are matched.

## Figures

![Four metrics for three localization arms](threeway_metric_trajectories.png)

![Paired nonlinear-minus-comparator differences](threeway_paired_differences.png)

![Potential predictions against theory at every checkpoint](threeway_potential_curves.png)

![Potential-network gate probabilities at 3M](nonlinear_gate_profiles_3m.png)

![Six field-network gate probabilities for every seed at 3M](nonlinear_field_gate_profiles_3m.png)

![Legacy validation loss at the saved checkpoints](threeway_validation_loss.png)

![Elapsed time to matched checkpoints](threeway_runtime.png)

Potential curves were reconstructed from saved checkpoints and checked against their recorded potential RMSE; maximum absolute RMSE difference was 1.64e-07. Thin lines in the curve plot show individual seeds, thick lines show the ten-seed mean, and the dashed line is the theory.

The activation figures show sigmoid gate probabilities, not post-gate hidden activations. Field-network profiles vary u from 0 to 1 at median σ and Va; potential-network profiles vary φ from 0 to 1.8. Each seed is kept in its own panel so neuron identities are not averaged across independently trained seeds.

The loss figure plots legacy-grid validation unweighted MSE at the four saved checkpoints (current and best-so-far). Per-epoch optimizer training losses were not stored by this run.

## Results (mean ± sample SD across ten seeds)

Lower is better. Win counts compare nonlinear sigmoid with each reference on the same seed.

| Epoch | Metric | Gaussian | Affine sigmoid | Nonlinear sigmoid | Nonlinear lower than Gaussian | Nonlinear lower than affine |
|---:|---|---:|---:|---:|---:|---:|
| 100k | Potential RMSE, current | 1.544 ± 0.247 | 2.520 ± 0.749 | 1.670 ± 0.043 | 3/10 | 9/10 |
| 100k | Potential RMSE, best | 1.544 ± 0.247 | 2.520 ± 0.749 | 1.670 ± 0.043 | 3/10 | 9/10 |
| 100k | Legacy validation MSE, current | 9.678e-04 ± 3.70e-04 | 2.224e-03 ± 7.91e-04 | 4.528e-04 ± 1.02e-04 | 9/10 | 10/10 |
| 100k | Legacy validation MSE, best | 9.676e-04 ± 3.69e-04 | 2.220e-03 ± 7.95e-04 | 4.525e-04 ± 1.04e-04 | 9/10 | 10/10 |
| 500k | Potential RMSE, current | 2.481 ± 0.856 | 1.742 ± 0.117 | 1.829 ± 0.013 | 9/10 | 1/10 |
| 500k | Potential RMSE, best | 2.481 ± 0.856 | 1.742 ± 0.117 | 1.829 ± 0.013 | 9/10 | 1/10 |
| 500k | Legacy validation MSE, current | 1.703e-04 ± 6.36e-05 | 4.151e-04 ± 9.59e-05 | 1.079e-04 ± 2.68e-05 | 9/10 | 10/10 |
| 500k | Legacy validation MSE, best | 1.700e-04 ± 6.37e-05 | 4.157e-04 ± 9.66e-05 | 1.079e-04 ± 2.68e-05 | 9/10 | 10/10 |
| 1M | Potential RMSE, current | 2.850 ± 0.971 | 1.798 ± 0.092 | 1.831 ± 0.015 | 10/10 | 2/10 |
| 1M | Potential RMSE, best | 2.850 ± 0.971 | 1.798 ± 0.092 | 1.831 ± 0.015 | 10/10 | 2/10 |
| 1M | Legacy validation MSE, current | 8.889e-05 ± 2.50e-05 | 2.628e-04 ± 4.57e-05 | 9.241e-05 ± 8.17e-05 | 7/10 | 9/10 |
| 1M | Legacy validation MSE, best | 8.845e-05 ± 2.52e-05 | 2.600e-04 ± 4.36e-05 | 6.301e-05 ± 1.89e-05 | 8/10 | 10/10 |
| 3M | Potential RMSE, current | 2.810 ± 0.696 | 1.849 ± 0.096 | 1.800 ± 0.015 | 10/10 | 9/10 |
| 3M | Potential RMSE, best | 2.810 ± 0.696 | 1.848 ± 0.095 | 1.800 ± 0.015 | 10/10 | 9/10 |
| 3M | Legacy validation MSE, current | 3.606e-05 ± 5.57e-06 | 1.439e-04 ± 4.98e-05 | 1.898e-05 ± 6.10e-06 | 10/10 | 10/10 |
| 3M | Legacy validation MSE, best | 3.605e-05 ± 5.57e-06 | 1.228e-04 ± 1.97e-05 | 1.896e-05 ± 6.09e-06 | 10/10 | 10/10 |

## Paired 3M readout

For potential RMSE, nonlinear sigmoid was lower than Gaussian in 10/10 seeds and lower than affine sigmoid in 9/10 seeds.
The paired mean difference (nonlinear − Gaussian) was -1.010, 95% t interval [-1.504, -0.516].
The paired mean difference (nonlinear − Affine sigmoid) was -0.049, 95% t interval [-0.117, 0.019].

For legacy validation MSE, nonlinear sigmoid was lower than Gaussian in 10/10 seeds and lower than affine sigmoid in 10/10 seeds.
The paired mean difference (nonlinear − Gaussian) was -1.708e-05, 95% t interval [-2.317e-05, -1.099e-05].
The paired mean difference (nonlinear − Affine sigmoid) was -1.249e-04, 95% t interval [-1.614e-04, -8.840e-05].

An unconditional winner requires the metrics to agree; potential RMSE and legacy validation MSE are reported separately. This three-arm localization comparison still has no ungated baseline arm, so it does not establish that localization beats the baseline model.

## Where each arm stands

- **Gaussian localization:** best mean potential RMSE at 100k and highest measured short-probe speed; its 3M potential RMSE is higher than both neural gates.
- **Affine sigmoid (single dense layer):** lowest mean potential RMSE at 500k and the simplest learned gate; its validation MSE is highest at 3M.
- **Nonlinear sigmoid (Dense → tanh → Dense):** lowest 3M mean potential RMSE and validation MSE. Its potential-RMSE advantage over affine sigmoid is small and uncertain; the paired 95% interval crosses zero.

At 3M, 5/160 nonlinear potential-gate neuron profiles were non-monotone on the plotted 51-point φ grid. This is a shape diagnostic, not proof that the gate has learned useful multi-hotspot localization.

## Throughput

Median 3-second rate probes: Gaussian 66.88, affine sigmoid 41.22, nonlinear sigmoid 59.28 epochs/s/worker. This short probe is concurrent and descriptive; it is not a controlled full-run speed benchmark.
Median per-seed elapsed times at 3M: Gaussian 18.72 h, Affine sigmoid 20.35 h, Nonlinear sigmoid 13.49 h. These include each seed's setup and evaluation time; concurrent worker scheduling makes them descriptive, not a controlled speed test.

Raw nonlinear checkpoints and logs remain under the ignored `repro_runs/nonlinear_tanh_sigmoid_10seed_rlpinn_20261007/` directory. The CSV files in this folder contain the plotted metric and potential-curve values.
