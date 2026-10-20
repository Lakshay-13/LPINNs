# Paired Gaussian vs neural-sigmoid localization results

Completed: 2026-10-07. Paired seeds: 10. Milestones: 100k, 500k, 1M, 3M. All 20 seed-method jobs completed through 3,000,000 optimizer epochs; the saved summaries and milestone checkpoints were audited against the aggregate comparison.

This exploratory RL-PINN campaign compares the original single-Gaussian localization with an affine sigmoid gate. Both arms localize all six field networks and the global potential network V. It is a matched Gaussian-versus-sigmoid comparison; **there is no baseline arm in this campaign**.

## Figures

![All four current/best metrics over the four checkpoints](metric_trajectories.png)

![Paired seed differences across milestones](paired_differences.png)

![Final 3M metrics linked by paired seed](seedwise_3m.png)

![Per-worker rate-probe and end-to-end throughput](throughput.png)

![Potential-network gate profiles across all seeds](neural_sigmoid_potential_gate_profiles_3m.png)

![Six field-network gate-profile distributions](neural_sigmoid_field_gate_profiles_3m.png)

![Predicted potential curves against the theoretical curve at all four checkpoints](potential_curves_gaussian_vs_sigmoid.png)

In the potential-curve figure, thin colored lines are individual seed predictions, the thick colored line is their mean, and the black dashed line is the theoretical potential. The RMSE uses this same 100-point input grid over φ ∈ [0, 1.8]. Curves were reconstructed from each saved checkpoint and checked against its recorded RMSE.

## What the gate-probability graph shows

The gate graph is not a potential prediction. Its y-value is the sigmoid gate score G(φ,j) ∈ (0, 1) for one potential-network neuron j at input φ. The score scales that neuron's first-layer activation, A(φ,j) = H(φ,j)G(φ,j): values near 1 pass more of the activation and values near 0 suppress it. Each neuron has its own curve, but the affine-sigmoid design makes each one-dimensional curve monotone; the plotted gate scores therefore do not show separated interior hotspots in φ.

## Mean ± sample SD across ten seeds

The seed-level pairing is preserved for the win counts. Lower values are better for all four metrics.

| Epoch | Metric | Gaussian | Neural sigmoid | Sigmoid lower, paired seeds |
|---:|---|---:|---:|---:|
| 100k | Potential RMSE, current | 1.544 ± 0.247 | 2.520 ± 0.749 | 0/10 |
| 100k | Potential RMSE, best | 1.544 ± 0.247 | 2.520 ± 0.749 | 0/10 |
| 100k | Legacy validation MSE, current | 9.678e-04 ± 3.70e-04 | 2.224e-03 ± 7.91e-04 | 1/10 |
| 100k | Legacy validation MSE, best | 9.676e-04 ± 3.69e-04 | 2.220e-03 ± 7.95e-04 | 1/10 |
| 500k | Potential RMSE, current | 2.481 ± 0.856 | 1.742 ± 0.117 | 10/10 |
| 500k | Potential RMSE, best | 2.481 ± 0.856 | 1.742 ± 0.117 | 10/10 |
| 500k | Legacy validation MSE, current | 1.703e-04 ± 6.36e-05 | 4.151e-04 ± 9.59e-05 | 0/10 |
| 500k | Legacy validation MSE, best | 1.700e-04 ± 6.37e-05 | 4.157e-04 ± 9.66e-05 | 0/10 |
| 1M | Potential RMSE, current | 2.850 ± 0.971 | 1.798 ± 0.092 | 10/10 |
| 1M | Potential RMSE, best | 2.850 ± 0.971 | 1.798 ± 0.092 | 10/10 |
| 1M | Legacy validation MSE, current | 8.889e-05 ± 2.50e-05 | 2.628e-04 ± 4.57e-05 | 0/10 |
| 1M | Legacy validation MSE, best | 8.845e-05 ± 2.52e-05 | 2.600e-04 ± 4.36e-05 | 0/10 |
| 3M | Potential RMSE, current | 2.810 ± 0.696 | 1.849 ± 0.096 | 9/10 |
| 3M | Potential RMSE, best | 2.810 ± 0.696 | 1.848 ± 0.095 | 9/10 |
| 3M | Legacy validation MSE, current | 3.606e-05 ± 5.57e-06 | 1.439e-04 ± 4.98e-05 | 0/10 |
| 3M | Legacy validation MSE, best | 3.605e-05 ± 5.57e-06 | 1.228e-04 ± 1.97e-05 | 0/10 |

## Readout

At 3M, neural sigmoid reduced mean potential RMSE from 2.810 to 1.849 (34.2% lower) and was lower in 9/10 paired seeds. The mean paired difference (sigmoid − Gaussian) was -0.961, with a 95% paired t interval [-1.445, -0.478].

The legacy validation unweighted MSE points the other way: at 3M its mean was 1.439e-04 for neural sigmoid versus 3.606e-05 for Gaussian, and Gaussian was lower in all ten seeds. The mean paired difference (sigmoid − Gaussian) was 1.078e-04, with a 95% paired t interval [6.950e-05, 1.461e-04]. These metrics disagree, so this campaign does not establish an unconditional overall winner.

Across milestones, the sigmoid gate starts behind on both metrics at 100k, is better on potential RMSE in all paired seeds at 500k and 1M, and retains a 9/10 advantage at 3M; Gaussian remains better on legacy validation MSE in 10/10 seeds from 500k through 3M.

## Throughput and gate diagnostics

Median 3-second rate probes were 66.88 epochs/s/worker for Gaussian and 41.22 for neural sigmoid. Median end-to-end rates were 44.50 and 40.94, respectively. End-to-end rates are descriptive because worker concurrency changed as the interleaved pool drained; do not read them as a controlled speed test.

The final potential-gate profiles contain 160/160 monotone neuron curves over scalar phi. Field-gate profiles along normalized input u, with the other inputs held at each seed's median physical parameters, contain 960/960 monotone curves. This follows from applying sigmoid to an affine function on each one-dimensional slice; the learned gate did not express multiple separated interior peaks in these profiles.

## Run integrity note

All 20 seed-method records have completed histories at 100k, 500k, 1M, and 3M and all milestone checkpoints are present; the controller reported no worker errors. After training completed, the detached launchd submission repeatedly reran the no-op aggregation (68 controller restarts) and the respawned process lacked the runtime NotifyMe token. That idle job has been unloaded. The final per-seed completion records are authoritative for training completion; the top-level summary timestamps reflect a later no-op aggregation and should not be used as total training duration.

Raw campaign data and checkpoints remain under the ignored `repro_runs/paired_gaussian_sigmoid_10seed_rlpinn_20261005/` directory. The tidy metric export is `paired_metrics_long.csv`.
