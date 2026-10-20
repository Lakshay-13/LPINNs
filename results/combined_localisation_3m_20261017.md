# Combined RL-PINN localisation results at 3M

This table combines the four earlier ten-seed gate experiments with the three newer bounded/hotspot experiments. Every row reports mean ± sample SD across seeds. Lower values are better.

| Run | n | Potential RMSE, φ∈[0,1.8] | Potential RMSE, φ∈[0,1.6] | Validation MSE at 3M (current) | Best-so-far validation MSE |
|---|---:|---:|---:|---:|---:|
| Ungated RL-PINN reference† | 4 | 1.848 ± 0.023 | 0.539 ± 0.036 | 1.642e-04 ± 4.64e-05 | 1.551e-04 ± 3.01e-05 |
| Original RL-PINN Gaussian K=1† | 3 | 2.663 ± 0.238 | 0.344 ± 0.058 | 3.448e-05 ± 7.66e-06 | 3.444e-05 ± 7.68e-06 |
| Earlier Gaussian K=1 | 10 | 2.810 ± 0.696 | 0.760 ± 0.450 | 3.606e-05 ± 5.57e-06 | 3.605e-05 ± 5.57e-06 |
| Earlier affine sigmoid | 10 | 1.849 ± 0.096 | 0.509 ± 0.060 | 1.439e-04 ± 4.98e-05 | 1.228e-04 ± 1.97e-05 |
| Earlier nonlinear sigmoid | 10 | 1.800 ± 0.015 | 0.343 ± 0.068 | 1.898e-05 ± 6.10e-06 | 1.896e-05 ± 6.09e-06 |
| Earlier sparse nonlinear sigmoid (0.5/5) | 10 | 1.791 ± 0.020 | 0.487 ± 0.042 | 5.191e-05 ± 9.95e-06 | 5.190e-05 ± 9.94e-06 |
| Bounded Gaussian K=1 | 10 | 12.333 ± 12.863 | 11.127 ± 11.676 | 2.106 ± 2.239 | 2.105 ± 2.238 |
| Bounded Gaussian K=2 | 10 | 3.362 ± 0.704 | 3.168 ± 0.567 | 3.398 ± 2.057 | 3.398 ± 2.057 |
| Nonlinear hotspot-shape gate | 10 | 1.808 ± 0.017 | 0.478 ± 0.079 | 4.151e-05 ± 8.36e-06 | 4.137e-05 ± 8.55e-06 |

† The baseline and original Gaussian rows come from separate archived RL-PINN runs with different, unmatched seeds. They are useful reference points, not paired comparisons. The seven remaining rows use the same ten seed values across both campaigns.

## Metric definitions

- Potential RMSE is computed per seed from the saved 100-point potential curve over φ∈[0,1.8]. The truncated interval uses the 89 saved points through and including φ=1.6.
- Validation loss is the saved unweighted validation MSE at the 3M checkpoint. “Best-so-far” is the lowest saved unweighted validation MSE through 3M. The archived reference rows use the corresponding `current_unweighted` and `best_unweighted` fields.
- The four earlier methods are reported in the [four-way results](localization_gate_comparison_20261013/RESULTS.md). The three current methods and their individual-seed results are in the [bounded/hotspot report](three_way_hotspot_shape_3m_20261017/README.md).

## Interpretation notes

- The bounded K=1 mean is strongly affected by high-error seeds. Its median RMSE is 6.154 over φ∈[0,1.8] and 5.343 over φ∈[0,1.6], as shown in the current campaign report.
- Potential RMSE and validation MSE rank methods differently. The table does not establish one overall winner.
- The two archived reference rows have fewer seeds and are not seed-matched to the ten-seed experiments; read them as context.

## Active follow-up campaign

- Status: running under the `in.nextgenaischool.mtp.localization-gate-ideas` LaunchAgent, with eight workers and automatic restart from 10k checkpoints.
- Six new arms use the same ten seeds and 100k, 500k, 1M, and 3M milestones: overlap-allowed K=2, inverse-Gaussian flanks, an envelope-only control, Fourier-feature nonlinear gates, local-prominence nonlinear gates, and the combined nonlinear treatment. Earlier K=1, K=2, and nonlinear hotspot-shape results are read-only controls.
- Every optimizer epoch's training loss is saved in each seed's `loss_history.bin` as an epoch number and float32 loss, flushed at every checkpoint. `loss_history.json` documents the binary schema. The solver does not compute a per-epoch validation loss, so that field is marked NaN; checkpoint validation metrics remain in `summary.json`.
- Run artifacts: [campaign directory](../repro_runs/localization_gate_ideas_10seed_3m_20261017/).
