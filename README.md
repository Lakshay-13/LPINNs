<p align="center">
  <img src="assets/poster.png" alt="LPINNs poster" width="100%">
</p>

# LPINNs

LPINNs: First-Layer Gated Localization for Physics-Informed Neural Networks.

LPINNs multiply the first hidden representation of an otherwise standard dense PINN by input-dependent localization functions. This gives first-layer units local receptive fields while keeping one smooth global network, with no domain partition, interface loss, or extra subnetwork.

## Headline results

- [Primary results and provenance notes](results/primary_results.md)

The completed campaign contains 24,960 configurations and 249,600 process-completed seed records across harmonic-oscillator, heat-equation, and 4D fourth-order settings. The three detailed, ten-seed comparisons in the release record are:

| Problem and setting | Localized configuration | Baseline solution RMSE | LPINNs solution RMSE | LPINNs wins |
| --- | --- | ---: | ---: | ---: |
| HO, $2\pi$, 3k epochs | Fixed Gaussian | 0.483688 | 0.008830 | 10/10 |
| Heat, $8\pi$, 10k epochs | Inverse-quadratic, learnable centers and widths | 0.289589 | 0.030589 | 10/10 |
| 4D, $4\pi$, 10k epochs | Fixed bump | 17.5947 | 0.226047 | 10/10 |

These are scoped results, not a claim of universal improvement. The family screen shows that the choice of localization function matters: inverse-quadratic localization is the only family that beats the baseline in all three primary problem columns, while several families are substantially worse and Gaussian-, Ricker-, Gabor-, and Morlet-based 4D runs can become non-finite.

## Method

For a standard first hidden representation $h^{(1)}$, LPINNs use

```text
h_localized = h_first_layer * g(x; localization_parameters)
```

The rest of the network, differential-equation residual, optimizer, collocation scheme, and boundary-condition transform remain unchanged. The completed study screens 13 families:

- Gaussian
- activated
- super-Gaussian
- Ricker
- boxcar
- Laplace
- Cauchy
- raised-cosine
- bump
- Gabor
- Morlet
- inverse-quadratic
- triangular

Each family is evaluated with fixed parameters, learnable widths, and learnable centers and widths where the implementation supports the variant.

## Exploratory note: pointwise neural sigmoid gates

This note records the distinction between a gate value at each evaluated point and a normalized spatial distribution. It describes the neural-sigmoid comparison in the local RL-PINN experiments; it is exploratory and is not part of the released Gaussian LPINNs method.

For a batch of $B$ inputs and a first hidden layer with $N$ neurons, the current gate head computes

```text
G = sigmoid(X @ W_g.T + b_g)   # shape [B, N]
A = H * G                      # shape [B, N]
```

Here, `G[b, j]` is neuron `j`'s sigmoid gate at input point `b`; `H[b, j]` is that neuron's ordinary first-layer activation; and `A[b, j]` is their elementwise product. Each column `G[:, j]` is therefore a length-$B$ gate vector for one neuron. Its values lie in $(0,1)$ and are not normalized to sum to one. A high value lets more of that neuron's activation through at that point. Different neurons have different learned gate weights and can favor different points.

For example, one neuron's column might be

```text
G[:, 0] = [0.15, 0.90, 0.20, 0.32, 0.14, 0.87, 0.25, 0.11, 0.82, 0.18]
```

At the evaluated samples, neuron 0's gate is high at point indices 1, 5, and 8. In this pointwise sense, those samples are hotspots for that neuron. This does not imply that another neuron's gate is high at the same points. The entries are not free per-point parameters: the same learned gate weights map every input row to its score. Thus, a particular score pattern depends on the input coordinates/features and on the gate's function class.

In the current comparison, the gate function is one affine map followed by sigmoid: each neuron computes $g_j(x)=\sigma(w_j^\top x+b_j)$. This can produce neuron-specific, input-dependent scores, but constrains which score patterns are attainable; the $B\times N$ output shape alone does not make all entries independently adjustable.

In the paired run, each field gate maps its three-feature input to 16 gate values per point; the potential gate maps its scalar $\phi$ input to 16 values. Both gates multiply their respective first hidden activations.

One more expressive candidate is a small nonlinear context network:

```text
C = tanh(X @ W_1.T + b_1)      # shape [B, 32]
G = sigmoid(C @ W_2.T + b_2)  # shape [B, N]
A = H * G                     # shape [B, N]
```

The nonlinear hidden features let each output neuron combine curved input patterns, so its gate can represent more varied high-score regions while retaining one gate value per point and neuron. This architecture was not used by the completed affine-sigmoid run; it was evaluated as the nonlinear arm below. It does not guarantee that training will discover a desired hotspot pattern. The original nonlinear arm trains end-to-end through the physics and boundary-condition losses.

## Consolidated RL-PINN localization comparison (2026-10)

Four matched ten-seed RL-PINN arms localize the six field networks and V at 100k, 500k, 1M, and 3M: single learned Gaussian (K=1), affine sigmoid, nonlinear sigmoid, and nonlinear sigmoid with activity/coverage penalties (0.5/5). The earlier coverage-2 sparse run is excluded. Combined results and graphs are in this [four-way report](results/localization_gate_comparison_20261013/RESULTS.md). Original campaign artifacts remain read-only.

At 3M, mean current potential RMSE (lower is better) was Single Gaussian (K=1) 2.810, Affine sigmoid 1.849, Nonlinear sigmoid 1.800, Sparse nonlinear .5/5 1.791.

At 3M, per-seed potential RMSE mean ± SD over φ∈[0,1.8] / φ∈[0,1.6] was Single Gaussian (K=1) 2.810 ± 0.696 / 0.760 ± 0.450; Affine sigmoid 1.849 ± 0.096 / 0.509 ± 0.060; Nonlinear sigmoid 1.800 ± 0.015 / 0.343 ± 0.068; Sparse nonlinear .5/5 1.791 ± 0.020 / 0.487 ± 0.042.

At 3M, mean legacy validation MSE was Single Gaussian (K=1) 3.606e-05, Affine sigmoid 1.439e-04, Nonlinear sigmoid 1.898e-05, Sparse nonlinear .5/5 5.191e-05. The report shows paired per-seed differences and confidence intervals; the metrics can rank the methods differently. These comparisons have no ungated baseline and do not establish that localization beats the baseline PINN.

Where each method shines is reported milestone by milestone in the [comparison report](results/localization_gate_comparison_20261013/RESULTS.md). Sparse activity and coverage limits are soft penalties; the measured deviations are graphed and reported.

![Four-method checkpoint metrics](results/localization_gate_comparison_20261013/fourway_metric_trajectories.png)

![Four-method validation loss, linear epoch axis](results/localization_gate_comparison_20261013/fourway_validation_loss.png)

![Four-method runtime](results/localization_gate_comparison_20261013/fourway_runtime.png)

![Four-method potential curves](results/localization_gate_comparison_20261013/fourway_potential_curves.png)

![Final gate activation heatmaps](results/localization_gate_comparison_20261013/three_m_gate_activation_heatmaps.png)

![Final potential predictions with RMSEs to 1.8 and 1.6](results/localization_gate_comparison_20261013/three_m_potential_predictions.png)

![Sparse gate diagnostics](results/localization_gate_comparison_20261013/sparse_constraint_diagnostics_3m.png)
## Follow-up: bounded Gaussian and nonlinear hotspot-shape gates (2026-10)

A separate matched campaign completed all 30 jobs: ten shared seeds per method, each run through 3M epochs. It compares bounded single Gaussian (K=1), bounded double Gaussian (K=2), and the nonlinear hotspot-shape gate. The [3M results report](results/three_way_hotspot_shape_3m_20261017/README.md) includes the saved validation-MSE trajectories, 3M potential curves, and per-seed neuron heatmaps across all seven networks (F1–F6 and V). The [combined 30-page heatmap PDF](results/three_way_hotspot_shape_3m_20261017/per_seed_hotspot_heatmaps_3m_all_methods.pdf) has one page per method-seed pair; y lists neurons N01–N16, x is input u (or φ for V), and color is gate probability.

| Method | Median potential RMSE, φ 0–1.8 | Median potential RMSE, φ 0–1.6 | Median 3M validation MSE |
| --- | ---: | ---: | ---: |
| Single Gaussian (K=1) | 6.154 | 5.343 | 1.297 |
| Double Gaussian (K=2) | 3.539 | 3.214 | 2.818 |
| Nonlinear hotspot gate | 1.809 | 0.463 | 3.969e-05 |

For the earlier affine/nonlinear sigmoid runs and the new Gaussian/hotspot runs together, see the [combined 3M comparison table](results/combined_localisation_3m_20261017.md). It reports mean ± SD for RMSE over both φ ranges and current/best validation MSE, with the small unmatched RL-PINN references marked separately.

These are separate metrics; this gated-only campaign has no ungated baseline and does not establish that localization beats the baseline PINN. The loss figure connects the actual 50-epoch warm-up and 100k/500k/1M/3M validation measurements. Per-epoch training-loss traces were not saved, so no intermediate values are inferred.

![Three-way validation-MSE trajectories through 3M](results/three_way_hotspot_shape_3m_20261017/validation_mse_trajectories_3m.png)

![Three-way potential predictions and RMSEs over φ 0–1.8 and 0–1.6](results/three_way_hotspot_shape_3m_20261017/potential_predictions_3m.png)

## Next pilot

The proposed 1,000-update Anti-Gravity pilot and its 30-minute monitoring goal are specified in [instruction to anti-gravity.md](<instruction to anti-gravity.md>).

## Repository layout

```text
experiments/run_experiments.py  Complete HO, Heat, and 4D runner
results/primary_results.md      Compact checked result summary
reproduce.sh                    Single repeatable experiment entry point
requirements.txt                Runtime dependencies
assets/poster.png               LPINNs repository poster
```

This repository contains the core reproducibility surface plus the selected localization experiments and reports referenced above. Full raw logs, checkpoints, and paper assets are maintained outside this repository.

## Reproduce

Create an environment with Python 3.11 or a compatible Python version, then install the pinned dependencies:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Run the repeatable LPINNs campaign with the single public entry point. Outputs are written to an ignored `repro_runs/` directory by default:

```bash
./reproduce.sh --help
./reproduce.sh --smoke-test
```

The full campaign used CPU-only multiprocessing and ten paired seeds. All experiment definitions and execution logic live in `experiments/run_experiments.py`; the shell script only selects an output directory and invokes it. The public results summary records the exact primary settings, aggregate values, and interpretation limits. Raw logs, checkpoints, and generated campaign galleries are intentionally not part of the Git release because they are very large.

## Limitations

The evidence covers three equations and a controlled set of domain lengths, budgets, architectures, and localization families. Comparisons are matched on epoch budget, not equal wall-clock cost. The family-screen minima are selected over parameterizations and should not be treated as unbiased model selection. The 4D manufactured target has a simple analytic form, so its result primarily tests optimization under a fourth-order residual. Broader claims require additional coupled, non-separable, and physical problems.

## Citation and release status

This repository is the public LPINNs code and results release. The paper source is maintained separately from this repository.
