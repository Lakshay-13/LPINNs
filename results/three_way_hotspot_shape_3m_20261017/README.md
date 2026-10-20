# Three-way localization results at 3M

Campaign: `/Users/lakshaychawla/Downloads/NAS/Mtech/MTP/localisation/repro_runs/three_way_hotspot_shape_10seed_20261013`. Verified status: 30/30 matched seed-method jobs completed at 3,000,000 epochs.

Cross-campaign comparison: [combined 3M RMSE and validation-MSE table](../combined_localisation_3m_20261017.md).

## Figures

- [Validation-MSE trajectories](validation_mse_trajectories_3m.png): all 10 seeds per method, current and best-so-far saved validation MSE. The x-axis is linear; the y-axis is logarithmic.
- [Potential predictions](potential_predictions_3m.png): current 3M checkpoint predictions over φ=0–1.8, with the theory curve, seed curves, and 10th–90th percentile band.
- [Per-seed hotspot heatmaps (all three methods)](per_seed_hotspot_heatmaps_3m_all_methods.pdf): one page per method-seed pair, with 16 neurons on y, input coordinate on x, and gate probability shown by color.

## Median 3M potential RMSE across the 10 seeds

| Method | φ 0–1.8 | φ 0–1.6 |
|---|---:|---:|
| Single Gaussian (K=1) | 6.1538 | 5.3435 |
| Double Gaussian (K=2) | 3.5388 | 3.2138 |
| Nonlinear hotspot gate | 1.8091 | 0.4628 |

## Median 3M validation MSE across the 10 seeds

| Method | Current checkpoint | Best-so-far checkpoint |
|---|---:|---:|
| Single Gaussian (K=1) | 1.29723 | 1.29727 |
| Double Gaussian (K=2) | 2.81783 | 2.81761 |
| Nonlinear hotspot gate | 3.9694e-05 | 3.97335e-05 |

## Per-seed hotspot heatmaps

The combined PDF has one page for each method and seed. Each page has seven panels (F1–F6 and V): rows N01–N16 are neurons, x is input coordinate u (or φ for V), and color shows gate probability from 0 to 1. Darker cells suppress more of that neuron's activation; brighter cells pass more.

[Open the combined 30-page heatmap PDF](per_seed_hotspot_heatmaps_3m_all_methods.pdf). Individual seed-page PNGs are in `per_seed_hotspot_heatmaps/`.

### Single Gaussian (K=1)

![Single Gaussian (K=1) per-neuron hotspot heatmap, seed 297250832](per_seed_hotspot_heatmaps/single_gaussian_seed_297250832_3m.png)

### Double Gaussian (K=2)

![Double Gaussian (K=2) per-neuron hotspot heatmap, seed 297250832](per_seed_hotspot_heatmaps/double_gaussian_seed_297250832_3m.png)

### Nonlinear hotspot gate

![Nonlinear hotspot gate per-neuron hotspot heatmap, seed 297250832](per_seed_hotspot_heatmaps/nonlinear_hotspot_seed_297250832_3m.png)


## Loss-curve data boundary

The completed run saved validation MSE only at epochs 50, 100k, 500k, 1M, and 3M. It did not save per-epoch or per-update training-loss histories. The validation figure connects the actual saved measurements and marks each one; it does not fabricate intermediate loss values.

CSV files contain the exact saved validation metrics and reconstructed 3M potential curves. Gaussian heatmaps use each neuron's learned center(s) and sigma(s); the K=2 gate uses the trained smooth union. Nonlinear gate values are saved per-neuron outputs at median context values for fields and over φ for V.

Matched seeds: 297250832, 585931296, 318191465, 429333165, 165896654, 101868932, 594220141, 560392935, 23557074, 98254887.
