#!/usr/bin/env python3
"""Create focused 3M gate, potential, and saved-validation-MSE figures."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t


HERE = Path(__file__).resolve()
LOCALISATION = HERE.parents[1]
RESULTS = LOCALISATION / "results" / "localization_gate_comparison_20261013"
REFERENCE_ROOT = LOCALISATION / "repro_runs" / "paired_gaussian_sigmoid_10seed_rlpinn_20261005"
NONLINEAR_ROOT = LOCALISATION / "repro_runs" / "nonlinear_tanh_sigmoid_10seed_rlpinn_20261007"
SPARSE_ROOT = LOCALISATION / "repro_runs" / "sparse_nonlinear_activity050_coverage5_10seed_20261011"
METHODS = (
    ("gaussian_both", "Single Gaussian (K=1)", "#0072B2", REFERENCE_ROOT),
    ("neural_sigmoid_both", "Affine sigmoid", "#D55E00", REFERENCE_ROOT),
    ("nonlinear_tanh_sigmoid_both", "Nonlinear sigmoid", "#009E73", NONLINEAR_ROOT),
    ("sparse_nonlinear_tanh_sigmoid_both", "Sparse nonlinear .5/5", "#CC79A7", SPARSE_ROOT),
)
MILESTONES = (100_000, 500_000, 1_000_000, 3_000_000)
LOSS_EPOCHS = (50, *MILESTONES)
FINAL_EPOCH = 3_000_000
NETWORKS = ("F1", "F2", "F3", "F4", "F5", "F6", "V")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_campaign() -> tuple[list[int], dict[str, dict[int, dict[int, dict[str, Any]]]]]:
    reference = read_json(REFERENCE_ROOT / "config.json")
    seeds = [int(seed) for seed in reference["seeds"]]
    if len(seeds) != 10 or tuple(int(epoch) for epoch in reference["milestones"]) != MILESTONES:
        raise RuntimeError("Reference campaign does not match the expected ten-seed, 3M checkpoint design.")

    rows: dict[str, dict[int, dict[int, dict[str, Any]]]] = {}
    for method, _label, _color, run_root in METHODS:
        rows[method] = {}
        for seed in seeds:
            summary = read_json(run_root / method / f"seed_{seed}" / "summary.json")
            if summary.get("status") != "completed" or int(summary.get("completed_through_epoch", 0)) != FINAL_EPOCH:
                raise RuntimeError(f"Incomplete 3M summary: {method}, seed={seed}.")
            by_epoch = {int(row["optimizer_epoch"]): row for row in summary.get("history", [])}
            if not set(LOSS_EPOCHS).issubset(by_epoch):
                raise RuntimeError(f"Missing saved checkpoints in history: {method}, seed={seed}.")
            rows[method][seed] = {epoch: by_epoch[epoch] for epoch in LOSS_EPOCHS}
    return seeds, rows


def _gaussian_profile(centers: Any, widths: Any, domain: tuple[float, float]) -> np.ndarray:
    centers_array = np.asarray(centers, dtype=float).reshape(-1)
    widths_array = np.maximum(np.abs(np.asarray(widths, dtype=float).reshape(-1)), 1e-12)
    if centers_array.shape != widths_array.shape:
        raise RuntimeError("Gaussian centers and widths have different neuron counts.")
    x = np.linspace(domain[0], domain[1], 51)
    return np.exp(-0.5 * ((x[None, :] - centers_array[:, None]) / widths_array[:, None]) ** 2)


def profiles_at_3m(row: dict[str, Any], method: str, network_index: int) -> np.ndarray:
    if method == "gaussian_both":
        center_key = "hotspot_centers_by_field_neuron" if network_index < 6 else "hotspot_centers_by_potential_neuron"
        width_key = "hotspot_widths_by_field_neuron" if network_index < 6 else "hotspot_widths_by_potential_neuron"
        centers, widths = row.get(center_key), row.get(width_key)
        if centers is None or widths is None:
            raise RuntimeError(f"Missing saved Gaussian parameters for {NETWORKS[network_index]}.")
        if network_index < 6:
            centers, widths = centers[network_index], widths[network_index]
        return _gaussian_profile(centers, widths, (0.0, 1.0) if network_index < 6 else (0.0, 1.8))

    if network_index < 6:
        saved = row.get("gate_profiles_by_field_neuron_at_median_parameters")
        if saved is None or len(saved) != 6:
            raise RuntimeError(f"Missing saved field gate profiles for {NETWORKS[network_index]}.")
        values = np.asarray(saved[network_index], dtype=float)
    else:
        saved = row.get("gate_profiles_by_potential_neuron_at_phi")
        if saved is None:
            raise RuntimeError("Missing saved potential gate profiles.")
        values = np.asarray(saved, dtype=float)
    if values.shape != (16, 51) or not np.isfinite(values).all():
        raise RuntimeError(f"Malformed 3M gate profile: {NETWORKS[network_index]}, shape={values.shape}.")
    return values


def plot_gate_heatmaps(
    path: Path,
    seeds: list[int],
    rows: dict[str, dict[int, dict[int, dict[str, Any]]]],
) -> None:
    fig, axes = plt.subplots(4, 7, figsize=(20, 10.5), constrained_layout=True, squeeze=False)
    image = None
    seed_centers = np.arange(8, len(seeds) * 16, 16)
    for method_index, (method, label, _color, _root) in enumerate(METHODS):
        for network_index, network in enumerate(NETWORKS):
            ax = axes[method_index, network_index]
            blocks = [profiles_at_3m(rows[method][seed][FINAL_EPOCH], method, network_index) for seed in seeds]
            matrix = np.concatenate(blocks, axis=0)
            if matrix.shape != (len(seeds) * 16, 51) or np.min(matrix) < -1e-6 or np.max(matrix) > 1.000001:
                raise RuntimeError(f"Invalid activation matrix for {method} / {network}.")
            x_max = 1.8 if network == "V" else 1.0
            image = ax.imshow(
                matrix,
                origin="upper",
                aspect="auto",
                interpolation="nearest",
                extent=(0.0, x_max, len(seeds) * 16, 0.0),
                vmin=0.0,
                vmax=1.0,
                cmap="magma",
            )
            for border in range(16, len(seeds) * 16, 16):
                ax.axhline(border, color="white", linewidth=0.35, alpha=0.45)
            ax.set_xticks([0.0, x_max / 2, x_max], ["0", f"{x_max / 2:g}", f"{x_max:g}"])
            if method_index == 0:
                ax.set_title(network, fontsize=10)
            if network_index == 0:
                ax.set_ylabel(f"{label}\nseed index × neuron", fontsize=8)
                ax.set_yticks(seed_centers, [str(i + 1) for i in range(len(seeds))], fontsize=6)
            else:
                ax.set_yticks([])
            if method_index == len(METHODS) - 1:
                ax.set_xlabel("φ" if network == "V" else "u", fontsize=8)
            ax.tick_params(axis="x", labelsize=7, length=2)
    if image is None:
        raise RuntimeError("No activation image was generated.")
    colorbar = fig.colorbar(image, ax=list(axes.flat), shrink=0.82, pad=0.01)
    colorbar.set_label("Gate activation probability", fontsize=9)
    fig.suptitle(
        "First-layer gate activations at 3M (all four methods; 10 seeds × 16 neurons)",
        fontsize=14,
    )
    fig.text(
        0.5,
        -0.015,
        "Each heatmap row is one neuron; groups of 16 rows are seeds in matched order. Field gates vary u at median σ and Va; V varies φ.",
        ha="center",
        fontsize=9,
    )
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def load_final_potential_curves(
    seeds: list[int],
    rows: dict[str, dict[int, dict[int, dict[str, Any]]]],
) -> tuple[dict[str, dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]], float]:
    path = RESULTS / "fourway_potential_curves_long.csv"
    grouped: dict[str, dict[int, list[tuple[float, float, float]]]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if int(row["optimizer_epoch"]) != FINAL_EPOCH:
                continue
            grouped.setdefault(row["method"], {}).setdefault(int(row["seed"]), []).append(
                (float(row["phi"]), float(row["predicted_potential"]), float(row["theory_potential"]))
            )
    curves: dict[str, dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    max_rmse_error = 0.0
    for method, label, _color, _root in METHODS:
        if label not in grouped or set(grouped[label]) != set(seeds):
            raise RuntimeError(f"Missing 3M potential curves for {label}.")
        curves[label] = {}
        theory_reference = None
        for seed in seeds:
            points = np.asarray(grouped[label][seed], dtype=float)
            points = points[np.argsort(points[:, 0])]
            if points.shape != (100, 3):
                raise RuntimeError(f"Expected 100 potential points for {label}, seed={seed}; got {points.shape}.")
            phi, prediction, theory = points.T
            if theory_reference is None:
                theory_reference = theory
            elif not np.allclose(theory, theory_reference, rtol=0, atol=1e-10):
                raise RuntimeError("Theory curve differs between seeds.")
            computed_rmse = float(np.sqrt(np.mean((prediction - theory) ** 2)))
            recorded_rmse = float(rows[method][seed][FINAL_EPOCH]["potential_current_rmse_100pt_0_to_1p8"])
            max_rmse_error = max(max_rmse_error, abs(computed_rmse - recorded_rmse))
            if not math.isclose(computed_rmse, recorded_rmse, rel_tol=1e-7, abs_tol=1e-9):
                raise RuntimeError(f"3M potential RMSE mismatch: {label}, seed={seed}: {computed_rmse} vs {recorded_rmse}.")
            curves[label][seed] = (phi, prediction, theory)
    return curves, max_rmse_error


def plot_potential(path: Path, seeds: list[int], curves: dict[str, dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9), sharex=True, sharey=True, constrained_layout=True)
    for ax, (_method, label, color, _root) in zip(axes.flat, METHODS):
        predictions = []
        theory = None
        phi = None
        for seed in seeds:
            phi, prediction, theory = curves[label][seed]
            ax.plot(phi, prediction, color=color, alpha=0.23, linewidth=0.9)
            predictions.append(prediction)
        mean_prediction = np.mean(np.stack(predictions), axis=0)
        seed_rmses = [np.sqrt(np.mean((curves[label][seed][1] - curves[label][seed][2]) ** 2)) for seed in seeds]
        seed_rmses_1p6 = [
            np.sqrt(np.mean((curves[label][seed][1][phi <= 1.6 + 1e-12] - curves[label][seed][2][phi <= 1.6 + 1e-12]) ** 2))
            for seed in seeds
        ]
        rmse = float(np.mean(seed_rmses))
        rmse_1p6 = float(np.mean(seed_rmses_1p6))
        ax.plot(phi, mean_prediction, color=color, linewidth=2.4, label="Mean of 10 seeds")
        ax.plot(phi, theory, color="#222222", linestyle="--", linewidth=1.7, label="Theory")
        ax.axvline(1.6, color="#777777", linestyle=":", linewidth=1.1, label="RMSE cutoff φ=1.6")
        ax.set_title(f"{label}\nRMSE 0–1.8: {rmse:.3f} · RMSE 0–1.6: {rmse_1p6:.3f}")
        ax.grid(True, alpha=0.23)
        ax.set_xlabel("Potential input φ")
        ax.set_ylabel("Potential V(φ)")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Potential predictions from the final 3M checkpoints", fontsize=14)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def ci95(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    if len(values) < 2:
        return mean, mean, mean
    half = float(t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / math.sqrt(len(values)))
    return mean, mean - half, mean + half


def plot_validation_mse(path: Path, seeds: list[int], rows: dict[str, dict[int, dict[int, dict[str, Any]]]]) -> None:
    metrics = (
        ("legacy_validation_current_unweighted_mse", "Current checkpoint validation MSE"),
        ("legacy_validation_best_unweighted_mse", "Best-so-far validation MSE"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6), sharey=True, constrained_layout=True)
    for ax, (metric, title) in zip(axes, metrics):
        for _method, label, color, _root in METHODS:
            values = np.asarray(
                [[rows[_method][seed][epoch][metric] for epoch in LOSS_EPOCHS] for seed in seeds],
                dtype=float,
            )
            for curve in values:
                ax.plot(LOSS_EPOCHS, curve, color=color, alpha=0.13, linewidth=0.8)
            stats = [ci95(column) for column in values.T]
            means = np.asarray([entry[0] for entry in stats])
            lower = np.asarray([entry[1] for entry in stats])
            upper = np.asarray([entry[2] for entry in stats])
            ax.errorbar(
                LOSS_EPOCHS,
                means,
                yerr=np.vstack((means - lower, upper - means)),
                color=color,
                marker="o",
                markersize=5,
                capsize=3,
                linewidth=2,
                label=label,
            )
        ax.set_yscale("log")
        ax.set_xlim(0, FINAL_EPOCH)
        ax.set_xticks([0, 500_000, 1_000_000, 1_500_000, 2_000_000, 2_500_000, 3_000_000], ["0", "0.5M", "1M", "1.5M", "2M", "2.5M", "3M"])
        ax.set_xlabel("Optimizer epoch")
        ax.set_ylabel("Unweighted legacy-grid validation MSE")
        ax.set_title(title)
        ax.grid(True, which="major", alpha=0.25)
        ax.axvline(FINAL_EPOCH, color="#555555", linestyle=":", linewidth=1.0)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Saved validation-MSE curve through 3M (linear iteration axis; 10 matched seeds)", fontsize=14)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_final_loss_points(path: Path, seeds: list[int], rows: dict[str, dict[int, dict[int, dict[str, Any]]]]) -> None:
    metrics = (
        ("legacy_validation_current_unweighted_mse", "Current checkpoint at 3M"),
        ("legacy_validation_best_unweighted_mse", "Best-so-far checkpoint at 3M"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.7), sharey=True, constrained_layout=True)
    positions = np.arange(len(METHODS), dtype=float)
    for ax, (metric, title) in zip(axes, metrics):
        for method_index, (method, label, color, _root) in enumerate(METHODS):
            values = np.asarray([rows[method][seed][FINAL_EPOCH][metric] for seed in seeds], dtype=float)
            jitter = np.linspace(-0.11, 0.11, len(seeds))
            ax.scatter(positions[method_index] + jitter, values, s=30, color=color, alpha=0.72, edgecolors="white", linewidths=0.35, zorder=3)
            mean, low, high = ci95(values)
            ax.errorbar(
                positions[method_index], mean,
                yerr=np.asarray([[mean - low], [high - mean]]),
                fmt="D", markersize=6, color="#111111", capsize=4, linewidth=1.5, zorder=4,
            )
        ax.set_xticks(positions, [entry[1] for entry in METHODS], rotation=18, ha="right")
        ax.set_yscale("log")
        ax.set_ylabel("Unweighted legacy-grid validation MSE")
        ax.set_title(title)
        ax.grid(True, axis="y", which="major", alpha=0.25)
    fig.suptitle("Per-seed validation MSE at the 3M endpoint (dots; black diamond = mean ± 95% CI)", fontsize=13)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_loss_csv(path: Path, seeds: list[int], rows: dict[str, dict[int, dict[int, dict[str, Any]]]]) -> None:
    columns = (
        "legacy_validation_current_unweighted_mse",
        "legacy_validation_best_unweighted_mse",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["seed", "method", "optimizer_epoch", *columns])
        for _method, label, _color, _root in METHODS:
            for seed in seeds:
                for epoch in LOSS_EPOCHS:
                    row = rows[_method][seed][epoch]
                    writer.writerow([seed, label, epoch, *[row[column] for column in columns]])


def main() -> None:
    global RESULTS, REFERENCE_ROOT, NONLINEAR_ROOT, SPARSE_ROOT, METHODS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, default=REFERENCE_ROOT)
    parser.add_argument("--nonlinear-root", type=Path, default=NONLINEAR_ROOT)
    parser.add_argument("--sparse-root", type=Path, default=SPARSE_ROOT)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    args = parser.parse_args()
    REFERENCE_ROOT = args.reference_root.resolve()
    NONLINEAR_ROOT = args.nonlinear_root.resolve()
    SPARSE_ROOT = args.sparse_root.resolve()
    RESULTS = args.results_dir.resolve()
    METHODS = (
        ("gaussian_both", "Single Gaussian (K=1)", "#0072B2", REFERENCE_ROOT),
        ("neural_sigmoid_both", "Affine sigmoid", "#D55E00", REFERENCE_ROOT),
        ("nonlinear_tanh_sigmoid_both", "Nonlinear sigmoid", "#009E73", NONLINEAR_ROOT),
        ("sparse_nonlinear_tanh_sigmoid_both", "Sparse nonlinear .5/5", "#CC79A7", SPARSE_ROOT),
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    seeds, rows = load_campaign()
    plot_gate_heatmaps(RESULTS / "three_m_gate_activation_heatmaps.png", seeds, rows)
    curves, max_rmse_error = load_final_potential_curves(seeds, rows)
    plot_potential(RESULTS / "three_m_potential_predictions.png", seeds, curves)
    plot_validation_mse(RESULTS / "three_m_validation_mse_trajectory.png", seeds, rows)
    plot_final_loss_points(RESULTS / "three_m_validation_mse_endpoint.png", seeds, rows)
    write_loss_csv(RESULTS / "three_m_validation_mse.csv", seeds, rows)
    print(json.dumps({
        "status": "completed",
        "final_epoch": FINAL_EPOCH,
        "potential_rmse_max_abs_error_against_summary": max_rmse_error,
        "seeds": seeds,
        "methods": [label for _method, label, _color, _root in METHODS],
        "figures": [
            "three_m_gate_activation_heatmaps.png",
            "three_m_potential_predictions.png",
            "three_m_validation_mse_trajectory.png",
            "three_m_validation_mse_endpoint.png",
        ],
        "loss_note": "Only legacy-grid validation MSE at the 50-epoch warm-up and saved milestones is recorded; x-axis is linear, MSE axis is logarithmic, and per-iteration training objective traces were not saved.",
        "output_dir": str(RESULTS),
    }, indent=2))


if __name__ == "__main__":
    main()
