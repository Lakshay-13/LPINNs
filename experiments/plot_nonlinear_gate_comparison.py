#!/usr/bin/env python3
"""Compare Gaussian, affine-sigmoid, and nonlinear-sigmoid localization."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from scipy.stats import t

import plot_paired_gaussian_sigmoid_results as paired_plots
import paired_gaussian_sigmoid_rlpinn as paired_runner
import minimal_k2_gaussian_rlpinn as gaussian_base


HERE = Path(__file__).resolve()
LOCALISATION_ROOT = HERE.parents[1]
DEFAULT_REFERENCE_ROOT = LOCALISATION_ROOT / "repro_runs" / "paired_gaussian_sigmoid_10seed_rlpinn_20261005"
DEFAULT_RUN_ROOT = LOCALISATION_ROOT / "repro_runs" / "nonlinear_tanh_sigmoid_10seed_rlpinn_20261007"
DEFAULT_OUTPUT = LOCALISATION_ROOT / "results" / "nonlinear_tanh_sigmoid_10seed_20261007"
METHODS = ("gaussian_both", "neural_sigmoid_both", "nonlinear_tanh_sigmoid_both")
LABELS = {
    "gaussian_both": "Gaussian",
    "neural_sigmoid_both": "Affine sigmoid",
    "nonlinear_tanh_sigmoid_both": "Nonlinear sigmoid",
}
COLORS = {
    "gaussian_both": "#0072B2",
    "neural_sigmoid_both": "#D55E00",
    "nonlinear_tanh_sigmoid_both": "#009E73",
}
MILESTONE_LABELS = {100_000: "100k", 500_000: "500k", 1_000_000: "1M", 3_000_000: "3M"}
METRICS = {
    "potential_current_rmse_100pt_0_to_1p8": "Potential RMSE, current",
    "potential_best_rmse_100pt_0_to_1p8": "Potential RMSE, best",
    "legacy_validation_current_unweighted_mse": "Legacy validation MSE, current",
    "legacy_validation_best_unweighted_mse": "Legacy validation MSE, best",
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_nonlinear_run(run_root: Path, seeds: list[int], milestones: list[int]) -> dict[int, dict[int, dict[str, Any]]]:
    config = read_json(run_root / "config.json")
    state = read_json(run_root / "run_state.json")
    summary = read_json(run_root / "summary.json")
    if config.get("seeds") != seeds or config.get("milestones") != milestones:
        raise RuntimeError("Nonlinear run seed or milestone manifest does not match the reference campaign.")
    if state.get("status") != "completed" or summary.get("status") != "completed" or summary.get("failures"):
        raise RuntimeError("Nonlinear gate run is not fully completed; comparison plotting is deferred.")
    rows: dict[int, dict[int, dict[str, Any]]] = {}
    for seed in seeds:
        seed_dir = run_root / METHODS[2] / f"seed_{seed}"
        seed_summary = read_json(seed_dir / "summary.json")
        progress = read_json(seed_dir / "progress.json")
        epochs = [int(row["optimizer_epoch"]) for row in seed_summary.get("history", [])]
        if (
            seed_summary.get("status") != "completed"
            or progress.get("status") != "completed"
            or int(progress.get("completed_epochs", 0)) != milestones[-1]
            or int(seed_summary.get("completed_through_epoch", 0)) != milestones[-1]
            or epochs != [50, *milestones]
        ):
            raise RuntimeError(f"Incomplete nonlinear gate summary for seed {seed}.")
        if any(not (seed_dir / f"checkpoint_{epoch:07d}.pt").is_file() for epoch in milestones):
            raise RuntimeError(f"Missing nonlinear gate checkpoint for seed {seed}.")
        by_epoch = {int(row["optimizer_epoch"]): row for row in seed_summary["history"]}
        rows[seed] = {epoch: by_epoch[epoch] for epoch in milestones}
    return rows


def paired_values(
    rows: dict[int, dict[str, dict[int, dict[str, Any]]]],
    nonlinear_rows: dict[int, dict[int, dict[str, Any]]],
    seeds: list[int],
    epoch: int,
    method: str,
    metric: str,
) -> np.ndarray:
    if method == METHODS[2]:
        return np.asarray([nonlinear_rows[seed][epoch][metric] for seed in seeds], dtype=float)
    return np.asarray([rows[seed][method][epoch][metric] for seed in seeds], dtype=float)


def ci(values: np.ndarray) -> tuple[float, float, float, float]:
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    half = float(t.ppf(0.975, len(values) - 1) * sd / math.sqrt(len(values))) if len(values) > 1 else 0.0
    return mean, mean - half, mean + half, sd


def plot_metrics(
    output: Path,
    old_rows: dict[int, dict[str, dict[int, dict[str, Any]]]],
    nonlinear_rows: dict[int, dict[int, dict[str, Any]]],
    seeds: list[int],
    milestones: list[int],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, constrained_layout=True)
    for ax, (metric, label) in zip(axes.flat, METRICS.items()):
        for method in METHODS:
            values = np.stack([
                paired_values(old_rows, nonlinear_rows, seeds, epoch, method, metric)
                for epoch in milestones
            ], axis=1)
            color = COLORS[method]
            for curve in values:
                ax.plot(milestones, curve, color=color, alpha=0.12, linewidth=0.8)
            means, lows, highs = [], [], []
            for column in values.T:
                mean, low, high, _ = ci(column)
                means.append(mean)
                lows.append(low)
                highs.append(high)
            mean_array = np.asarray(means)
            yerr = np.vstack((mean_array - np.asarray(lows), np.asarray(highs) - mean_array))
            ax.errorbar(
                milestones,
                mean_array,
                yerr=yerr,
                color=color,
                marker={METHODS[0]: "o", METHODS[1]: "s", METHODS[2]: "^"}[method],
                linestyle={METHODS[0]: "-", METHODS[1]: "--", METHODS[2]: "-."}[method],
                linewidth=2,
                markersize=5,
                capsize=3,
                label=LABELS[method],
            )
        ax.set_xscale("log")
        ax.set_xticks(milestones, [MILESTONE_LABELS[epoch] for epoch in milestones])
        ax.set_title(label)
        ax.set_xlabel("Optimizer epochs")
        ax.grid(True, which="major", alpha=0.25)
        if metric.startswith("legacy_"):
            ax.set_yscale("log")
            ax.set_ylabel("Unweighted MSE (log scale)")
        else:
            ax.set_ylabel("RMSE")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("Three-way localization comparison: mean ± 95% t interval (n=10 paired seeds)", y=1.08, fontsize=14)
    fig.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_paired_differences(
    output: Path,
    old_rows: dict[int, dict[str, dict[int, dict[str, Any]]]],
    nonlinear_rows: dict[int, dict[int, dict[str, Any]]],
    seeds: list[int],
    milestones: list[int],
) -> dict[str, dict[str, list[dict[str, float | int]]]]:
    metrics = {
        "potential_current_rmse_100pt_0_to_1p8": "Potential RMSE",
        "legacy_validation_current_unweighted_mse": "Legacy validation MSE",
    }
    comparators = (METHODS[0], METHODS[1])
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9), sharex=True, constrained_layout=True)
    results: dict[str, dict[str, list[dict[str, float | int]]]] = {}
    for row_index, comparator in enumerate(comparators):
        for col_index, (metric, metric_label) in enumerate(metrics.items()):
            ax = axes[row_index, col_index]
            means, lows, highs = [], [], []
            stage_rows = []
            wins = []
            for epoch in milestones:
                nonlinear = paired_values(old_rows, nonlinear_rows, seeds, epoch, METHODS[2], metric)
                other = paired_values(old_rows, nonlinear_rows, seeds, epoch, comparator, metric)
                delta = nonlinear - other
                mean, low, high, sd = ci(delta)
                means.append(mean)
                lows.append(low)
                highs.append(high)
                wins.append(int(np.count_nonzero(delta < 0)))
                stage_rows.append({
                    "epoch": epoch,
                    "mean_nonlinear_minus_comparator": mean,
                    "sample_sd": sd,
                    "ci_low": low,
                    "ci_high": high,
                    "nonlinear_lower_count": wins[-1],
                })
            results.setdefault(comparator, {})[metric] = stage_rows
            mean_array = np.asarray(means)
            yerr = np.vstack((mean_array - np.asarray(lows), np.asarray(highs) - mean_array))
            ax.axhline(0, color="#333333", linewidth=1, linestyle=":")
            ax.errorbar(milestones, mean_array, yerr=yerr, color=COLORS[METHODS[2]], marker="o", capsize=3, linewidth=2)
            ax.set_xscale("log")
            ax.set_xticks(milestones, [MILESTONE_LABELS[epoch] for epoch in milestones])
            ax.set_title(f"Nonlinear sigmoid − {LABELS[comparator]}: {metric_label}")
            ax.set_xlabel("Optimizer epochs")
            ax.set_ylabel("Negative favors nonlinear sigmoid")
            ax.grid(True, alpha=0.25)
            if metric.startswith("legacy_"):
                ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, -3))
    fig.suptitle("Paired per-seed differences (mean ± 95% paired t interval; n=10)", fontsize=14)
    fig.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return results


def load_old_curves(path: Path, seeds: list[int], milestones: list[int]) -> dict[tuple[int, str, int], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    curves: dict[tuple[int, str, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    method_by_label = {"Gaussian": METHODS[0], "Neural sigmoid": METHODS[1]}
    grouped: dict[tuple[int, str, int], list[tuple[float, float, float]]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (int(row["seed"]), method_by_label[row["method"]], int(row["optimizer_epoch"]))
            grouped.setdefault(key, []).append((float(row["phi"]), float(row["predicted_potential"]), float(row["theory_potential"])))
    for seed in seeds:
        for method in METHODS[:2]:
            for epoch in milestones:
                values = grouped.get((seed, method, epoch), [])
                if len(values) != 100:
                    raise RuntimeError(f"Expected 100 cached potential points for {method}, seed={seed}, epoch={epoch}.")
                matrix = np.asarray(values, dtype=float)
                curves[(seed, method, epoch)] = (matrix[:, 0], matrix[:, 1], matrix[:, 2])
    return curves


def reconstruct_new_curves(
    run_root: Path,
    nonlinear_rows: dict[int, dict[int, dict[str, Any]]],
    seeds: list[int],
    milestones: list[int],
) -> tuple[dict[tuple[int, str, int], tuple[np.ndarray, np.ndarray, np.ndarray]], float]:
    curves = {}
    max_error = 0.0
    torch = paired_runner.torch
    for seed in seeds:
        env = paired_runner.make_env(METHODS[2])
        seed_dir = run_root / METHODS[2] / f"seed_{seed}"
        for epoch in milestones:
            checkpoint = seed_dir / f"checkpoint_{epoch:07d}.pt"
            loaded_epoch = gaussian_base.load_checkpoint(env, checkpoint)
            if loaded_epoch != epoch:
                raise RuntimeError(f"Checkpoint epoch mismatch at {checkpoint}.")
            with torch.no_grad():
                phi, prediction, theory = env.get_potential_curve(best=False)
            phi = np.asarray(phi, dtype=float)
            prediction = np.asarray(prediction, dtype=float)
            theory = np.asarray(theory, dtype=float)
            recorded = float(nonlinear_rows[seed][epoch]["potential_current_rmse_100pt_0_to_1p8"])
            reconstructed = float(np.sqrt(np.mean((prediction - theory) ** 2)))
            error = abs(recorded - reconstructed)
            max_error = max(max_error, error)
            if not math.isclose(recorded, reconstructed, rel_tol=1e-7, abs_tol=1e-9):
                raise RuntimeError(f"Potential RMSE mismatch for seed={seed}, epoch={epoch}: {recorded} vs {reconstructed}.")
            curves[(seed, METHODS[2], epoch)] = (phi, prediction, theory)
    if max_error > 5e-7:
        raise RuntimeError(f"Potential curve verification tolerance exceeded: {max_error}.")
    return curves, max_error


def write_curve_csv(path: Path, curves: dict[tuple[int, str, int], tuple[np.ndarray, np.ndarray, np.ndarray]], seeds: list[int], milestones: list[int]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["seed", "method", "optimizer_epoch", "phi", "predicted_potential", "theory_potential"])
        for seed in seeds:
            for method in METHODS:
                for epoch in milestones:
                    phi, prediction, theory = curves[(seed, method, epoch)]
                    writer.writerows(
                        [seed, LABELS[method], epoch, float(x), float(y), float(target)]
                        for x, y, target in zip(phi, prediction, theory)
                    )


def plot_potential_curves(output: Path, curves: dict[tuple[int, str, int], tuple[np.ndarray, np.ndarray, np.ndarray]], seeds: list[int], milestones: list[int]) -> None:
    fig, axes = plt.subplots(3, len(milestones), figsize=(17, 11), sharex=True, sharey=True, constrained_layout=True)
    for row_index, method in enumerate(METHODS):
        for col_index, epoch in enumerate(milestones):
            ax = axes[row_index, col_index]
            predictions = []
            for seed in seeds:
                phi, prediction, theory = curves[(seed, method, epoch)]
                ax.plot(phi, prediction, color=COLORS[method], alpha=0.17, linewidth=0.7)
                predictions.append(prediction)
            mean = np.mean(np.stack(predictions), axis=0)
            ax.plot(phi, mean, color=COLORS[method], linewidth=2.1, label="Mean of 10 seeds")
            ax.plot(phi, theory, color="#222222", linestyle="--", linewidth=1.35, label="Theory")
            ax.set_title(f"{LABELS[method]} · {MILESTONE_LABELS[epoch]}")
            ax.grid(True, alpha=0.2)
            if row_index == len(METHODS) - 1:
                ax.set_xlabel(r"Potential input $\phi$")
            if col_index == 0:
                ax.set_ylabel("Potential V(φ)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.025))
    fig.suptitle("Potential predictions from matched saved checkpoints (10 paired seeds)", y=1.055, fontsize=14)
    fig.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_nonlinear_gate_profiles(output: Path, nonlinear_rows: dict[int, dict[int, dict[str, Any]]], seeds: list[int]) -> int:
    fig, axes = plt.subplots(2, 5, figsize=(16, 7.4), sharex=True, sharey=True, constrained_layout=True)
    neuron_cmap = plt.get_cmap("turbo", 16)
    phi = np.linspace(0.0, 1.8, 51)
    nonmonotone = 0
    total = 0
    for ax, seed in zip(axes.flat, seeds):
        profiles = nonlinear_rows[seed][3_000_000].get("gate_profiles_by_potential_neuron_at_phi")
        if profiles is None or len(profiles) != 16 or any(len(profile) != len(phi) for profile in profiles):
            raise RuntimeError(f"Missing or malformed nonlinear potential-gate profiles for seed {seed}.")
        for neuron, profile in enumerate(profiles):
            values = np.asarray(profile, dtype=float)
            delta = np.diff(values)
            if np.any(delta > 1e-5) and np.any(delta < -1e-5):
                nonmonotone += 1
            total += 1
            ax.plot(phi, values, color=neuron_cmap(neuron), linewidth=0.85, alpha=0.9)
        ax.axhline(0.5, color="#555555", linewidth=0.55, linestyle=":")
        ax.set_title(f"seed {seed}", fontsize=9)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(True, alpha=0.16)
    for ax in axes[-1, :]:
        ax.set_xlabel(r"Potential input $\phi$")
    for ax in axes[:, 0]:
        ax.set_ylabel("Gate probability")
    sm = ScalarMappable(norm=Normalize(vmin=0, vmax=15), cmap=neuron_cmap)
    colorbar = fig.colorbar(sm, ax=list(axes.flat), shrink=0.82, pad=0.012)
    colorbar.set_label("First-layer neuron index")
    fig.suptitle("Nonlinear potential-gate profiles at 3M (16 neurons per seed)", fontsize=14)
    fig.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return nonmonotone


def plot_field_gate_profiles(output: Path, nonlinear_rows: dict[int, dict[int, dict[str, Any]]], seeds: list[int]) -> None:
    """Show each seed's six field-network gate profiles without averaging neuron identities."""
    field_count = 6
    neuron_count = 16
    points = np.linspace(0.0, 1.0, 51)
    neuron_cmap = plt.get_cmap("turbo", neuron_count)
    fig, axes = plt.subplots(
        field_count,
        len(seeds),
        figsize=(22, 13),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    for column, seed in enumerate(seeds):
        profiles = nonlinear_rows[seed][3_000_000].get("gate_profiles_by_field_neuron_at_median_parameters")
        if profiles is None or len(profiles) != field_count:
            raise RuntimeError(f"Missing nonlinear field-gate profiles for seed {seed}.")
        if any(len(network) != neuron_count or any(len(profile) != len(points) for profile in network) for network in profiles):
            raise RuntimeError(f"Malformed nonlinear field-gate profiles for seed {seed}.")
        for row, network_profiles in enumerate(profiles):
            ax = axes[row, column]
            for neuron, profile in enumerate(network_profiles):
                ax.plot(points, profile, color=neuron_cmap(neuron), linewidth=0.72, alpha=0.88)
            ax.set_ylim(-0.03, 1.03)
            ax.grid(True, alpha=0.16)
            if row == 0:
                ax.set_title(f"seed {seed}", fontsize=8)
            if column == 0:
                ax.set_ylabel(f"Field net {row + 1}\nGate probability")
            if row == field_count - 1:
                ax.set_xlabel("u")
    sm = ScalarMappable(norm=Normalize(vmin=0, vmax=neuron_count - 1), cmap=neuron_cmap)
    colorbar = fig.colorbar(sm, ax=list(axes.flat), shrink=0.78, pad=0.008)
    colorbar.set_label("First-layer neuron index")
    fig.suptitle(
        "Field-network gate profiles at 3M (each seed; median σ and Va)",
        fontsize=14,
    )
    fig.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_validation_loss(
    output: Path,
    old_rows: dict[int, dict[str, dict[int, dict[str, Any]]]],
    nonlinear_rows: dict[int, dict[int, dict[str, Any]]],
    seeds: list[int],
    milestones: list[int],
) -> None:
    metrics = (
        ("legacy_validation_current_unweighted_mse", "Current checkpoint"),
        ("legacy_validation_best_unweighted_mse", "Best-so-far checkpoint"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True, constrained_layout=True)
    markers = {METHODS[0]: "o", METHODS[1]: "s", METHODS[2]: "^"}
    styles = {METHODS[0]: "-", METHODS[1]: "--", METHODS[2]: "-."}
    for ax, (metric, title) in zip(axes, metrics):
        for method in METHODS:
            values = np.stack([
                paired_values(old_rows, nonlinear_rows, seeds, epoch, method, metric)
                for epoch in milestones
            ], axis=1)
            for curve in values:
                ax.plot(milestones, curve, color=COLORS[method], alpha=0.13, linewidth=0.8)
            means, lows, highs = [], [], []
            for column in values.T:
                mean, low, high, _ = ci(column)
                means.append(mean)
                lows.append(low)
                highs.append(high)
            mean_array = np.asarray(means)
            yerr = np.vstack((mean_array - np.asarray(lows), np.asarray(highs) - mean_array))
            ax.errorbar(
                milestones,
                mean_array,
                yerr=yerr,
                color=COLORS[method],
                marker=markers[method],
                linestyle=styles[method],
                linewidth=2,
                markersize=5,
                capsize=3,
                label=LABELS[method],
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(milestones, [MILESTONE_LABELS[epoch] for epoch in milestones])
        ax.set_title(title)
        ax.set_xlabel("Optimizer epochs")
        ax.set_ylabel("Legacy validation unweighted MSE (log scale)")
        ax.grid(True, which="major", alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.suptitle("Validation loss at saved checkpoints (mean ± 95% t interval; n=10)", y=1.14, fontsize=14)
    fig.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_runtime(
    output: Path,
    old_rows: dict[int, dict[str, dict[int, dict[str, Any]]]],
    nonlinear_rows: dict[int, dict[int, dict[str, Any]]],
    seeds: list[int],
    milestones: list[int],
) -> None:
    """Compare cumulative per-seed wall time at the matched saved checkpoints."""
    fig, ax = plt.subplots(figsize=(9.5, 5.8), constrained_layout=True)
    markers = {METHODS[0]: "o", METHODS[1]: "s", METHODS[2]: "^"}
    styles = {METHODS[0]: "-", METHODS[1]: "--", METHODS[2]: "-."}
    for method in METHODS:
        values = []
        for seed in seeds:
            rows = nonlinear_rows[seed] if method == METHODS[2] else old_rows[seed][method]
            values.append([float(rows[epoch]["elapsed_sec"]) for epoch in milestones])
        matrix = np.asarray(values, dtype=float)
        means, lows, highs = [], [], []
        for column in matrix.T:
            mean, low, high, _ = ci(column)
            means.append(mean)
            lows.append(low)
            highs.append(high)
        mean_array = np.asarray(means)
        yerr = np.vstack((mean_array - np.asarray(lows), np.asarray(highs) - mean_array))
        ax.errorbar(
            milestones,
            mean_array / 3600.0,
            yerr=yerr / 3600.0,
            color=COLORS[method],
            marker=markers[method],
            linestyle=styles[method],
            linewidth=2,
            markersize=5,
            capsize=3,
            label=LABELS[method],
        )
    ax.set_xscale("log")
    ax.set_xticks(milestones, [MILESTONE_LABELS[epoch] for epoch in milestones])
    ax.set_xlabel("Optimizer epochs")
    ax.set_ylabel("Mean elapsed time per seed (hours; ±95% t interval)")
    ax.set_title("Per-seed elapsed time at matched checkpoints (n=10)")
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(frameon=False)
    fig.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(fig)


def write_metrics_csv(path: Path, old_rows: dict[int, dict[str, dict[int, dict[str, Any]]]], nonlinear_rows: dict[int, dict[int, dict[str, Any]]], seeds: list[int], milestones: list[int]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["seed", "method", "optimizer_epoch", *METRICS])
        for seed in seeds:
            for method in METHODS:
                for epoch in milestones:
                    row = nonlinear_rows[seed][epoch] if method == METHODS[2] else old_rows[seed][method][epoch]
                    writer.writerow([seed, LABELS[method], epoch, *[row[metric] for metric in METRICS]])


def write_report(
    path: Path,
    run_root: Path,
    old_metadata: dict[str, Any],
    old_rows: dict[int, dict[str, dict[int, dict[str, Any]]]],
    nonlinear_rows: dict[int, dict[int, dict[str, Any]]],
    seeds: list[int],
    milestones: list[int],
    pairwise: dict[str, dict[str, list[dict[str, float | int]]]],
    nonmonotone_count: int,
    max_curve_rmse_error: float,
) -> None:
    lines = [
        "# Three-way localization comparison: Gaussian, affine sigmoid, nonlinear sigmoid",
        "",
        f"Completed: {datetime_now()}. This comparison uses the same ten seeds and 100k, 500k, 1M, and 3M checkpoints as the completed Gaussian-versus-affine-sigmoid campaign.",
        "",
        "The new arm uses a separate per-network gate head, Dense(P, 32) → tanh → Dense(32, 16) → sigmoid, for each of the six field networks and global potential network V. It produces a B×16 gate matrix for each input batch and multiplies it into that network's first hidden activations. Gate parameters train end-to-end through the same RL-PINN losses; no gate-specific loss was added. The earlier Gaussian and affine-sigmoid runs are read-only comparators and were not rerun.",
        "",
        "The only architecture change from the affine sigmoid arm is the 32-unit tanh context layer before the output sigmoid. The ODE, data, batch/collocation flow, hidden PINN layers, boundary transform, optimizer, seeds, and epoch milestones are matched.",
        "",
        "## Figures",
        "",
        "![Four metrics for three localization arms](threeway_metric_trajectories.png)",
        "",
        "![Paired nonlinear-minus-comparator differences](threeway_paired_differences.png)",
        "",
        "![Potential predictions against theory at every checkpoint](threeway_potential_curves.png)",
        "",
        "![Potential-network gate probabilities at 3M](nonlinear_gate_profiles_3m.png)",
        "",
        "![Six field-network gate probabilities for every seed at 3M](nonlinear_field_gate_profiles_3m.png)",
        "",
        "![Legacy validation loss at the saved checkpoints](threeway_validation_loss.png)",
        "",
        "![Elapsed time to matched checkpoints](threeway_runtime.png)",
        "",
        f"Potential curves were reconstructed from saved checkpoints and checked against their recorded potential RMSE; maximum absolute RMSE difference was {max_curve_rmse_error:.3g}. Thin lines in the curve plot show individual seeds, thick lines show the ten-seed mean, and the dashed line is the theory.",
        "",
        "The activation figures show sigmoid gate probabilities, not post-gate hidden activations. Field-network profiles vary u from 0 to 1 at median σ and Va; potential-network profiles vary φ from 0 to 1.8. Each seed is kept in its own panel so neuron identities are not averaged across independently trained seeds.",
        "",
        "The loss figure plots legacy-grid validation unweighted MSE at the four saved checkpoints (current and best-so-far). Per-epoch optimizer training losses were not stored by this run.",
        "",
        "## Results (mean ± sample SD across ten seeds)",
        "",
        "Lower is better. Win counts compare nonlinear sigmoid with each reference on the same seed.",
        "",
        "| Epoch | Metric | Gaussian | Affine sigmoid | Nonlinear sigmoid | Nonlinear lower than Gaussian | Nonlinear lower than affine |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for epoch in milestones:
        for metric, label in METRICS.items():
            columns = [paired_values(old_rows, nonlinear_rows, seeds, epoch, method, metric) for method in METHODS]
            stats = [ci(values) for values in columns]
            wins_g = int(np.count_nonzero(columns[2] < columns[0]))
            wins_a = int(np.count_nonzero(columns[2] < columns[1]))
            sci = metric.startswith("legacy_")
            fmt = (lambda x: f"{x[0]:.3e} ± {x[3]:.2e}") if sci else (lambda x: f"{x[0]:.3f} ± {x[3]:.3f}")
            lines.append(f"| {MILESTONE_LABELS[epoch]} | {label} | {fmt(stats[0])} | {fmt(stats[1])} | {fmt(stats[2])} | {wins_g}/10 | {wins_a}/10 |")
    lines.extend(["", "## Paired 3M readout", ""])
    epoch = milestones[-1]
    for metric, label in (("potential_current_rmse_100pt_0_to_1p8", "potential RMSE"), ("legacy_validation_current_unweighted_mse", "legacy validation MSE")):
        nonlinear = paired_values(old_rows, nonlinear_rows, seeds, epoch, METHODS[2], metric)
        lines.append(f"For {label}, nonlinear sigmoid was lower than Gaussian in {int(np.count_nonzero(nonlinear < paired_values(old_rows, nonlinear_rows, seeds, epoch, METHODS[0], metric)))}/10 seeds and lower than affine sigmoid in {int(np.count_nonzero(nonlinear < paired_values(old_rows, nonlinear_rows, seeds, epoch, METHODS[1], metric)))}/10 seeds.")
        for comparator in METHODS[:2]:
            delta_row = pairwise[comparator][metric][-1]
            sci = metric.startswith("legacy_")
            number = (lambda value: f"{value:.3e}") if sci else (lambda value: f"{value:.3f}")
            lines.append(f"The paired mean difference (nonlinear − {LABELS[comparator]}) was {number(float(delta_row['mean_nonlinear_minus_comparator']))}, 95% t interval [{number(float(delta_row['ci_low']))}, {number(float(delta_row['ci_high']))}].")
        lines.append("")
    lines.extend([
        "An unconditional winner requires the metrics to agree; potential RMSE and legacy validation MSE are reported separately. This three-arm localization comparison still has no ungated baseline arm, so it does not establish that localization beats the baseline model.",
        "",
        "## Where each arm stands",
        "",
        "- **Gaussian localization:** best mean potential RMSE at 100k and highest measured short-probe speed; its 3M potential RMSE is higher than both neural gates.",
        "- **Affine sigmoid (single dense layer):** lowest mean potential RMSE at 500k and the simplest learned gate; its validation MSE is highest at 3M.",
        "- **Nonlinear sigmoid (Dense → tanh → Dense):** lowest 3M mean potential RMSE and validation MSE. Its potential-RMSE advantage over affine sigmoid is small and uncertain; the paired 95% interval crosses zero.",
        "",
        f"At 3M, {nonmonotone_count}/{len(seeds) * 16} nonlinear potential-gate neuron profiles were non-monotone on the plotted 51-point φ grid. This is a shape diagnostic, not proof that the gate has learned useful multi-hotspot localization.",
        "",
        "## Throughput",
        "",
    ])
    old_rates = old_metadata["comparison"]["throughput"]
    nonlinear_rates = [
        float(read_json(run_root / METHODS[2] / f"seed_{seed}" / "summary.json")["rate_probe"]["epochs_per_second"])
        for seed in seeds
    ]
    lines.append(f"Median 3-second rate probes: Gaussian {old_rates[METHODS[0]]['rate_probe_epochs_per_second_per_worker']['median']:.2f}, affine sigmoid {old_rates[METHODS[1]]['rate_probe_epochs_per_second_per_worker']['median']:.2f}, nonlinear sigmoid {float(np.median(nonlinear_rates)):.2f} epochs/s/worker. This short probe is concurrent and descriptive; it is not a controlled full-run speed benchmark.")
    median_runtime = {}
    for method in METHODS:
        samples = []
        for seed in seeds:
            history = nonlinear_rows[seed] if method == METHODS[2] else old_rows[seed][method]
            samples.append(float(history[milestones[-1]]["elapsed_sec"]))
        median_runtime[method] = float(np.median(samples))
    lines.append(
        "Median per-seed elapsed times at 3M: "
        + ", ".join(f"{LABELS[method]} {seconds / 3600.0:.2f} h" for method, seconds in median_runtime.items())
        + ". These include each seed's setup and evaluation time; concurrent worker scheduling makes them descriptive, not a controlled speed test."
    )
    lines.extend(["", "Raw nonlinear checkpoints and logs remain under the ignored `repro_runs/nonlinear_tanh_sigmoid_10seed_rlpinn_20261007/` directory. The CSV files in this folder contain the plotted metric and potential-curve values.", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def datetime_now() -> str:
    from datetime import datetime

    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")


def update_project_readme(
    old_rows: dict[int, dict[str, dict[int, dict[str, Any]]]],
    nonlinear_rows: dict[int, dict[int, dict[str, Any]]],
    seeds: list[int],
    milestones: list[int],
) -> None:
    readme = LOCALISATION_ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    start_marker = "## Completed exploratory RL-PINN gate comparison (2026-10)"
    end_marker = "## Repository layout"
    start = text.find(start_marker)
    end = text.find(end_marker, start + len(start_marker)) if start >= 0 else -1
    if start < 0 or end < 0:
        raise RuntimeError("Could not find the exploratory comparison section in localisation/README.md.")
    epoch = milestones[-1]
    potential = [paired_values(old_rows, nonlinear_rows, seeds, epoch, method, "potential_current_rmse_100pt_0_to_1p8") for method in METHODS]
    mse = [paired_values(old_rows, nonlinear_rows, seeds, epoch, method, "legacy_validation_current_unweighted_mse") for method in METHODS]
    section = "\n".join([
        "## Consolidated RL-PINN localization comparison (2026-10)",
        "",
        "Three completed matched ten-seed arms localize all six field networks and V at 100k, 500k, 1M, and 3M: Gaussian, affine sigmoid (`Dense -> sigmoid`), and nonlinear sigmoid (`Dense -> tanh -> Dense -> sigmoid`). Their milestone metrics, elapsed times, validation losses, potential curves, and gate profiles are consolidated in this [comparison report](results/nonlinear_tanh_sigmoid_10seed_20261007/RESULTS.md). Original campaign files remain read-only.",
        "",
        f"At 3M, mean potential RMSE was Gaussian {np.mean(potential[0]):.3f}, affine sigmoid {np.mean(potential[1]):.3f}, and nonlinear sigmoid {np.mean(potential[2]):.3f}. Mean legacy validation MSE was {np.mean(mse[0]):.3e}, {np.mean(mse[1]):.3e}, and {np.mean(mse[2]):.3e}, respectively.",
        "",
        "Where each shines: Gaussian has the lowest mean potential RMSE at 100k and the highest measured short-probe speed; affine sigmoid has the lowest mean potential RMSE at 500k and the simplest learned head; nonlinear sigmoid has the lowest 3M mean potential RMSE and validation MSE. The two sigmoid arms' 3M potential-RMSE difference is uncertain, and this comparison has no ungated baseline arm.",
        "",
        "![Three-arm checkpoint metrics](results/nonlinear_tanh_sigmoid_10seed_20261007/threeway_metric_trajectories.png)",
        "",
        "![Three-arm validation loss](results/nonlinear_tanh_sigmoid_10seed_20261007/threeway_validation_loss.png)",
        "",
        "![Three-arm per-seed elapsed time](results/nonlinear_tanh_sigmoid_10seed_20261007/threeway_runtime.png)",
        "",
        "![Matched potential predictions](results/nonlinear_tanh_sigmoid_10seed_20261007/threeway_potential_curves.png)",
        "",
        "![Nonlinear potential and field gate profiles](results/nonlinear_tanh_sigmoid_10seed_20261007/nonlinear_gate_profiles_3m.png)",
        "",
        "## Next step (running)",
        "",
        "A new ten-seed run is applying sparsity constraints to the existing nonlinear gate on the same six fields and V. The gate remains `Dense(P,32) -> tanh -> Dense(32,16) -> sigmoid`; per-neuron mean activity is capped at 0.25, while each input must retain total gate probability of at least 2. Both are soft penalties added to the original RL-PINN objective. Training uses the same seeds and 100k/500k/1M/3M checkpoints with eight workers. Run state and checkpoints are under `repro_runs/sparse_nonlinear_activity025_coverage2_10seed_20261010/`.",
        "",
    ])
    readme.write_text(text[:start] + section + text[end:], encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, default=DEFAULT_REFERENCE_ROOT)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    ref_root = args.reference_root.resolve()
    run_root = args.run_root.resolve()
    output = args.output_dir.resolve()
    metadata, old_rows = paired_plots.load_campaign(ref_root)
    seeds = [int(seed) for seed in metadata["config"]["seeds"]]
    milestones = [int(epoch) for epoch in metadata["config"]["milestones"]]
    nonlinear_rows = load_nonlinear_run(run_root, seeds, milestones)
    output.mkdir(parents=True, exist_ok=True)

    potential_curves = load_old_curves(
        LOCALISATION_ROOT / "results" / "paired_gaussian_sigmoid_10seed_20261007" / "potential_curves_long.csv",
        seeds,
        milestones,
    )
    new_curves, max_error = reconstruct_new_curves(run_root, nonlinear_rows, seeds, milestones)
    potential_curves.update(new_curves)
    nonmonotone = plot_nonlinear_gate_profiles(output / "nonlinear_gate_profiles_3m.png", nonlinear_rows, seeds)
    plot_field_gate_profiles(output / "nonlinear_field_gate_profiles_3m.png", nonlinear_rows, seeds)
    plot_validation_loss(output / "threeway_validation_loss.png", old_rows, nonlinear_rows, seeds, milestones)
    plot_runtime(output / "threeway_runtime.png", old_rows, nonlinear_rows, seeds, milestones)
    plot_metrics(output / "threeway_metric_trajectories.png", old_rows, nonlinear_rows, seeds, milestones)
    pairwise = plot_paired_differences(output / "threeway_paired_differences.png", old_rows, nonlinear_rows, seeds, milestones)
    plot_potential_curves(output / "threeway_potential_curves.png", potential_curves, seeds, milestones)
    write_metrics_csv(output / "threeway_metrics_long.csv", old_rows, nonlinear_rows, seeds, milestones)
    write_curve_csv(output / "threeway_potential_curves_long.csv", potential_curves, seeds, milestones)
    write_report(output / "RESULTS.md", run_root, metadata, old_rows, nonlinear_rows, seeds, milestones, pairwise, nonmonotone, max_error)
    update_project_readme(old_rows, nonlinear_rows, seeds, milestones)
    comparison = {
        "seeds": seeds,
        "milestones": milestones,
        "methods": list(METHODS),
        "pairwise_nonlinear_differences": pairwise,
        "nonlinear_nonmonotone_potential_profiles_at_3m": nonmonotone,
        "potential_curve_max_rmse_reconstruction_error": max_error,
    }
    (output / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    expected = [
        "RESULTS.md",
        "comparison.json",
        "threeway_metric_trajectories.png",
        "threeway_paired_differences.png",
        "threeway_potential_curves.png",
        "nonlinear_gate_profiles_3m.png",
        "nonlinear_field_gate_profiles_3m.png",
        "threeway_validation_loss.png",
        "threeway_runtime.png",
        "threeway_metrics_long.csv",
        "threeway_potential_curves_long.csv",
    ]
    for name in expected:
        path = output / name
        if not path.is_file() or not path.stat().st_size:
            raise RuntimeError(f"Missing or empty comparison artifact: {path}")
    print(json.dumps({
        "status": "completed",
        "seeds": len(seeds),
        "milestones": milestones,
        "nonlinear_gate_nonmonotone_neurons_3m": nonmonotone,
        "nonlinear_gate_neurons_total": len(seeds) * 16,
        "potential_curves": len(potential_curves),
        "potential_curve_rmse_max_abs_error": max_error,
        "outputs": [str(output / name) for name in expected],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
