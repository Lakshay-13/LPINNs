#!/usr/bin/env python3
"""Compare matched Gaussian and neural-gate localization campaigns."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from scipy.stats import t

import paired_gaussian_sigmoid_rlpinn as runner
import plot_nonlinear_gate_comparison as nonlinear_plots
import plot_paired_gaussian_sigmoid_results as paired_plots
import minimal_k2_gaussian_rlpinn as gaussian_base


HERE = Path(__file__).resolve()
LOCALISATION_ROOT = HERE.parents[1]
DEFAULT_REFERENCE_ROOT = LOCALISATION_ROOT / "repro_runs" / "paired_gaussian_sigmoid_10seed_rlpinn_20261005"
DEFAULT_NONLINEAR_ROOT = LOCALISATION_ROOT / "repro_runs" / "nonlinear_tanh_sigmoid_10seed_rlpinn_20261007"
DEFAULT_SPARSE_ROOT = LOCALISATION_ROOT / "repro_runs" / "sparse_nonlinear_activity050_coverage5_10seed_20261011"
DEFAULT_OUTPUT = LOCALISATION_ROOT / "results" / "localization_gate_comparison_20261013"

METHODS = (
    "gaussian_both",
    "neural_sigmoid_both",
    "nonlinear_tanh_sigmoid_both",
    runner.SPARSE_NONLINEAR_METHOD,
)
LABELS = {
    METHODS[0]: "Single Gaussian (K=1)",
    METHODS[1]: "Affine sigmoid",
    METHODS[2]: "Nonlinear sigmoid",
    METHODS[3]: "Sparse nonlinear .5/5",
}
COLORS = {
    METHODS[0]: "#0072B2",
    METHODS[1]: "#D55E00",
    METHODS[2]: "#009E73",
    METHODS[3]: "#CC79A7",
}
MARKERS = {METHODS[0]: "o", METHODS[1]: "s", METHODS[2]: "^", METHODS[3]: "D"}
STYLES = {METHODS[0]: "-", METHODS[1]: "--", METHODS[2]: "-.", METHODS[3]: ":"}
MILESTONES = (100_000, 500_000, 1_000_000, 3_000_000)
MILESTONE_LABELS = {100_000: "100k", 500_000: "500k", 1_000_000: "1M", 3_000_000: "3M"}
METRICS = {
    "potential_current_rmse_100pt_0_to_1p8": "Potential RMSE, current",
    "potential_best_rmse_100pt_0_to_1p8": "Potential RMSE, best-so-far",
    "legacy_validation_current_unweighted_mse": "Validation MSE, current",
    "legacy_validation_best_unweighted_mse": "Validation MSE, best-so-far",
}
CURRENT_METRICS = (
    "potential_current_rmse_100pt_0_to_1p8",
    "legacy_validation_current_unweighted_mse",
)
NOTIFYME_URL = "https://www.nextgenaischool.in/api/notifyme/send"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def notifyme(status: str, output: Path, summary: str) -> str | None:
    token = os.environ.get("NOTIFYME_BEARER_TOKEN")
    if not token:
        return "NOTIFYME_BEARER_TOKEN is unavailable"
    title = "MTP LPINNs - Four-Way Gate Comparison " + ("Complete" if status == "completed" else "Failed")
    body = (
        "Project: MTP/LPINNs\n"
        "Task: Four-way localization-gate comparison graphs and project summary\n"
        f"Status: {status}\n"
        f"{'Error' if status != 'completed' else 'Summary'}: {summary}\n"
        f"Artifacts: {output}"
    )
    request = Request(
        NOTIFYME_URL,
        data=json.dumps({"title": title, "body": body, "actionType": "open_history"}).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    last_error = None
    for attempt in range(1, 4):
        try:
            with urlopen(request, timeout=20) as response:
                if 200 <= response.status < 300:
                    return None
                last_error = f"HTTP {response.status}"
        except (URLError, TimeoutError, OSError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        if attempt < 3:
            time.sleep(attempt)
    return last_error or "unknown notification error"


def ci(values: np.ndarray) -> tuple[float, float, float, float]:
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    half = float(t.ppf(0.975, len(values) - 1) * sd / math.sqrt(len(values))) if len(values) > 1 else 0.0
    return mean, mean - half, mean + half, sd


def load_sparse_run(
    run_root: Path, seeds: list[int], milestones: list[int]
) -> dict[int, dict[int, dict[str, Any]]]:
    config = read_json(run_root / "config.json")
    state = read_json(run_root / "run_state.json")
    summary = read_json(run_root / "summary.json")
    if config.get("seeds") != seeds or config.get("milestones") != milestones:
        raise RuntimeError("Sparse run seed or milestone manifest does not match the reference campaign.")
    if state.get("status") != "completed" or summary.get("status") != "completed" or summary.get("failures"):
        raise RuntimeError("Sparse gate campaign is not fully completed; comparison plotting is deferred.")

    rows: dict[int, dict[int, dict[str, Any]]] = {}
    for seed in seeds:
        seed_dir = run_root / METHODS[3] / f"seed_{seed}"
        seed_summary = read_json(seed_dir / "summary.json")
        progress = read_json(seed_dir / "progress.json")
        history = seed_summary.get("history", [])
        epochs = [int(row["optimizer_epoch"]) for row in history]
        if (
            seed_summary.get("status") != "completed"
            or int(seed_summary.get("completed_through_epoch", 0)) != milestones[-1]
            or progress.get("status") != "completed"
            or int(progress.get("completed_epochs", 0)) != milestones[-1]
            or epochs != [50, *milestones]
            or any(not (seed_dir / f"checkpoint_{epoch:07d}.pt").is_file() for epoch in milestones)
        ):
            raise RuntimeError(f"Incomplete sparse summary, progress, history, or checkpoints for seed {seed}.")
        by_epoch = {int(row["optimizer_epoch"]): row for row in history}
        rows[seed] = {epoch: by_epoch[epoch] for epoch in milestones}
    return rows


def combine_rows(
    old_rows: dict[int, dict[str, dict[int, dict[str, Any]]]],
    nonlinear_rows: dict[int, dict[int, dict[str, Any]]],
    sparse_rows: dict[int, dict[int, dict[str, Any]]],
    seeds: list[int],
) -> dict[int, dict[str, dict[int, dict[str, Any]]]]:
    result: dict[int, dict[str, dict[int, dict[str, Any]]]] = {}
    for seed in seeds:
        result[seed] = {
            METHODS[0]: old_rows[seed][METHODS[0]],
            METHODS[1]: old_rows[seed][METHODS[1]],
            METHODS[2]: nonlinear_rows[seed],
            METHODS[3]: sparse_rows[seed],
        }
    return result


def add_warmup_rows(
    rows: dict[int, dict[str, dict[int, dict[str, Any]]]],
    roots: dict[str, Path],
    seeds: list[int],
) -> None:
    for seed in seeds:
        for method, root in roots.items():
            summary = read_json(root / method / f"seed_{seed}" / "summary.json")
            warmup = next((row for row in summary.get("history", []) if int(row["optimizer_epoch"]) == 50), None)
            if warmup is None:
                raise RuntimeError(f"Missing saved 50-epoch warm-up validation row: {method}, seed={seed}.")
            rows[seed][method][50] = warmup


def metric_values(
    rows: dict[int, dict[str, dict[int, dict[str, Any]]]],
    seeds: list[int],
    method: str,
    epoch: int,
    metric: str,
) -> np.ndarray:
    return np.asarray([rows[seed][method][epoch][metric] for seed in seeds], dtype=float)


def plot_metric_trajectories(output: Path, rows: dict[int, dict[str, dict[int, dict[str, Any]]]], seeds: list[int], milestones: list[int]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10), sharex=True, constrained_layout=True)
    for ax, (metric, title) in zip(axes.flat, METRICS.items()):
        for method in METHODS:
            values = np.stack([metric_values(rows, seeds, method, epoch, metric) for epoch in milestones], axis=1)
            for curve in values:
                ax.plot(milestones, curve, color=COLORS[method], alpha=0.12, linewidth=0.8)
            means, lows, highs = [], [], []
            for column in values.T:
                mean, low, high, _ = ci(column)
                means.append(mean)
                lows.append(low)
                highs.append(high)
            means = np.asarray(means)
            ax.errorbar(
                milestones,
                means,
                yerr=np.vstack((means - np.asarray(lows), np.asarray(highs) - means)),
                color=COLORS[method], marker=MARKERS[method], linestyle=STYLES[method],
                linewidth=2, markersize=5, capsize=3, label=LABELS[method],
            )
        ax.set_xlim(0, milestones[-1])
        ax.set_xticks([0, 500_000, 1_000_000, 1_500_000, 2_000_000, 2_500_000, 3_000_000], ["0", "0.5M", "1M", "1.5M", "2M", "2.5M", "3M"])
        ax.set_title(title)
        ax.set_xlabel("Optimizer epochs")
        ax.set_ylabel("Unweighted MSE (log scale)" if metric.startswith("legacy_") else "RMSE")
        if metric.startswith("legacy_"):
            ax.set_yscale("log")
        ax.grid(True, which="major", alpha=0.25)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("Four matched localization gates: mean ± 95% t interval (n=10 paired seeds)", y=1.08, fontsize=14)
    fig.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_validation_loss(
    output: Path,
    rows: dict[int, dict[str, dict[int, dict[str, Any]]]],
    seeds: list[int],
    milestones: list[int],
    loss_epochs: list[int],
) -> None:
    metrics = (
        ("legacy_validation_current_unweighted_mse", "Current checkpoint"),
        ("legacy_validation_best_unweighted_mse", "Best-so-far checkpoint"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), sharey=True, constrained_layout=True)
    for ax, (metric, title) in zip(axes, metrics):
        for method in METHODS:
            values = np.stack([metric_values(rows, seeds, method, epoch, metric) for epoch in loss_epochs], axis=1)
            for curve in values:
                ax.plot(loss_epochs, curve, color=COLORS[method], alpha=0.12, linewidth=0.75)
            stats = [ci(column) for column in values.T]
            means = np.asarray([row[0] for row in stats])
            ax.errorbar(
                loss_epochs, means,
                yerr=np.vstack((means - [row[1] for row in stats], [row[2] for row in stats] - means)),
                color=COLORS[method], marker=MARKERS[method], linestyle=STYLES[method],
                linewidth=2, markersize=5, capsize=3, label=LABELS[method],
            )
        ax.set_yscale("log")
        ax.set_xlim(0, milestones[-1])
        ax.set_xticks([0, 500_000, 1_000_000, 1_500_000, 2_000_000, 2_500_000, 3_000_000], ["0", "0.5M", "1M", "1.5M", "2M", "2.5M", "3M"])
        ax.set_title(title)
        ax.set_xlabel("Optimizer epochs")
        ax.set_ylabel("Legacy validation unweighted MSE (log scale)")
        ax.grid(True, which="major", alpha=0.25)
    axes[0].legend(frameon=False)
    fig.suptitle("Saved validation-MSE trajectory (linear iteration axis; mean ± 95% t interval)", fontsize=14)
    fig.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_runtime(output: Path, rows: dict[int, dict[str, dict[int, dict[str, Any]]]], seeds: list[int], milestones: list[int]) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 5.8), constrained_layout=True)
    for method in METHODS:
        values = np.asarray([[rows[s][method][epoch]["elapsed_sec"] for epoch in milestones] for s in seeds], dtype=float)
        stats = [ci(column) for column in values.T]
        means = np.asarray([row[0] for row in stats])
        ax.errorbar(
            milestones, means / 3600,
            yerr=np.vstack((means - [row[1] for row in stats], [row[2] for row in stats] - means)) / 3600,
            color=COLORS[method], marker=MARKERS[method], linestyle=STYLES[method],
            linewidth=2, markersize=5, capsize=3, label=LABELS[method],
        )
    ax.set_xscale("log")
    ax.set_xticks(milestones, [MILESTONE_LABELS[e] for e in milestones])
    ax.set_xlabel("Optimizer epochs")
    ax.set_ylabel("Elapsed hours per seed (mean ± 95% t interval)")
    ax.set_title("Per-seed wall time at matched checkpoints")
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(frameon=False)
    fig.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_sparse_differences(output: Path, rows: dict[int, dict[str, dict[int, dict[str, Any]]]], seeds: list[int], milestones: list[int]) -> dict[str, Any]:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), sharex=True, constrained_layout=True)
    result: dict[str, Any] = {}
    comparators = METHODS[:3]
    labels = {
        CURRENT_METRICS[0]: "Potential RMSE",
        CURRENT_METRICS[1]: "Validation MSE",
    }
    for column, comparator in enumerate(comparators):
        result[comparator] = {}
        for row_index, metric in enumerate(CURRENT_METRICS):
            ax = axes[row_index, column]
            stats_rows = []
            means, lows, highs = [], [], []
            wins = []
            for epoch in milestones:
                delta = metric_values(rows, seeds, METHODS[3], epoch, metric) - metric_values(rows, seeds, comparator, epoch, metric)
                mean, low, high, sd = ci(delta)
                means.append(mean)
                lows.append(low)
                highs.append(high)
                wins.append(int(np.count_nonzero(delta < 0)))
                stats_rows.append({"epoch": epoch, "mean_sparse_minus_comparator": mean, "sample_sd": sd, "ci_low": low, "ci_high": high, "sparse_lower_count": wins[-1]})
            result[comparator][metric] = stats_rows
            means = np.asarray(means)
            ax.axhline(0, color="#333333", linewidth=1, linestyle=":")
            ax.errorbar(milestones, means, yerr=np.vstack((means - lows, highs - means)), color=COLORS[METHODS[3]], marker="D", linewidth=2, capsize=3)
            ax.set_xscale("log")
            ax.set_xticks(milestones, [MILESTONE_LABELS[e] for e in milestones])
            ax.set_title(f"Sparse − {LABELS[comparator]}: {labels[metric]}")
            ax.set_xlabel("Optimizer epochs")
            ax.set_ylabel("Negative favors sparse gate")
            ax.grid(True, alpha=0.25)
    fig.suptitle("Paired per-seed sparse-gate differences (mean ± 95% paired t interval; n=10)", fontsize=14)
    fig.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return result


def plot_sparse_constraints(
    output: Path,
    sparse_rows: dict[int, dict[int, dict[str, Any]]],
    seeds: list[int],
    activity_budget: float,
    coverage_floor: float,
) -> dict[str, float]:
    networks = [f"field_{i}" for i in range(1, 7)] + ["V"]
    names = [f"F{i}" for i in range(1, 7)] + ["V"]
    values: dict[str, list[list[float]]] = {
        "mean_gate_probability": [[] for _ in networks],
        "max_neuron_mean_gate_probability": [[] for _ in networks],
        "mean_gate_mass_per_input": [[] for _ in networks],
        "fraction_inputs_below_coverage_floor": [[] for _ in networks],
    }
    for seed in seeds:
        row = sparse_rows[seed][3_000_000]
        items = {item["network"]: item for item in row["sparsity_by_network"]}
        if set(items) != set(networks):
            raise RuntimeError(f"Sparse diagnostics omit a gate network at 3M for seed {seed}.")
        for index, network in enumerate(networks):
            for metric in values:
                values[metric][index].append(float(items[network][metric]))

    specs = [
        ("mean_gate_probability", "Mean gate probability", activity_budget, f"Activity budget {activity_budget:g}"),
        ("max_neuron_mean_gate_probability", "Largest neuron mean gate probability", activity_budget, f"Activity limit {activity_budget:g} (soft)"),
        ("mean_gate_mass_per_input", "Mean gate mass per input", coverage_floor, f"Coverage floor {coverage_floor:g}"),
        ("fraction_inputs_below_coverage_floor", "Inputs below coverage floor (%)", 0.0, "No violations"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9), constrained_layout=True)
    for ax, (metric, title, threshold, threshold_label) in zip(axes.flat, specs):
        data = values[metric]
        if metric == "fraction_inputs_below_coverage_floor":
            data = [[100 * item for item in group] for group in data]
            threshold = 0.0
        bp = ax.boxplot(data, patch_artist=True, showmeans=True, widths=0.65)
        ax.set_xticks(np.arange(1, len(names) + 1), names)
        for box in bp["boxes"]:
            box.set_facecolor("#D8EAF3")
        for median in bp["medians"]:
            median.set_color("#0072B2")
        ax.axhline(threshold, color="#D55E00", linestyle="--", linewidth=1.4, label=threshold_label)
        ax.set_title(title)
        ax.set_xlabel("PINN gate network")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)
        if metric == "fraction_inputs_below_coverage_floor":
            ax.set_ylabel("Percent of probe inputs")
        elif metric == "mean_gate_mass_per_input":
            ax.set_ylabel("Sum of 16 gates")
        else:
            ax.set_ylabel("Probability")
    fig.suptitle("Sparse-gate constraint diagnostics at 3M (10 seeds per network)", fontsize=14)
    fig.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(fig)

    flattened_activity = [x for group in values["mean_gate_probability"] for x in group]
    flattened_max = [x for group in values["max_neuron_mean_gate_probability"] for x in group]
    flattened_mass = [x for group in values["mean_gate_mass_per_input"] for x in group]
    flattened_coverage = [x for group in values["fraction_inputs_below_coverage_floor"] for x in group]
    return {
        "mean_gate_probability_across_seed_network_pairs": float(np.mean(flattened_activity)),
        "maximum_single_neuron_mean_gate_probability": float(np.max(flattened_max)),
        "seed_network_pairs_with_any_neuron_over_activity_budget": float(np.mean(np.asarray(flattened_max) > activity_budget)),
        "mean_gate_mass_per_input_across_seed_network_pairs": float(np.mean(flattened_mass)),
        "mean_fraction_inputs_below_coverage_floor": float(np.mean(flattened_coverage)),
        "max_fraction_inputs_below_coverage_floor": float(np.max(flattened_coverage)),
    }


def plot_sparse_gate_profiles(output: Path, sparse_rows: dict[int, dict[int, dict[str, Any]]], seeds: list[int]) -> None:
    neuron_count = 16
    neuron_cmap = plt.get_cmap("turbo", neuron_count)
    fig, axes = plt.subplots(7, len(seeds), figsize=(21, 13), sharex="row", sharey=True, constrained_layout=True)
    for col, seed in enumerate(seeds):
        row = sparse_rows[seed][3_000_000]
        field_profiles = row.get("gate_profiles_by_field_neuron_at_median_parameters")
        potential_profiles = row.get("gate_profiles_by_potential_neuron_at_phi")
        if field_profiles is None or len(field_profiles) != 6 or potential_profiles is None or len(potential_profiles) != neuron_count:
            raise RuntimeError(f"Missing sparse gate profiles at 3M for seed {seed}.")
        for network_index in range(7):
            ax = axes[network_index, col]
            profiles = field_profiles[network_index] if network_index < 6 else potential_profiles
            x = np.linspace(0.0, 1.0, len(profiles[0])) if network_index < 6 else np.linspace(0.0, 1.8, len(profiles[0]))
            if len(profiles) != neuron_count or any(len(profile) != len(x) for profile in profiles):
                raise RuntimeError(f"Malformed sparse gate profiles at 3M for seed {seed}.")
            for neuron, profile in enumerate(profiles):
                ax.plot(x, profile, color=neuron_cmap(neuron), linewidth=0.72, alpha=0.88)
            ax.set_ylim(-0.03, 1.03)
            ax.grid(True, alpha=0.15)
            if network_index == 0:
                ax.set_title(f"seed {seed}", fontsize=8)
            if col == 0:
                ax.set_ylabel(f"{'F' + str(network_index + 1) if network_index < 6 else 'V'} gate\nprobability")
            if network_index == 6:
                ax.set_xlabel("φ" if network_index == 6 else "u")
            elif network_index == 5:
                ax.set_xlabel("u")
    sm = ScalarMappable(norm=Normalize(vmin=0, vmax=neuron_count - 1), cmap=neuron_cmap)
    colorbar = fig.colorbar(sm, ax=list(axes.flat), shrink=0.8, pad=0.008)
    colorbar.set_label("First-layer neuron index")
    fig.suptitle("Sparse nonlinear gate profiles at 3M (each seed; no cross-seed neuron averaging)", fontsize=14)
    fig.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(fig)


def load_old_curves(path: Path, seeds: list[int], milestones: list[int]) -> dict[tuple[int, str, int], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    return nonlinear_plots.load_old_curves(path, seeds, milestones)


def reconstruct_curves(
    run_root: Path,
    rows: dict[int, dict[int, dict[str, Any]]],
    method: str,
    seeds: list[int],
    milestones: list[int],
) -> tuple[dict[tuple[int, str, int], tuple[np.ndarray, np.ndarray, np.ndarray]], float]:
    curves: dict[tuple[int, str, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    max_error = 0.0
    for seed in seeds:
        env = runner.make_env(method)
        seed_dir = run_root / method / f"seed_{seed}"
        for epoch in milestones:
            checkpoint = seed_dir / f"checkpoint_{epoch:07d}.pt"
            loaded_epoch = gaussian_base.load_checkpoint(env, checkpoint)
            if loaded_epoch != epoch:
                raise RuntimeError(f"Checkpoint epoch mismatch at {checkpoint}.")
            with runner.torch.no_grad():
                phi, prediction, theory = env.get_potential_curve(best=False)
            phi = np.asarray(phi, dtype=float)
            prediction = np.asarray(prediction, dtype=float)
            theory = np.asarray(theory, dtype=float)
            recorded = float(rows[seed][epoch]["potential_current_rmse_100pt_0_to_1p8"])
            reconstructed = float(np.sqrt(np.mean((prediction - theory) ** 2)))
            error = abs(recorded - reconstructed)
            max_error = max(max_error, error)
            if not math.isclose(recorded, reconstructed, rel_tol=1e-7, abs_tol=1e-9):
                raise RuntimeError(f"Potential RMSE mismatch for {method} seed={seed}, epoch={epoch}: {recorded} vs {reconstructed}.")
            curves[(seed, method, epoch)] = (phi, prediction, theory)
    if max_error > 5e-7:
        raise RuntimeError(f"Potential curve verification tolerance exceeded for {method}: {max_error}.")
    return curves, max_error


def potential_rmse_summary(
    curves: dict[tuple[int, str, int], tuple[np.ndarray, np.ndarray, np.ndarray]],
    seeds: list[int],
    epoch: int,
) -> tuple[dict[str, dict[str, tuple[float, float, float, float]]], list[dict[str, Any]]]:
    summary: dict[str, dict[str, tuple[float, float, float, float]]] = {}
    per_seed: list[dict[str, Any]] = []
    for method in METHODS:
        full_domain: list[float] = []
        through_1p6: list[float] = []
        for seed in seeds:
            phi, prediction, theory = curves[(seed, method, epoch)]
            cutoff = phi <= 1.6 + 1e-12
            if not cutoff.any() or not math.isclose(float(phi[cutoff][-1]), 1.6, rel_tol=0, abs_tol=1e-6):
                raise RuntimeError(f"Potential grid for {method} seed={seed} does not include phi=1.6.")
            rmse_full = float(np.sqrt(np.mean((prediction - theory) ** 2)))
            rmse_1p6 = float(np.sqrt(np.mean((prediction[cutoff] - theory[cutoff]) ** 2)))
            full_domain.append(rmse_full)
            through_1p6.append(rmse_1p6)
            per_seed.append({
                "seed": seed,
                "method": LABELS[method],
                "optimizer_epoch": epoch,
                "rmse_phi_0_to_1p8": rmse_full,
                "rmse_phi_0_to_1p6": rmse_1p6,
            })
        summary[method] = {
            "phi_0_to_1p8": ci(np.asarray(full_domain, dtype=float)),
            "phi_0_to_1p6": ci(np.asarray(through_1p6, dtype=float)),
        }
    return summary, per_seed


def write_potential_rmse_csv(path: Path, per_seed: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["seed", "method", "optimizer_epoch", "rmse_phi_0_to_1p8", "rmse_phi_0_to_1p6"])
        writer.writeheader()
        writer.writerows(per_seed)


def plot_potential_curves(output: Path, curves: dict[tuple[int, str, int], tuple[np.ndarray, np.ndarray, np.ndarray]], seeds: list[int], milestones: list[int]) -> None:
    fig, axes = plt.subplots(4, len(milestones), figsize=(17, 13), sharex=True, sharey=True, constrained_layout=True)
    for row_index, method in enumerate(METHODS):
        for col_index, epoch in enumerate(milestones):
            ax = axes[row_index, col_index]
            predictions = []
            theory = None
            for seed in seeds:
                phi, prediction, theory = curves[(seed, method, epoch)]
                ax.plot(phi, prediction, color=COLORS[method], alpha=0.15, linewidth=0.65)
                predictions.append(prediction)
            mean = np.mean(np.stack(predictions), axis=0)
            ax.plot(phi, mean, color=COLORS[method], linewidth=2.0, label="Mean of 10 seeds")
            ax.plot(phi, theory, color="#222222", linestyle="--", linewidth=1.25, label="Theory")
            ax.set_title(f"{LABELS[method]} · {MILESTONE_LABELS[epoch]}")
            ax.grid(True, alpha=0.2)
            if row_index == len(METHODS) - 1:
                ax.set_xlabel("Potential input φ")
            if col_index == 0:
                ax.set_ylabel("Potential V(φ)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Potential predictions from matched saved checkpoints (10 paired seeds)", y=1.045, fontsize=14)
    fig.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(fig)


def write_metrics_csv(path: Path, rows: dict[int, dict[str, dict[int, dict[str, Any]]]], seeds: list[int], milestones: list[int]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["seed", "method", "optimizer_epoch", *METRICS])
        for seed in seeds:
            for method in METHODS:
                for epoch in milestones:
                    row = rows[seed][method][epoch]
                    writer.writerow([seed, LABELS[method], epoch, *[row[metric] for metric in METRICS]])


def write_curve_csv(path: Path, curves: dict[tuple[int, str, int], tuple[np.ndarray, np.ndarray, np.ndarray]], seeds: list[int], milestones: list[int]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["seed", "method", "optimizer_epoch", "phi", "predicted_potential", "theory_potential"])
        for seed in seeds:
            for method in METHODS:
                for epoch in milestones:
                    phi, prediction, theory = curves[(seed, method, epoch)]
                    writer.writerows([seed, LABELS[method], epoch, float(x), float(y), float(target)] for x, y, target in zip(phi, prediction, theory))


def fmt(mean: float, sd: float, metric: str) -> str:
    return f"{mean:.3e} ± {sd:.2e}" if metric.startswith("legacy_") else f"{mean:.3f} ± {sd:.3f}"


def write_report(
    path: Path,
    rows: dict[int, dict[str, dict[int, dict[str, Any]]]],
    sparse_rows: dict[int, dict[int, dict[str, Any]]],
    seeds: list[int],
    milestones: list[int],
    pairwise: dict[str, Any],
    constraint_stats: dict[str, float],
    curve_error: float,
    activity_budget: float,
    coverage_floor: float,
    rmse_summary: dict[str, dict[str, tuple[float, float, float, float]]],
    reference_metadata: dict[str, Any],
    nonlinear_root: Path,
    sparse_root: Path,
) -> None:
    lines = [
        "# Four-way RL-PINN localization-gate comparison",
        "",
        f"Completed: {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z')}. All four methods use the same ten seeds and checkpoints at 100k, 500k, 1M, and 3M. The single learned Gaussian (K=1) and affine sigmoid are loaded from their paired reference campaign; nonlinear and sparse nonlinear gates use their saved runs. The prior coverage-2 sparse run is excluded.",
        "",
        f"All neural-gate arms produce a separate B×16 gate for each of the six field networks and potential network V, then multiply it into that network's first hidden activations. The affine arm uses Dense(P,16)→sigmoid; the nonlinear arms use Dense(P,32)→tanh→Dense(32,16)→sigmoid. The sparse arm adds soft penalties with activity budget {activity_budget:g} and coverage floor {coverage_floor:g}: 100×mean_j relu(mean_x(G[x,j])−{activity_budget:g})² and 100×mean_x relu({coverage_floor:g}−sum_j G[x,j])². It is trained end-to-end with the original RL-PINN losses.",
        "",
        "## Combined figures",
        "",
        "![Four-method checkpoint metrics](fourway_metric_trajectories.png)",
        "",
        "![Four-method validation loss](fourway_validation_loss.png)",
        "",
        "The validation-loss x-axis is linear in optimizer epochs. The saved curve points are the 50-epoch warm-up and 100k, 500k, 1M, and 3M validation checkpoints; y is logarithmic to show the full loss range. Per-iteration optimizer training losses were not recorded.",
        "",
        "![Four-method elapsed time](fourway_runtime.png)",
        "",
        "![Four-method paired potential curves](fourway_potential_curves.png)",
        "",
        "![Final 3M potential predictions with both domain RMSEs](three_m_potential_predictions.png)",
        "",
        "![Final 3M gate activation heatmaps](three_m_gate_activation_heatmaps.png)",
        "",
        "![Final 3M validation-MSE trajectory with linear iteration axis](three_m_validation_mse_trajectory.png)",
        "",
        "![Sparse gate constraint diagnostics](sparse_constraint_diagnostics_3m.png)",
        "",
        "![Sparse gate probability profiles](sparse_gate_profiles_3m.png)",
        "",
        "![Paired sparse minus previous method comparisons](sparse_paired_differences.png)",
        "",
        f"Potential predictions were reconstructed from all saved checkpoints. The maximum absolute difference between reconstructed and recorded current potential RMSE was {curve_error:.3g}.",
        "",
        "The thin potential curves are individual seeds; the bold curve is the mean prediction and the dashed curve is theory. The 3M potential figure reports both per-seed RMSE over φ∈[0,1.8] and over φ∈[0,1.6]. The activation heatmap shows each of the 16 first-layer gate probabilities over the coordinate domain for every seed/network. The loss figure connects the saved validation-MSE checkpoints, including the 50-epoch warm-up point; optimizer-epoch x is linear and MSE y is logarithmic. Per-iteration optimizer training losses were not recorded, so no dense trace is interpolated.",
        "",
        "## 3M potential RMSE by domain (mean ± sample SD, n=10)",
        "",
        "RMSE is computed per seed from the saved 100-point potential curve, then summarized across the ten matched seeds. The [0,1.6] calculation includes 89 grid points and includes φ=1.6.",
        "",
        "| Method | RMSE φ∈[0,1.8] | RMSE φ∈[0,1.6] |",
        "|---|---:|---:|",
    ]
    for method in METHODS:
        full = rmse_summary[method]["phi_0_to_1p8"]
        trunc = rmse_summary[method]["phi_0_to_1p6"]
        lines.append(f"| {LABELS[method]} | {full[0]:.3f} ± {full[3]:.3f} | {trunc[0]:.3f} ± {trunc[3]:.3f} |")
    lines.extend([
        "",
        "## Results (mean ± sample SD, n=10)",
        "",
        "Lower is better. The win-count columns compare the sparse arm against each earlier method on matched seeds.",
        "",
        "| Epoch | Metric | Single Gaussian (K=1) | Affine sigmoid | Nonlinear sigmoid | Sparse nonlinear | Sparse lower than K=1 / affine / nonlinear |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ])
    for epoch in milestones:
        for metric, label in METRICS.items():
            vectors = [metric_values(rows, seeds, method, epoch, metric) for method in METHODS]
            stats = [ci(values) for values in vectors]
            wins = [int(np.count_nonzero(vectors[3] < vectors[i])) for i in range(3)]
            lines.append(
                f"| {MILESTONE_LABELS[epoch]} | {label} | "
                + " | ".join(fmt(item[0], item[3], metric) for item in stats)
                + f" | {wins[0]}/10 / {wins[1]}/10 / {wins[2]}/10 |"
            )

    lines.extend(["", "## Does the sparse gate perform better?", ""])
    for metric, label in ((CURRENT_METRICS[0], "potential RMSE"), (CURRENT_METRICS[1], "legacy validation MSE")):
        vals = [metric_values(rows, seeds, method, milestones[-1], metric) for method in METHODS]
        rank = sorted(zip((float(np.mean(v)) for v in vals), METHODS))
        best_number = f"{rank[0][0]:.3e}" if metric.startswith("legacy_") else f"{rank[0][0]:.3f}"
        lines.append(f"At 3M, the best ten-seed mean {label} is {LABELS[rank[0][1]]} ({best_number}).")
        for comparator in METHODS[:3]:
            stat = pairwise[comparator][metric][-1]
            number = (lambda x: f"{x:.3e}") if metric.startswith("legacy_") else (lambda x: f"{x:.3f}")
            lines.append(
                f"Sparse minus {LABELS[comparator]}: mean paired difference {number(float(stat['mean_sparse_minus_comparator']))}, "
                f"95% paired t interval [{number(float(stat['ci_low']))}, {number(float(stat['ci_high']))}], "
                f"sparse lower in {int(stat['sparse_lower_count'])}/10 seeds."
            )
        lines.append("")
    lines.extend([
        "A lower mean alone is not enough to call a winner; inspect the paired intervals and both metrics. Potential RMSE and legacy validation MSE can disagree. These four arms do not include an ungated control, so they do not establish whether localization beats the baseline PINN.",
        "",
        "## Where each method shines",
        "",
    ])
    for epoch in milestones:
        entries = []
        for metric, label in METRICS.items():
            means = {method: float(np.mean(metric_values(rows, seeds, method, epoch, metric))) for method in METHODS}
            best = min(means.values())
            winners = [LABELS[method] for method, value in means.items() if math.isclose(value, best, rel_tol=1e-9, abs_tol=1e-12)]
            entries.append(f"{label}: {', '.join(winners)}")
        lines.append(f"- **{MILESTONE_LABELS[epoch]}:** " + "; ".join(entries) + ".")
    lines.extend([
        "",
        "## Sparse constraints at 3M",
        "",
        f"Across all 70 seed/network pairs, mean gate probability was {constraint_stats['mean_gate_probability_across_seed_network_pairs']:.3f}; mean gate mass per input was {constraint_stats['mean_gate_mass_per_input_across_seed_network_pairs']:.3f}. The largest measured single-neuron mean activity was {constraint_stats['maximum_single_neuron_mean_gate_probability']:.3f}; {constraint_stats['seed_network_pairs_with_any_neuron_over_activity_budget']:.0%} of seed/network pairs had at least one neuron above the {activity_budget:g} activity budget. The mean fraction of probe inputs below the coverage floor was {constraint_stats['mean_fraction_inputs_below_coverage_floor']:.3%} (maximum {constraint_stats['max_fraction_inputs_below_coverage_floor']:.3%}).",
        "",
        "These are soft penalties, so a threshold can be exceeded; the diagnostics show the observed levels instead of assuming exact constraint satisfaction. The field diagnostic probes 101 u values with each seed's median σ and Va; the V diagnostic uses the fixed 101-point φ grid.",
        "",
        "## Runtime",
        "",
    ])
    rate_lines = []
    old_throughput = reference_metadata["comparison"]["throughput"]
    rate_lines.append(f"{LABELS[METHODS[0]]} {old_throughput[METHODS[0]]['rate_probe_epochs_per_second_per_worker']['median']:.2f} epochs/s/worker")
    rate_lines.append(f"affine sigmoid {old_throughput[METHODS[1]]['rate_probe_epochs_per_second_per_worker']['median']:.2f} epochs/s/worker")
    for method, root in ((METHODS[2], nonlinear_root), (METHODS[3], sparse_root)):
        rates = [float(read_json(root / method / f"seed_{seed}" / "summary.json")["rate_probe"]["epochs_per_second"]) for seed in seeds]
        rate_lines.append(f"{LABELS[method]} {float(np.median(rates)):.2f} epochs/s/worker")
    lines.append("Median recorded short rate probes: " + "; ".join(rate_lines) + ". This is descriptive, not a controlled full-run speed benchmark. Per-seed elapsed time includes setup and checkpoint evaluation; worker scheduling differed across campaigns.")
    elapsed = {method: float(np.median([rows[s][method][milestones[-1]]["elapsed_sec"] for s in seeds])) / 3600 for method in METHODS}
    lines.append("Median per-seed time to 3M: " + "; ".join(f"{LABELS[method]} {hours:.2f} h" for method, hours in elapsed.items()) + ".")
    lines.extend([
        "",
        "## Artifacts and limitations",
        "",
        f"Sparse checkpoints and per-seed diagnostics are under `{sparse_root.relative_to(LOCALISATION_ROOT)}/`; nonlinear checkpoints are under `{nonlinear_root.relative_to(LOCALISATION_ROOT)}/`. The original Gaussian/affine reference campaign was not changed.",
        "",
        "Potential RMSE evaluates V on the saved 100-point φ grid over [0,1.8] and on the subset through φ=1.6; legacy validation MSE uses the saved historical validation metric. They measure different outcomes and are reported independently. The activity/coverage terms are soft penalties, not hard constraints; this four-arm comparison also lacks an ungated baseline.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def update_readme(
    rows: dict[int, dict[str, dict[int, dict[str, Any]]]],
    seeds: list[int],
    milestones: list[int],
    output: Path,
    activity_budget: float,
    coverage_floor: float,
    rmse_summary: dict[str, dict[str, tuple[float, float, float, float]]],
) -> None:
    readme = LOCALISATION_ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    start_marker = "## Consolidated RL-PINN localization comparison (2026-10)"
    end_marker = "## Repository layout"
    start = text.find(start_marker)
    end = text.find(end_marker, start + len(start_marker)) if start >= 0 else -1
    if start < 0 or end < 0:
        raise RuntimeError("Could not find the single consolidated comparison section in localisation/README.md.")
    epoch = milestones[-1]
    output_rel = output.relative_to(LOCALISATION_ROOT).as_posix()
    pm = [float(np.mean(metric_values(rows, seeds, method, epoch, CURRENT_METRICS[0]))) for method in METHODS]
    vm = [float(np.mean(metric_values(rows, seeds, method, epoch, CURRENT_METRICS[1]))) for method in METHODS]
    lines = [
        start_marker,
        "",
        f"Four matched ten-seed RL-PINN arms localize the six field networks and V at 100k, 500k, 1M, and 3M: single learned Gaussian (K=1), affine sigmoid, nonlinear sigmoid, and nonlinear sigmoid with activity/coverage penalties ({activity_budget:g}/{coverage_floor:g}). The earlier coverage-2 sparse run is excluded. Combined results and graphs are in this [four-way report]({output_rel}/RESULTS.md). Original campaign artifacts remain read-only.",
        "",
        "At 3M, mean current potential RMSE (lower is better) was " + ", ".join(f"{LABELS[m]} {pm[i]:.3f}" for i, m in enumerate(METHODS)) + ".",
        "",
        "At 3M, per-seed potential RMSE mean ± SD over φ∈[0,1.8] / φ∈[0,1.6] was " + "; ".join(f"{LABELS[m]} {rmse_summary[m]['phi_0_to_1p8'][0]:.3f} ± {rmse_summary[m]['phi_0_to_1p8'][3]:.3f} / {rmse_summary[m]['phi_0_to_1p6'][0]:.3f} ± {rmse_summary[m]['phi_0_to_1p6'][3]:.3f}" for m in METHODS) + ".",
        "",
        "At 3M, mean legacy validation MSE was " + ", ".join(f"{LABELS[m]} {vm[i]:.3e}" for i, m in enumerate(METHODS)) + ". The report shows paired per-seed differences and confidence intervals; the metrics can rank the methods differently. These comparisons have no ungated baseline and do not establish that localization beats the baseline PINN.",
        "",
        f"Where each method shines is reported milestone by milestone in the [comparison report]({output_rel}/RESULTS.md). Sparse activity and coverage limits are soft penalties; the measured deviations are graphed and reported.",
        "",
        f"![Four-method checkpoint metrics]({output_rel}/fourway_metric_trajectories.png)",
        "",
        f"![Four-method validation loss, linear epoch axis]({output_rel}/fourway_validation_loss.png)",
        "",
        f"![Four-method runtime]({output_rel}/fourway_runtime.png)",
        "",
        f"![Four-method potential curves]({output_rel}/fourway_potential_curves.png)",
        "",
        f"![Final gate activation heatmaps]({output_rel}/three_m_gate_activation_heatmaps.png)",
        "",
        f"![Final potential predictions with RMSEs to 1.8 and 1.6]({output_rel}/three_m_potential_predictions.png)",
        "",
        f"![Sparse gate diagnostics]({output_rel}/sparse_constraint_diagnostics_3m.png)",
        "",
    ]
    readme.write_text(text[:start] + "\n".join(lines) + text[end:], encoding="utf-8")


def execute(args: argparse.Namespace) -> int:
    reference_root = args.reference_root.resolve()
    nonlinear_root = args.nonlinear_root.resolve()
    sparse_root = args.sparse_root.resolve()
    output = args.output_dir.resolve()

    reference_metadata, old_rows = paired_plots.load_campaign(reference_root)
    seeds = [int(seed) for seed in reference_metadata["config"]["seeds"]]
    milestones = [int(epoch) for epoch in reference_metadata["config"]["milestones"]]
    if tuple(milestones) != MILESTONES:
        raise RuntimeError(f"Unexpected checkpoint schedule: {milestones}")
    nonlinear_rows = nonlinear_plots.load_nonlinear_run(nonlinear_root, seeds, milestones)
    sparse_rows = load_sparse_run(sparse_root, seeds, milestones)
    rows = combine_rows(old_rows, nonlinear_rows, sparse_rows, seeds)
    add_warmup_rows(rows, {
        METHODS[0]: reference_root,
        METHODS[1]: reference_root,
        METHODS[2]: nonlinear_root,
        METHODS[3]: sparse_root,
    }, seeds)
    sparse_config = read_json(sparse_root / "config.json")
    activity_budget = float(sparse_config["sparsity_rules"]["per_neuron_mean_gate_activity_upper_bound"])
    coverage_floor = float(sparse_config["sparsity_rules"]["per_input_sum_of_gate_probabilities_lower_bound"])

    output.mkdir(parents=True, exist_ok=True)
    curves = load_old_curves(
        LOCALISATION_ROOT / "results" / "paired_gaussian_sigmoid_10seed_20261007" / "potential_curves_long.csv",
        seeds,
        milestones,
    )
    nonlinear_curves, nonlinear_error = nonlinear_plots.reconstruct_new_curves(nonlinear_root, nonlinear_rows, seeds, milestones)
    sparse_curves, sparse_error = reconstruct_curves(sparse_root, sparse_rows, METHODS[3], seeds, milestones)
    curves.update(nonlinear_curves)
    curves.update(sparse_curves)
    curve_error = max(nonlinear_error, sparse_error)
    rmse_summary, rmse_per_seed = potential_rmse_summary(curves, seeds, milestones[-1])

    plot_metric_trajectories(output / "fourway_metric_trajectories.png", rows, seeds, milestones)
    plot_validation_loss(output / "fourway_validation_loss.png", rows, seeds, milestones, [50, *milestones])
    plot_runtime(output / "fourway_runtime.png", rows, seeds, milestones)
    pairwise = plot_sparse_differences(output / "sparse_paired_differences.png", rows, seeds, milestones)
    constraint_stats = plot_sparse_constraints(output / "sparse_constraint_diagnostics_3m.png", sparse_rows, seeds, activity_budget, coverage_floor)
    plot_sparse_gate_profiles(output / "sparse_gate_profiles_3m.png", sparse_rows, seeds)
    plot_potential_curves(output / "fourway_potential_curves.png", curves, seeds, milestones)
    write_metrics_csv(output / "fourway_metrics_long.csv", rows, seeds, milestones)
    write_curve_csv(output / "fourway_potential_curves_long.csv", curves, seeds, milestones)
    write_potential_rmse_csv(output / "three_m_potential_rmse.csv", rmse_per_seed)
    diagnostics_script = HERE.with_name("plot_three_million_gate_diagnostics.py")
    subprocess.run([
        sys.executable, str(diagnostics_script),
        "--reference-root", str(reference_root),
        "--nonlinear-root", str(nonlinear_root),
        "--sparse-root", str(sparse_root),
        "--results-dir", str(output),
    ], check=True)
    write_report(
        output / "RESULTS.md", rows, sparse_rows, seeds, milestones, pairwise, constraint_stats, curve_error,
        activity_budget, coverage_floor, rmse_summary, reference_metadata, nonlinear_root, sparse_root,
    )
    update_readme(rows, seeds, milestones, output, activity_budget, coverage_floor, rmse_summary)
    comparison = {
        "seeds": seeds,
        "milestones": milestones,
        "methods": list(METHODS),
        "sparse_activity_budget": activity_budget,
        "sparse_coverage_floor": coverage_floor,
        "excluded_sparse_coverage2_run": True,
        "potential_rmse_3m_by_domain": {
            method: {
                metric: {"mean": stats[0], "ci95_low": stats[1], "ci95_high": stats[2], "sample_sd": stats[3]}
                for metric, stats in domains.items()
            }
            for method, domains in rmse_summary.items()
        },
        "sparse_minus_comparator_paired_differences": pairwise,
        "sparse_constraint_statistics_3m": constraint_stats,
        "potential_curve_rmse_max_abs_error": curve_error,
    }
    (output / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    expected = [
        "RESULTS.md", "comparison.json", "fourway_metric_trajectories.png", "fourway_validation_loss.png",
        "fourway_runtime.png", "sparse_paired_differences.png", "sparse_constraint_diagnostics_3m.png",
        "sparse_gate_profiles_3m.png", "fourway_potential_curves.png", "fourway_metrics_long.csv",
        "fourway_potential_curves_long.csv", "three_m_gate_activation_heatmaps.png",
        "three_m_potential_predictions.png", "three_m_validation_mse_trajectory.png",
        "three_m_validation_mse_endpoint.png", "three_m_validation_mse.csv", "three_m_potential_rmse.csv",
    ]
    for name in expected:
        path = output / name
        if not path.is_file() or not path.stat().st_size:
            raise RuntimeError(f"Missing or empty comparison artifact: {path}")
    print(json.dumps({"status": "completed", "seeds": len(seeds), "milestones": milestones, "potential_curve_rmse_max_abs_error": curve_error, "output_dir": str(output), "artifacts": expected}, indent=2))
    notify_error = notifyme("completed", output, "Four localization methods were compared across ten matched seeds with the 0.5/5 sparse run (coverage-2 run excluded); linear-x validation-loss plots, activation heatmaps, potential curves, and RMSE through phi=1.6 and 1.8 were saved.")
    if notify_error:
        print(f"NotifyMe delivery failed: {notify_error}", file=sys.stderr)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, default=DEFAULT_REFERENCE_ROOT)
    parser.add_argument("--nonlinear-root", type=Path, default=DEFAULT_NONLINEAR_ROOT)
    parser.add_argument("--sparse-root", type=Path, default=DEFAULT_SPARSE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        return execute(args)
    except Exception as exc:
        detail = f"{type(exc).__name__}: {exc}"
        notify_error = notifyme("failed", args.output_dir.resolve(), detail)
        if notify_error:
            print(f"NotifyMe failure delivery failed: {notify_error}", file=sys.stderr)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
