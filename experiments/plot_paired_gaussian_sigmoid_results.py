#!/usr/bin/env python3
"""Audit and plot the paired Gaussian-versus-neural-sigmoid RL-PINN run."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from scipy.stats import t


HERE = Path(__file__).resolve()
DEFAULT_RUN_ROOT = HERE.parents[1] / "repro_runs" / "paired_gaussian_sigmoid_10seed_rlpinn_20261005"
DEFAULT_OUTPUT = HERE.parents[1] / "results" / "paired_gaussian_sigmoid_10seed_20261007"
METHODS = ("gaussian_both", "neural_sigmoid_both")
LABELS = {"gaussian_both": "Gaussian", "neural_sigmoid_both": "Neural sigmoid"}
COLORS = {"gaussian_both": "#0072B2", "neural_sigmoid_both": "#D55E00"}
MILESTONE_LABELS = {100_000: "100k", 500_000: "500k", 1_000_000: "1M", 3_000_000: "3M"}
METRICS = {
    "potential_current_rmse_100pt_0_to_1p8": ("potential_current_rmse", "Potential RMSE, current"),
    "potential_best_rmse_100pt_0_to_1p8": ("potential_best_rmse", "Potential RMSE, best"),
    "legacy_validation_current_unweighted_mse": ("legacy_current_unweighted_mse", "Legacy validation MSE, current"),
    "legacy_validation_best_unweighted_mse": ("legacy_best_unweighted_mse", "Legacy validation MSE, best"),
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_campaign(run_root: Path) -> tuple[dict[str, Any], dict[int, dict[str, dict[int, dict[str, Any]]]]]:
    config = read_json(run_root / "config.json")
    state = read_json(run_root / "run_state.json")
    summary = read_json(run_root / "summary.json")
    comparison = read_json(run_root / "comparison.json")
    seeds = [int(seed) for seed in config["seeds"]]
    milestones = [int(epoch) for epoch in config["milestones"]]

    if state.get("status") != "completed" or summary.get("status") != "completed":
        raise RuntimeError("The campaign state and summary must both be completed before plotting.")
    if summary.get("failures") or state.get("failures"):
        raise RuntimeError("The campaign records failed jobs; inspect the run state before plotting.")
    if comparison.get("seeds") != seeds or comparison.get("milestones") != milestones:
        raise RuntimeError("The aggregate comparison seed/milestone manifest does not match config.json.")

    rows: dict[int, dict[str, dict[int, dict[str, Any]]]] = {}
    for seed in seeds:
        rows[seed] = {}
        for method in METHODS:
            seed_dir = run_root / method / f"seed_{seed}"
            seed_summary = read_json(seed_dir / "summary.json")
            progress = read_json(seed_dir / "progress.json")
            epochs = [int(row["optimizer_epoch"]) for row in seed_summary.get("history", [])]
            expected_epochs = [50, *milestones]
            checkpoints_exist = all((seed_dir / f"checkpoint_{epoch:07d}.pt").is_file() for epoch in milestones)
            if (
                seed_summary.get("status") != "completed"
                or int(seed_summary.get("completed_through_epoch", 0)) != milestones[-1]
                or progress.get("status") != "completed"
                or int(progress.get("completed_epochs", 0)) != milestones[-1]
                or epochs != expected_epochs
                or not checkpoints_exist
            ):
                raise RuntimeError(f"Incomplete summary, progress, history, or checkpoint set: {method} seed={seed}")
            by_epoch = {int(row["optimizer_epoch"]): row for row in seed_summary["history"]}
            rows[seed][method] = {epoch: by_epoch[epoch] for epoch in milestones}

    validate_aggregate(comparison, rows, seeds, milestones)
    return {"config": config, "state": state, "summary": summary, "comparison": comparison}, rows


def validate_aggregate(
    comparison: dict[str, Any],
    rows: dict[int, dict[str, dict[int, dict[str, Any]]]],
    seeds: list[int],
    milestones: list[int],
) -> None:
    for epoch in milestones:
        stage = comparison["stages"][str(epoch)]
        if int(stage.get("n_paired_seeds", 0)) != len(seeds):
            raise RuntimeError(f"Aggregate paired seed count is wrong at epoch {epoch}.")
        aggregate_rows = {int(row["seed"]): row for row in stage["per_seed"]}
        if set(aggregate_rows) != set(seeds):
            raise RuntimeError(f"Aggregate seed list is incomplete at epoch {epoch}.")
        for seed in seeds:
            for raw_metric, (aggregate_metric, _) in METRICS.items():
                for method, prefix in (("gaussian_both", "gaussian"), ("neural_sigmoid_both", "neural_sigmoid")):
                    raw = float(rows[seed][method][epoch][raw_metric])
                    aggregate = float(aggregate_rows[seed][f"{prefix}_{aggregate_metric}"])
                    if not math.isclose(raw, aggregate, rel_tol=1e-9, abs_tol=1e-12):
                        raise RuntimeError(f"Raw/aggregate mismatch: {method} seed={seed} epoch={epoch} {raw_metric}")


def confidence_interval(values: list[float] | np.ndarray) -> tuple[float, float, float, float]:
    data = np.asarray(values, dtype=float)
    mean = float(np.mean(data))
    if len(data) < 2:
        return mean, mean, mean, 0.0
    sd = float(np.std(data, ddof=1))
    half = float(t.ppf(0.975, len(data) - 1) * sd / np.sqrt(len(data)))
    return mean, mean - half, mean + half, sd


def collect_metric(rows: dict[int, dict[str, dict[int, dict[str, Any]]]], seeds: list[int], epoch: int, method: str, metric: str) -> np.ndarray:
    return np.asarray([rows[seed][method][epoch][metric] for seed in seeds], dtype=float)


def plot_metric_trajectories(output: Path, rows: dict[int, dict[str, dict[int, dict[str, Any]]]], seeds: list[int], milestones: list[int]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), sharex=True, constrained_layout=True)
    panels = list(METRICS.items())
    x = np.asarray(milestones, dtype=float)
    for ax, (raw_metric, (_aggregate_metric, title)) in zip(axes.flat, panels):
        is_mse = raw_metric.startswith("legacy_")
        for method in METHODS:
            values = np.stack([collect_metric(rows, seeds, epoch, method, raw_metric) for epoch in milestones], axis=1)
            color = COLORS[method]
            for seed_values in values:
                ax.plot(x, seed_values, color=color, alpha=0.13, linewidth=0.8, zorder=1)
            means, lows, highs = [], [], []
            for column in values.T:
                mean, low, high, _sd = confidence_interval(column)
                means.append(mean)
                lows.append(low)
                highs.append(high)
            means = np.asarray(means)
            yerr = np.vstack((means - np.asarray(lows), np.asarray(highs) - means))
            ax.errorbar(
                x,
                means,
                yerr=yerr,
                color=color,
                marker="o" if method == METHODS[0] else "s",
                linestyle="-" if method == METHODS[0] else "--",
                linewidth=2,
                markersize=5,
                capsize=3,
                label=LABELS[method],
                zorder=3,
            )
        ax.set_xscale("log")
        ax.set_xticks(x, [MILESTONE_LABELS[e] for e in milestones])
        ax.set_title(title)
        ax.grid(True, which="major", alpha=0.25)
        if is_mse:
            ax.set_yscale("log")
            ax.set_ylabel("Unweighted MSE (log scale)")
        else:
            ax.set_ylabel("RMSE")
        ax.set_xlabel("Optimizer epochs")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("Paired Gaussian vs neural-sigmoid localization — mean ± 95% t CI (n=10)", y=1.08, fontsize=14)
    fig.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_paired_differences(output: Path, rows: dict[int, dict[str, dict[int, dict[str, Any]]]], seeds: list[int], milestones: list[int]) -> dict[str, list[dict[str, float | int]]]:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), constrained_layout=True)
    results: dict[str, list[dict[str, float | int]]] = {}
    panels = [
        ("potential_current_rmse_100pt_0_to_1p8", "Potential RMSE difference (sigmoid − Gaussian)", False),
        ("legacy_validation_current_unweighted_mse", "Legacy validation MSE difference (sigmoid − Gaussian)", True),
    ]
    x = np.asarray(milestones, dtype=float)
    for ax, (metric, title, is_mse) in zip(axes, panels):
        means, lows, highs, wins = [], [], [], []
        for epoch in milestones:
            delta = collect_metric(rows, seeds, epoch, METHODS[1], metric) - collect_metric(rows, seeds, epoch, METHODS[0], metric)
            mean, low, high, sd = confidence_interval(delta)
            means.append(mean)
            lows.append(low)
            highs.append(high)
            wins.append(int(np.count_nonzero(delta < 0)))
            results.setdefault(metric, []).append({"epoch": epoch, "mean_delta": mean, "sample_sd": sd, "ci_low": low, "ci_high": high, "sigmoid_wins": wins[-1]})
        means = np.asarray(means)
        yerr = np.vstack((means - np.asarray(lows), np.asarray(highs) - means))
        ax.axhline(0, color="#333333", linewidth=1, linestyle=":")
        ax.errorbar(x, means, yerr=yerr, color="#6A3D9A", marker="o", linewidth=2, capsize=4)
        ax.set_xscale("log")
        ax.set_xticks(x, [MILESTONE_LABELS[e] for e in milestones])
        ax.set_xlabel("Optimizer epochs")
        ax.set_title(title)
        ax.set_ylabel("Negative favors neural sigmoid; positive favors Gaussian")
        if is_mse:
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, -3))
        ax.grid(True, alpha=0.25)
    fig.suptitle("Paired per-seed differences — mean ± 95% paired t CI (n=10)", fontsize=14)
    fig.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return results


def plot_final_seed_pairs(output: Path, rows: dict[int, dict[str, dict[int, dict[str, Any]]]], seeds: list[int]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2), constrained_layout=True)
    epoch = 3_000_000
    panels = [
        ("potential_current_rmse_100pt_0_to_1p8", "Potential RMSE at 3M", False),
        ("legacy_validation_current_unweighted_mse", "Legacy validation MSE at 3M", True),
    ]
    for ax, (metric, title, is_mse) in zip(axes, panels):
        for seed in seeds:
            values = [float(rows[seed][method][epoch][metric]) for method in METHODS]
            ax.plot([0, 1], values, color="#737373", alpha=0.55, linewidth=0.9, zorder=1)
            ax.scatter([0, 1], values, s=18, color=[COLORS[m] for m in METHODS], zorder=2)
        low_wins = sum(rows[s][METHODS[1]][epoch][metric] < rows[s][METHODS[0]][epoch][metric] for s in seeds)
        ax.set_xticks([0, 1], [LABELS[m] for m in METHODS])
        ax.set_title(f"{title}; sigmoid lower in {low_wins}/10 seeds")
        ax.set_ylabel("RMSE" if not is_mse else "Unweighted MSE (log scale)")
        if is_mse:
            ax.set_yscale("log")
        ax.grid(True, axis="y", alpha=0.25)
    fig.suptitle("Each line links the same seed across methods", fontsize=14)
    fig.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_throughput(output: Path, comparison: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2), constrained_layout=True)
    fields = [
        ("rate_probe_epochs_per_second", "3-second rate probe"),
        ("end_to_end_epochs_per_second", "End-to-end, including setup/evaluation"),
    ]
    for ax, (field, title) in zip(axes, fields):
        for index, method in enumerate(METHODS):
            data = comparison["throughput"][method]["per_seed"]
            values = np.asarray([float(row[field]) for row in data], dtype=float)
            position = index
            box = ax.boxplot([values], positions=[position], widths=0.34, patch_artist=True, showfliers=False)
            box["boxes"][0].set(facecolor=COLORS[method], alpha=0.16, edgecolor=COLORS[method])
            for key in ("whiskers", "caps", "medians"):
                for artist in box[key]:
                    artist.set(color=COLORS[method], linewidth=1.5)
            jitter = np.linspace(-0.08, 0.08, len(values))
            ax.scatter(position + jitter, values, color=COLORS[method], edgecolor="white", linewidth=0.4, s=36, zorder=3)
            ax.annotate(f"median {np.median(values):.1f}", (position, np.median(values)), xytext=(10, 5), textcoords="offset points", color=COLORS[method], fontsize=8)
        ax.set_xticks([0, 1], [LABELS[m] for m in METHODS])
        ax.set_ylabel("Optimizer epochs per second per worker")
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.25)
    fig.suptitle("Observed per-worker throughput (n=10 each; descriptive across run scheduling)", fontsize=14)
    fig.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_potential_gates(output: Path, rows: dict[int, dict[str, dict[int, dict[str, Any]]]], seeds: list[int]) -> int:
    fig, axes = plt.subplots(2, 5, figsize=(16, 7.2), sharex=True, sharey=True, constrained_layout=True)
    neuron_cmap = plt.get_cmap("turbo", 16)
    monotone_count = 0
    total = 0
    phi = np.linspace(0.0, 1.8, 51)
    for ax, seed in zip(axes.flat, seeds):
        row = rows[seed][METHODS[1]][3_000_000]
        profiles = row["gate_profiles_by_potential_neuron_at_phi"]
        if len(profiles) != 16 or any(len(profile) != len(phi) for profile in profiles):
            raise RuntimeError(f"Unexpected potential-gate profile shape for seed {seed}.")
        for neuron, profile in enumerate(profiles):
            values = np.asarray(profile, dtype=float)
            delta = np.diff(values)
            is_monotone = bool(np.all(delta >= -1e-7) or np.all(delta <= 1e-7))
            monotone_count += int(is_monotone)
            total += 1
            ax.plot(phi, values, color=neuron_cmap(neuron), linewidth=0.85, alpha=0.85)
        ax.axhline(0.5, color="#555555", linewidth=0.55, linestyle=":")
        ax.set_title(f"seed {seed}", fontsize=9)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(True, alpha=0.16)
    for ax in axes[-1, :]:
        ax.set_xlabel(r"Potential input $\phi$")
    for ax in axes[:, 0]:
        ax.set_ylabel("Gate probability")
    sm = ScalarMappable(norm=Normalize(vmin=0, vmax=15), cmap=neuron_cmap)
    cbar = fig.colorbar(sm, ax=list(axes.flat), shrink=0.82, pad=0.012)
    cbar.set_label("First-layer neuron index")
    fig.suptitle("Neural-sigmoid potential-gate profiles at 3M (16 neurons per seed)", fontsize=14)
    fig.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return monotone_count


def plot_field_gate_distributions(output: Path, rows: dict[int, dict[str, dict[int, dict[str, Any]]]], seeds: list[int]) -> tuple[int, int]:
    fig, axes = plt.subplots(3, 2, figsize=(13, 10), sharex=True, sharey=True, constrained_layout=True)
    u = np.linspace(0.0, 1.0, 51)
    monotone_count = 0
    total_curves = 0
    for field_index, ax in enumerate(axes.flat):
        curves = []
        for seed in seeds:
            profile_set = rows[seed][METHODS[1]][3_000_000]["gate_profiles_by_field_neuron_at_median_parameters"]
            profiles = profile_set[field_index]
            if len(profiles) != 16 or any(len(profile) != len(u) for profile in profiles):
                raise RuntimeError(f"Unexpected field-gate profile shape for field {field_index + 1}, seed {seed}.")
            for profile in profiles:
                curve = np.asarray(profile, dtype=float)
                delta = np.diff(curve)
                monotone_count += int(np.all(delta >= -1e-7) or np.all(delta <= 1e-7))
                total_curves += 1
                curves.append(curve)
        values = np.stack(curves)
        for curve in values:
            ax.plot(u, curve, color="#0072B2", alpha=0.045, linewidth=0.65)
        low, med, high = np.percentile(values, [10, 50, 90], axis=0)
        ax.fill_between(u, low, high, color="#D55E00", alpha=0.18, label="10th–90th percentile")
        ax.plot(u, med, color="#D55E00", linewidth=2, label="Median")
        ax.set_title(f"Field network {field_index + 1} (160 seed-neuron curves)")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(True, alpha=0.2)
    for ax in axes[-1, :]:
        ax.set_xlabel("Normalized input coordinate u")
    for ax in axes[:, 0]:
        ax.set_ylabel("Gate probability")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Neural-sigmoid field-gate profiles at 3M", fontsize=14, y=1.06)
    fig.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return monotone_count, total_curves


def reconstruct_potential_curves(
    run_root: Path,
    rows: dict[int, dict[str, dict[int, dict[str, Any]]]],
    seeds: list[int],
    milestones: list[int],
) -> dict[tuple[int, str, int], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load each saved checkpoint and recover its actual V(phi) prediction."""
    experiments_dir = str(Path(__file__).resolve().parent)
    if experiments_dir not in sys.path:
        sys.path.insert(0, experiments_dir)
    import paired_gaussian_sigmoid_rlpinn as paired_runner
    import minimal_k2_gaussian_rlpinn as gaussian_base
    import torch

    curves: dict[tuple[int, str, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    max_rmse_error = 0.0
    for method in METHODS:
        for seed in seeds:
            env = paired_runner.make_env(method)
            seed_dir = run_root / method / f"seed_{seed}"
            for epoch in milestones:
                checkpoint = seed_dir / f"checkpoint_{epoch:07d}.pt"
                loaded_epoch = gaussian_base.load_checkpoint(env, checkpoint)
                if loaded_epoch != epoch:
                    raise RuntimeError(f"Checkpoint epoch mismatch: {checkpoint} contains {loaded_epoch}.")
                with torch.no_grad():
                    phi, prediction, theory = env.get_potential_curve(best=False)
                phi = np.asarray(phi, dtype=float)
                prediction = np.asarray(prediction, dtype=float)
                theory = np.asarray(theory, dtype=float)
                recorded_rmse = float(rows[seed][method][epoch]["potential_current_rmse_100pt_0_to_1p8"])
                reconstructed_rmse = float(np.sqrt(np.mean((prediction - theory) ** 2)))
                error = abs(reconstructed_rmse - recorded_rmse)
                max_rmse_error = max(max_rmse_error, error)
                if not math.isclose(reconstructed_rmse, recorded_rmse, rel_tol=1e-7, abs_tol=1e-9):
                    raise RuntimeError(
                        f"Checkpoint curve RMSE mismatch for {method}, seed {seed}, epoch {epoch}: "
                        f"{reconstructed_rmse} vs recorded {recorded_rmse}."
                    )
                curves[(seed, method, epoch)] = (phi, prediction, theory)
    if max_rmse_error > 5e-7:
        raise RuntimeError(f"Potential-curve reconstruction error exceeded tolerance: {max_rmse_error}.")
    return curves


def write_potential_curves_csv(
    path: Path,
    curves: dict[tuple[int, str, int], tuple[np.ndarray, np.ndarray, np.ndarray]],
    seeds: list[int],
    milestones: list[int],
) -> None:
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


def plot_potential_curves(
    output: Path,
    curves: dict[tuple[int, str, int], tuple[np.ndarray, np.ndarray, np.ndarray]],
    seeds: list[int],
    milestones: list[int],
) -> None:
    fig, axes = plt.subplots(2, len(milestones), figsize=(17, 8), sharex=True, sharey=True, constrained_layout=True)
    for row_index, method in enumerate(METHODS):
        color = COLORS[method]
        for column_index, epoch in enumerate(milestones):
            ax = axes[row_index, column_index]
            predictions = []
            for seed in seeds:
                phi, prediction, theory = curves[(seed, method, epoch)]
                ax.plot(phi, prediction, color=color, alpha=0.22, linewidth=0.8)
                predictions.append(prediction)
            predictions_array = np.stack(predictions)
            ax.plot(phi, np.mean(predictions_array, axis=0), color=color, linewidth=2.2, label="Mean of 10 seeds")
            ax.plot(phi, theory, color="#222222", linestyle="--", linewidth=1.4, label="Theory")
            ax.set_title(f"{LABELS[method]} · {MILESTONE_LABELS[epoch]}")
            ax.grid(True, alpha=0.22)
            if row_index == len(METHODS) - 1:
                ax.set_xlabel(r"Potential input $\phi$")
            if column_index == 0:
                ax.set_ylabel("Potential V(φ)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.035))
    fig.suptitle("RL-PINN potential predictions from saved checkpoints (10 paired seeds)", fontsize=14, y=1.08)
    fig.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(fig)


def write_csv(path: Path, rows: dict[int, dict[str, dict[int, dict[str, Any]]]], seeds: list[int], milestones: list[int]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["seed", "method", "optimizer_epoch", *METRICS.keys()])
        writer.writeheader()
        for seed in seeds:
            for method in METHODS:
                for epoch in milestones:
                    source = rows[seed][method][epoch]
                    writer.writerow({"seed": seed, "method": LABELS[method], "optimizer_epoch": epoch, **{metric: source[metric] for metric in METRICS}})


def fmt_mean_sd(values: list[float] | np.ndarray, scientific: bool = False) -> str:
    mean, _low, _high, sd = confidence_interval(values)
    if scientific:
        return f"{mean:.3e} ± {sd:.2e}"
    return f"{mean:.3f} ± {sd:.3f}"


def write_report(path: Path, metadata: dict[str, Any], rows: dict[int, dict[str, dict[int, dict[str, Any]]]], seeds: list[int], milestones: list[int], paired_stats: dict[str, list[dict[str, float | int]]], monotone_count: int, field_monotone_count: int, field_total_curves: int) -> None:
    comparison = metadata["comparison"]
    state = metadata["state"]
    lines = [
        "# Paired Gaussian vs neural-sigmoid localization results",
        "",
        f"Completed: 2026-10-07. Paired seeds: {len(seeds)}. Milestones: {', '.join(MILESTONE_LABELS[e] for e in milestones)}. All {2 * len(seeds)} seed-method jobs completed through {milestones[-1]:,} optimizer epochs; the saved summaries and milestone checkpoints were audited against the aggregate comparison.",
        "",
        "This exploratory RL-PINN campaign compares the original single-Gaussian localization with an affine sigmoid gate. Both arms localize all six field networks and the global potential network V. It is a matched Gaussian-versus-sigmoid comparison; **there is no baseline arm in this campaign**.",
        "",
        "## Figures",
        "",
        "![All four current/best metrics over the four checkpoints](metric_trajectories.png)",
        "",
        "![Paired seed differences across milestones](paired_differences.png)",
        "",
        "![Final 3M metrics linked by paired seed](seedwise_3m.png)",
        "",
        "![Per-worker rate-probe and end-to-end throughput](throughput.png)",
        "",
        "![Potential-network gate profiles across all seeds](neural_sigmoid_potential_gate_profiles_3m.png)",
        "",
        "![Six field-network gate-profile distributions](neural_sigmoid_field_gate_profiles_3m.png)",
        "",
        "![Predicted potential curves against the theoretical curve at all four checkpoints](potential_curves_gaussian_vs_sigmoid.png)",
        "",
        "In the potential-curve figure, thin colored lines are individual seed predictions, the thick colored line is their mean, and the black dashed line is the theoretical potential. The RMSE uses this same 100-point input grid over φ ∈ [0, 1.8]. Curves were reconstructed from each saved checkpoint and checked against its recorded RMSE.",
        "",
        "## What the gate-probability graph shows",
        "",
        "The gate graph is not a potential prediction. Its y-value is the sigmoid gate score G(φ,j) ∈ (0, 1) for one potential-network neuron j at input φ. The score scales that neuron's first-layer activation, A(φ,j) = H(φ,j)G(φ,j): values near 1 pass more of the activation and values near 0 suppress it. Each neuron has its own curve, but the affine-sigmoid design makes each one-dimensional curve monotone; the plotted gate scores therefore do not show separated interior hotspots in φ.",
        "",
        "## Mean ± sample SD across ten seeds",
        "",
        "The seed-level pairing is preserved for the win counts. Lower values are better for all four metrics.",
        "",
        "| Epoch | Metric | Gaussian | Neural sigmoid | Sigmoid lower, paired seeds |",
        "|---:|---|---:|---:|---:|",
    ]
    for epoch in milestones:
        for raw_metric, (_agg, label) in METRICS.items():
            gaussian = collect_metric(rows, seeds, epoch, METHODS[0], raw_metric)
            sigmoid = collect_metric(rows, seeds, epoch, METHODS[1], raw_metric)
            wins = int(np.count_nonzero(sigmoid < gaussian))
            sci = raw_metric.startswith("legacy_")
            lines.append(f"| {MILESTONE_LABELS[epoch]} | {label} | {fmt_mean_sd(gaussian, sci)} | {fmt_mean_sd(sigmoid, sci)} | {wins}/10 |")
    final_epoch = milestones[-1]
    g_potential = collect_metric(rows, seeds, final_epoch, METHODS[0], "potential_current_rmse_100pt_0_to_1p8")
    s_potential = collect_metric(rows, seeds, final_epoch, METHODS[1], "potential_current_rmse_100pt_0_to_1p8")
    g_mse = collect_metric(rows, seeds, final_epoch, METHODS[0], "legacy_validation_current_unweighted_mse")
    s_mse = collect_metric(rows, seeds, final_epoch, METHODS[1], "legacy_validation_current_unweighted_mse")
    p_delta = paired_stats["potential_current_rmse_100pt_0_to_1p8"][-1]
    m_delta = paired_stats["legacy_validation_current_unweighted_mse"][-1]
    rates = comparison["throughput"]
    controller_restarts = state.get("supervisor", {}).get("controller_restart_count", "not recorded")
    lines.extend([
        "",
        "## Readout",
        "",
        f"At 3M, neural sigmoid reduced mean potential RMSE from {np.mean(g_potential):.3f} to {np.mean(s_potential):.3f} ({(1 - np.mean(s_potential) / np.mean(g_potential)) * 100:.1f}% lower) and was lower in {int(np.count_nonzero(s_potential < g_potential))}/10 paired seeds. The mean paired difference (sigmoid − Gaussian) was {p_delta['mean_delta']:.3f}, with a 95% paired t interval [{p_delta['ci_low']:.3f}, {p_delta['ci_high']:.3f}].",
        "",
        f"The legacy validation unweighted MSE points the other way: at 3M its mean was {np.mean(s_mse):.3e} for neural sigmoid versus {np.mean(g_mse):.3e} for Gaussian, and Gaussian was lower in all ten seeds. The mean paired difference (sigmoid − Gaussian) was {m_delta['mean_delta']:.3e}, with a 95% paired t interval [{m_delta['ci_low']:.3e}, {m_delta['ci_high']:.3e}]. These metrics disagree, so this campaign does not establish an unconditional overall winner.",
        "",
        f"Across milestones, the sigmoid gate starts behind on both metrics at 100k, is better on potential RMSE in all paired seeds at 500k and 1M, and retains a 9/10 advantage at 3M; Gaussian remains better on legacy validation MSE in 10/10 seeds from 500k through 3M.",
        "",
        "## Throughput and gate diagnostics",
        "",
        f"Median 3-second rate probes were {rates['gaussian_both']['rate_probe_epochs_per_second_per_worker']['median']:.2f} epochs/s/worker for Gaussian and {rates['neural_sigmoid_both']['rate_probe_epochs_per_second_per_worker']['median']:.2f} for neural sigmoid. Median end-to-end rates were {rates['gaussian_both']['end_to_end_epochs_per_second_per_worker']['median']:.2f} and {rates['neural_sigmoid_both']['end_to_end_epochs_per_second_per_worker']['median']:.2f}, respectively. End-to-end rates are descriptive because worker concurrency changed as the interleaved pool drained; do not read them as a controlled speed test.",
        "",
        f"The final potential-gate profiles contain {monotone_count}/{len(seeds) * 16} monotone neuron curves over scalar phi. Field-gate profiles along normalized input u, with the other inputs held at each seed's median physical parameters, contain {field_monotone_count}/{field_total_curves} monotone curves. This follows from applying sigmoid to an affine function on each one-dimensional slice; the learned gate did not express multiple separated interior peaks in these profiles.",
        "",
        "## Run integrity note",
        "",
        f"All 20 seed-method records have completed histories at 100k, 500k, 1M, and 3M and all milestone checkpoints are present; the controller reported no worker errors. After training completed, the detached launchd submission repeatedly reran the no-op aggregation ({controller_restarts} controller restarts) and the respawned process lacked the runtime NotifyMe token. That idle job has been unloaded. The final per-seed completion records are authoritative for training completion; the top-level summary timestamps reflect a later no-op aggregation and should not be used as total training duration.",
        "",
        "Raw campaign data and checkpoints remain under the ignored `repro_runs/paired_gaussian_sigmoid_10seed_rlpinn_20261005/` directory. The tidy metric export is `paired_metrics_long.csv`.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    metadata, rows = load_campaign(args.run_root.resolve())
    config = metadata["config"]
    seeds = [int(seed) for seed in config["seeds"]]
    milestones = [int(epoch) for epoch in config["milestones"]]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    write_csv(args.output_dir / "paired_metrics_long.csv", rows, seeds, milestones)
    plot_metric_trajectories(args.output_dir / "metric_trajectories.png", rows, seeds, milestones)
    paired_stats = plot_paired_differences(args.output_dir / "paired_differences.png", rows, seeds, milestones)
    plot_final_seed_pairs(args.output_dir / "seedwise_3m.png", rows, seeds)
    plot_throughput(args.output_dir / "throughput.png", metadata["comparison"])
    monotone_count = plot_potential_gates(args.output_dir / "neural_sigmoid_potential_gate_profiles_3m.png", rows, seeds)
    field_monotone_count, field_total_curves = plot_field_gate_distributions(args.output_dir / "neural_sigmoid_field_gate_profiles_3m.png", rows, seeds)
    curves = reconstruct_potential_curves(args.run_root.resolve(), rows, seeds, milestones)
    write_potential_curves_csv(args.output_dir / "potential_curves_long.csv", curves, seeds, milestones)
    plot_potential_curves(args.output_dir / "potential_curves_gaussian_vs_sigmoid.png", curves, seeds, milestones)
    write_report(args.output_dir / "RESULTS.md", metadata, rows, seeds, milestones, paired_stats, monotone_count, field_monotone_count, field_total_curves)

    expected_outputs = [
        "RESULTS.md",
        "paired_metrics_long.csv",
        "metric_trajectories.png",
        "paired_differences.png",
        "seedwise_3m.png",
        "throughput.png",
        "neural_sigmoid_potential_gate_profiles_3m.png",
        "neural_sigmoid_field_gate_profiles_3m.png",
        "potential_curves_gaussian_vs_sigmoid.png",
        "potential_curves_long.csv",
    ]
    for name in expected_outputs:
        path = args.output_dir / name
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Output artifact missing or empty: {path}")
    print(json.dumps({
        "status": "completed",
        "seeds": len(seeds),
        "seed_method_jobs": len(seeds) * len(METHODS),
        "milestones": milestones,
        "potential_gate_monotone_curves": monotone_count,
        "potential_gate_total_curves": len(seeds) * 16,
        "field_gate_monotone_curves": field_monotone_count,
        "field_gate_total_curves": field_total_curves,
        "potential_curves_reconstructed": len(curves),
        "potential_curve_points": len(next(iter(curves.values()))[0]),
        "outputs": [str(args.output_dir / name) for name in expected_outputs],
        "run_notify_error": metadata["state"].get("notifyme_error"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
