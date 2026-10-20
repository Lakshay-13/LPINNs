#!/usr/bin/env python3
"""Plot the completed 10-seed, 3M three-way localization campaign."""

from __future__ import annotations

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
import torch
from matplotlib.backends.backend_pdf import PdfPages


HERE = Path(__file__).resolve()
LOCALISATION = HERE.parents[1]
CAMPAIGN = LOCALISATION / "repro_runs" / "three_way_hotspot_shape_10seed_20261013"
OUTPUT = LOCALISATION / "results" / "three_way_hotspot_shape_3m_20261017"
EXPERIMENTS = HERE.parent
sys.path.insert(0, str(EXPERIMENTS))

import paired_gaussian_sigmoid_rlpinn as paired  # noqa: E402


FINAL_EPOCH = 3_000_000
MILESTONES = (100_000, 500_000, 1_000_000, FINAL_EPOCH)
HISTORY_EPOCHS = (50, *MILESTONES)
NETWORKS = ("F1", "F2", "F3", "F4", "F5", "F6", "V")
METHODS = (
    ("bounded_single_gaussian_both", "Single Gaussian (K=1)", "#0072B2", "single_gaussian"),
    ("bounded_double_gaussian_both", "Double Gaussian (K=2)", "#D55E00", "double_gaussian"),
    ("nonlinear_hotspot_shape_both", "Nonlinear hotspot gate", "#009E73", "nonlinear_hotspot"),
)
METRIC_COLUMNS = (
    "legacy_validation_current_unweighted_mse",
    "legacy_validation_best_unweighted_mse",
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_campaign() -> tuple[list[int], dict[str, dict[int, dict[int, dict[str, Any]]]]]:
    state = read_json(CAMPAIGN / "run_state.json")
    if state.get("status") != "completed":
        raise RuntimeError(f"Campaign is not complete: {state.get('status')!r}.")
    seeds = [int(seed) for seed in state["seeds"]]
    if len(seeds) != 10:
        raise RuntimeError(f"Expected 10 matched seeds, found {len(seeds)}.")
    jobs = [job for method in METHODS for job in state["jobs"][method[0]].values()]
    if len(jobs) != 30 or any(job.get("status") != "completed" or int(job.get("completed_epochs", 0)) < FINAL_EPOCH for job in jobs):
        raise RuntimeError("Expected all 30 method-seed jobs to have completed 3M epochs.")

    rows: dict[str, dict[int, dict[int, dict[str, Any]]]] = {}
    for method, _label, _color, _slug in METHODS:
        rows[method] = {}
        for seed in seeds:
            summary = read_json(CAMPAIGN / method / f"seed_{seed}" / "summary.json")
            if summary.get("status") != "completed" or int(summary.get("completed_through_epoch", 0)) != FINAL_EPOCH:
                raise RuntimeError(f"Incomplete summary: {method}, seed={seed}.")
            by_epoch = {int(row["optimizer_epoch"]): row for row in summary.get("history", [])}
            if not set(HISTORY_EPOCHS).issubset(by_epoch):
                raise RuntimeError(f"Missing saved loss milestones: {method}, seed={seed}.")
            rows[method][seed] = {epoch: by_epoch[epoch] for epoch in HISTORY_EPOCHS}
    return seeds, rows


def plot_validation_mse(path: Path, seeds: list[int], rows: dict[str, dict[int, dict[int, dict[str, Any]]]]) -> None:
    titles = ("Current checkpoint", "Best-so-far checkpoint")
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 6.4), sharex=True)
    epochs = np.asarray(HISTORY_EPOCHS, dtype=float)
    for ax, (metric, title) in zip(axes, zip(METRIC_COLUMNS, titles)):
        for method, label, color, _slug in METHODS:
            values = np.asarray(
                [[float(rows[method][seed][epoch][metric]) for epoch in HISTORY_EPOCHS] for seed in seeds],
                dtype=float,
            )
            if not np.isfinite(values).all() or np.any(values <= 0):
                raise RuntimeError(f"Invalid positive validation-MSE values for {method}/{metric}.")
            for curve in values:
                ax.plot(epochs, curve, color=color, alpha=0.15, linewidth=0.9, marker=".", markersize=4)
            median = np.median(values, axis=0)
            ax.plot(epochs, median, color=color, linewidth=2.5, marker="o", markersize=5, label=f"{label} median")
        ax.set_yscale("log")
        ax.set_xlim(0, FINAL_EPOCH)
        ticks = np.arange(0, FINAL_EPOCH + 1, 500_000)
        ax.set_xticks(ticks, ["0" if t == 0 else f"{t / 1_000_000:g}M" for t in ticks])
        ax.set_xlabel("Optimizer epoch (linear scale)")
        ax.set_ylabel("Unweighted legacy-grid validation MSE")
        ax.set_title(title)
        ax.grid(True, which="major", alpha=0.24)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Three-way localization: validation-MSE trajectories through 3M", fontsize=14)
    fig.text(
        0.5,
        0.015,
        "Thin lines are the 10 seeds; thick lines are medians. Markers are saved measurements at 50, 100k, 500k, 1M, and 3M; connectors join those checkpoints.",
        ha="center",
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def load_potential_curves(
    seeds: list[int], rows: dict[str, dict[int, dict[int, dict[str, Any]]]]
) -> tuple[dict[str, dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]], dict[str, dict[str, float]]]:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    curves: dict[str, dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    metrics: dict[str, dict[str, float]] = {}
    max_rmse_error = 0.0
    for method, label, _color, _slug in METHODS:
        env = paired.make_env(method)
        curves[label] = {}
        full_domain_rmse = []
        truncated_rmse = []
        for seed in seeds:
            checkpoint = CAMPAIGN / method / f"seed_{seed}" / f"checkpoint_{FINAL_EPOCH:07d}.pt"
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Missing 3M checkpoint: {checkpoint}")
            epoch = paired.gaussian_base.load_checkpoint(env, checkpoint)
            if epoch != FINAL_EPOCH:
                raise RuntimeError(f"Wrong checkpoint epoch for {method}/seed={seed}: {epoch}.")
            phi, prediction, theory = env.get_potential_curve(best=False)
            phi = np.asarray(phi, dtype=float)
            prediction = np.asarray(prediction, dtype=float)
            theory = np.asarray(theory, dtype=float)
            if phi.shape != (100,) or prediction.shape != phi.shape or theory.shape != phi.shape:
                raise RuntimeError(f"Malformed potential curve for {method}/seed={seed}.")
            if not np.allclose(phi, np.asarray(rows[method][seed][FINAL_EPOCH]["potential_grid"], dtype=float), atol=1e-7):
                raise RuntimeError(f"Potential-grid mismatch for {method}/seed={seed}.")
            rmse_full = float(np.sqrt(np.mean((prediction - theory) ** 2)))
            saved_rmse = float(rows[method][seed][FINAL_EPOCH]["potential_current_rmse_100pt_0_to_1p8"])
            max_rmse_error = max(max_rmse_error, abs(rmse_full - saved_rmse))
            if not math.isclose(rmse_full, saved_rmse, rel_tol=1e-6, abs_tol=1e-7):
                raise RuntimeError(f"3M potential RMSE mismatch: {method}/seed={seed}; {rmse_full} vs {saved_rmse}.")
            mask_16 = phi <= 1.6 + 1e-10
            rmse_16 = float(np.sqrt(np.mean((prediction[mask_16] - theory[mask_16]) ** 2)))
            full_domain_rmse.append(rmse_full)
            truncated_rmse.append(rmse_16)
            curves[label][seed] = (phi, prediction, theory)
        metrics[label] = {
            "median_rmse_phi_0_to_1p8": float(np.median(full_domain_rmse)),
            "median_rmse_phi_0_to_1p6": float(np.median(truncated_rmse)),
            "mean_rmse_phi_0_to_1p8": float(np.mean(full_domain_rmse)),
            "mean_rmse_phi_0_to_1p6": float(np.mean(truncated_rmse)),
        }
    metrics["validation"] = {"max_abs_rmse_recalculation_error": max_rmse_error}
    return curves, metrics


def plot_potential(path: Path, seeds: list[int], curves: dict[str, dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]], metrics: dict[str, dict[str, float]]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.2), sharex=True, sharey=True)
    for ax, (_method, label, color, _slug) in zip(axes, METHODS):
        predictions = []
        phi = theory = None
        for seed in seeds:
            phi, prediction, theory = curves[label][seed]
            ax.plot(phi, prediction, color=color, alpha=0.23, linewidth=0.9)
            predictions.append(prediction)
        predictions_array = np.stack(predictions)
        median_prediction = np.median(predictions_array, axis=0)
        lower, upper = np.percentile(predictions_array, (10, 90), axis=0)
        ax.fill_between(phi, lower, upper, color=color, alpha=0.12, linewidth=0, label="10th–90th percentile")
        ax.plot(phi, median_prediction, color=color, linewidth=2.5, label="Median prediction")
        ax.plot(phi, theory, color="#252525", linestyle="--", linewidth=1.6, label="Theory")
        ax.axvline(1.6, color="#777777", linestyle=":", linewidth=1.0)
        stats = metrics[label]
        ax.set_title(
            f"{label}\nMedian RMSE: φ 0–1.8 = {stats['median_rmse_phi_0_to_1p8']:.3f}; "
            f"φ 0–1.6 = {stats['median_rmse_phi_0_to_1p6']:.3f}"
        )
        ax.set_xlabel("Potential input φ")
        ax.grid(True, alpha=0.23)
    axes[0].set_ylabel("Potential V(φ)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Potential predictions from all matched 3M checkpoints (10 seeds per method)", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def gate_profiles(row: dict[str, Any], method: str, network_index: int) -> tuple[np.ndarray, np.ndarray]:
    domain_max = 1.8 if network_index == 6 else 1.0
    x = np.linspace(0.0, domain_max, 51)
    if method == "nonlinear_hotspot_shape_both":
        if network_index < 6:
            all_profiles = np.asarray(row["gate_profiles_by_field_neuron_at_median_parameters"], dtype=float)
            profiles = all_profiles[network_index]
        else:
            profiles = np.asarray(row["gate_profiles_by_potential_neuron_at_phi"], dtype=float)
        if profiles.shape != (16, 51):
            raise RuntimeError(f"Malformed nonlinear gate profiles for {NETWORKS[network_index]}: {profiles.shape}.")
    else:
        if network_index < 6:
            center_key = "hotspot_centers_by_field_neuron"
            width_key = "hotspot_widths_by_field_neuron"
            centers = np.asarray(row[center_key][network_index], dtype=float)
            sigmas = np.asarray(row[width_key][network_index], dtype=float)
        else:
            centers = np.asarray(row["hotspot_centers_by_potential_neuron"], dtype=float)
            sigmas = np.asarray(row["hotspot_widths_by_potential_neuron"], dtype=float)
        if centers.shape[0] != 16 or sigmas.shape != centers.shape or np.any(sigmas <= 0):
            raise RuntimeError(f"Malformed Gaussian parameters for {method}/{NETWORKS[network_index]}.")
        if method == "bounded_single_gaussian_both":
            if centers.ndim != 1:
                raise RuntimeError(f"Expected one center per neuron for {NETWORKS[network_index]}.")
            profiles = np.exp(-0.5 * ((x[None, :] - centers[:, None]) / sigmas[:, None]) ** 2)
        else:
            if centers.shape != (16, 2):
                raise RuntimeError(f"Expected two centers per neuron for {NETWORKS[network_index]}.")
            gaussian = np.exp(-0.5 * ((x[None, :, None] - centers[:, None, :]) / sigmas[:, None, :]) ** 2)
            profiles = 1.0 - (1.0 - gaussian[..., 0]) * (1.0 - gaussian[..., 1])
    if not np.isfinite(profiles).all() or np.min(profiles) < -1e-6 or np.max(profiles) > 1.000001:
        raise RuntimeError(f"Invalid gate activation values for {method}/{NETWORKS[network_index]}.")
    return x, profiles


def plot_seed_gate_heatmap(
    path: Path,
    pdf: PdfPages,
    seed: int,
    method: str,
    label: str,
    row: dict[str, Any],
) -> None:
    fig, axes = plt.subplots(1, 7, figsize=(23, 6.8), sharey=True, squeeze=False)
    axes = axes[0]
    fig.subplots_adjust(left=0.065, right=0.93, top=0.83, bottom=0.18, wspace=0.18)
    y_edges = np.arange(17, dtype=float)
    neuron_centers = np.arange(16, dtype=float) + 0.5
    image = None
    for network_index, (ax, network) in enumerate(zip(axes, NETWORKS)):
        x, profiles = gate_profiles(row, method, network_index)
        if profiles.shape != (16, 51):
            raise RuntimeError(f"Unexpected per-seed heatmap shape for {method}/{network}: {profiles.shape}.")
        x_max = 1.8 if network_index == 6 else 1.0
        x_edges = np.linspace(0.0, x_max, profiles.shape[1] + 1)
        image = ax.pcolormesh(
            x_edges,
            y_edges,
            profiles,
            shading="flat",
            vmin=0.0,
            vmax=1.0,
            cmap="magma",
        )
        ax.set_xlim(0.0, x_max)
        ax.set_ylim(16.0, 0.0)
        ax.set_title(network, fontsize=10)
        ax.set_xticks((0.0, x_max / 2.0, x_max), ("0", f"{x_max / 2.0:g}", f"{x_max:g}"))
        ax.set_xlabel("φ" if network_index == 6 else "u", fontsize=9)
        ax.tick_params(axis="x", labelsize=8, length=2)
        if network_index == 0:
            ax.set_ylabel("Neuron", fontsize=9)
            ax.set_yticks(neuron_centers, [f"N{i:02d}" for i in range(1, 17)], fontsize=7)
            ax.tick_params(axis="y", length=2)
        else:
            ax.tick_params(axis="y", left=False, labelleft=False)
    if image is None:
        raise RuntimeError(f"No gate heatmap generated for {method}/{seed}.")
    colorbar = fig.colorbar(image, ax=list(axes), shrink=0.86, pad=0.016)
    colorbar.set_label("Gate probability", fontsize=9)
    fig.suptitle(f"{label} · seed {seed} · 3M per-neuron hotspot map", fontsize=14)
    fig.text(
        0.5,
        0.055,
        "Rows are neurons N01–N16; color shows gate probability. Field gates vary u at median σ and Vₐ context; V varies φ.",
        ha="center",
        fontsize=8.5,
    )
    pdf.savefig(fig, dpi=180, bbox_inches="tight")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_tables(
    seeds: list[int],
    rows: dict[str, dict[int, dict[int, dict[str, Any]]]],
    curves: dict[str, dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]],
    output: Path,
) -> None:
    with (output / "validation_mse_checkpoints.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "seed", "optimizer_epoch", *METRIC_COLUMNS])
        for method, label, _color, _slug in METHODS:
            for seed in seeds:
                for epoch in HISTORY_EPOCHS:
                    row = rows[method][seed][epoch]
                    writer.writerow([label, seed, epoch, *[row[column] for column in METRIC_COLUMNS]])
    with (output / "potential_curves_3m.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "seed", "phi", "predicted_potential", "theory_potential"])
        for _method, label, _color, _slug in METHODS:
            for seed in seeds:
                phi, prediction, theory = curves[label][seed]
                writer.writerows((label, seed, *point) for point in zip(phi, prediction, theory))


def write_index(
    output: Path,
    seeds: list[int],
    rows: dict[str, dict[int, dict[int, dict[str, Any]]]],
    metrics: dict[str, dict[str, float]],
) -> None:
    lines = [
        "# Three-way localization results at 3M",
        "",
        f"Campaign: `{CAMPAIGN}`. Verified status: 30/30 matched seed-method jobs completed at {FINAL_EPOCH:,} epochs.",
        "",
        "Cross-campaign comparison: [combined 3M RMSE and validation-MSE table](../combined_localisation_3m_20261017.md).",
        "",
        "## Figures",
        "",
        "- [Validation-MSE trajectories](validation_mse_trajectories_3m.png): all 10 seeds per method, current and best-so-far saved validation MSE. The x-axis is linear; the y-axis is logarithmic.",
        "- [Potential predictions](potential_predictions_3m.png): current 3M checkpoint predictions over φ=0–1.8, with the theory curve, seed curves, and 10th–90th percentile band.",
        "- [Per-seed hotspot heatmaps (all three methods)](per_seed_hotspot_heatmaps_3m_all_methods.pdf): one page per method-seed pair, with 16 neurons on y, input coordinate on x, and gate probability shown by color.",
        "",
        "## Median 3M potential RMSE across the 10 seeds",
        "",
        "| Method | φ 0–1.8 | φ 0–1.6 |",
        "|---|---:|---:|",
    ]
    for _method, label, _color, _slug in METHODS:
        row = metrics[label]
        lines.append(f"| {label} | {row['median_rmse_phi_0_to_1p8']:.4f} | {row['median_rmse_phi_0_to_1p6']:.4f} |")
    lines.extend(
        [
            "",
            "## Median 3M validation MSE across the 10 seeds",
            "",
            "| Method | Current checkpoint | Best-so-far checkpoint |",
            "|---|---:|---:|",
        ]
    )
    for method, label, _color, _slug in METHODS:
        current = [rows[method][seed][FINAL_EPOCH][METRIC_COLUMNS[0]] for seed in seeds]
        best = [rows[method][seed][FINAL_EPOCH][METRIC_COLUMNS[1]] for seed in seeds]
        lines.append(f"| {label} | {statistics.median(current):.6g} | {statistics.median(best):.6g} |")
    lines.extend(["", "## Per-seed hotspot heatmaps", ""])
    lines.append("The combined PDF has one page for each method and seed. Each page has seven panels (F1–F6 and V): rows N01–N16 are neurons, x is input coordinate u (or φ for V), and color shows gate probability from 0 to 1. Darker cells suppress more of that neuron's activation; brighter cells pass more.")
    lines.append("")
    lines.append("[Open the combined 30-page heatmap PDF](per_seed_hotspot_heatmaps_3m_all_methods.pdf). Individual seed-page PNGs are in `per_seed_hotspot_heatmaps/`.")
    lines.append("")
    for _method, label, _color, slug in METHODS:
        lines.append(f"### {label}")
        lines.append("")
        preview_seed = seeds[0]
        lines.append(f"![{label} per-neuron hotspot heatmap, seed {preview_seed}](per_seed_hotspot_heatmaps/{slug}_seed_{preview_seed}_3m.png)")
        lines.append("")
    lines.extend(
        [
            "",
            "## Loss-curve data boundary",
            "",
            "The completed run saved validation MSE only at epochs 50, 100k, 500k, 1M, and 3M. It did not save per-epoch or per-update training-loss histories. The validation figure connects the actual saved measurements and marks each one; it does not fabricate intermediate loss values.",
            "",
            "CSV files contain the exact saved validation metrics and reconstructed 3M potential curves. Gaussian heatmaps use each neuron's learned center(s) and sigma(s); the K=2 gate uses the trained smooth union. Nonlinear gate values are saved per-neuron outputs at median context values for fields and over φ for V.",
            "",
            f"Matched seeds: {', '.join(str(seed) for seed in seeds)}.",
        ]
    )
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    heatmaps_dir = OUTPUT / "per_seed_hotspot_heatmaps"
    heatmaps_dir.mkdir(parents=True, exist_ok=True)
    seeds, rows = load_campaign()
    plot_validation_mse(OUTPUT / "validation_mse_trajectories_3m.png", seeds, rows)
    curves, metrics = load_potential_curves(seeds, rows)
    plot_potential(OUTPUT / "potential_predictions_3m.png", seeds, curves, metrics)
    with PdfPages(OUTPUT / "per_seed_hotspot_heatmaps_3m_all_methods.pdf") as pdf:
        for method, label, _color, slug in METHODS:
            for seed in seeds:
                row = rows[method][seed][FINAL_EPOCH]
                output_path = heatmaps_dir / f"{slug}_seed_{seed}_3m.png"
                plot_seed_gate_heatmap(output_path, pdf, seed, method, label, row)
    write_tables(seeds, rows, curves, OUTPUT)
    write_index(OUTPUT, seeds, rows, metrics)
    validation_metrics = {}
    for method, label, _color, _slug in METHODS:
        validation_metrics[label] = {
            "median_current_unweighted_validation_mse_3m": float(
                statistics.median(rows[method][seed][FINAL_EPOCH][METRIC_COLUMNS[0]] for seed in seeds)
            ),
            "median_best_so_far_unweighted_validation_mse_3m": float(
                statistics.median(rows[method][seed][FINAL_EPOCH][METRIC_COLUMNS[1]] for seed in seeds)
            ),
        }
    report = {
        "status": "completed",
        "campaign_status": "completed",
        "completed_jobs": len(seeds) * len(METHODS),
        "final_epoch": FINAL_EPOCH,
        "seeds": seeds,
        "potential_metrics": metrics,
        "validation_metrics": validation_metrics,
        "figures": [
            "validation_mse_trajectories_3m.png",
            "potential_predictions_3m.png",
            "per_seed_hotspot_heatmaps_3m_all_methods.pdf",
        ],
        "per_seed_heatmap_png_count": len(list(heatmaps_dir.glob("*.png"))),
        "per_seed_heatmap_pdf_pages": len(seeds) * len(METHODS),
        "loss_note": "Only saved validation MSE at epochs 50, 100k, 500k, 1M, and 3M is available; per-epoch training-loss traces were not recorded.",
        "output_dir": str(OUTPUT),
    }
    (OUTPUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
