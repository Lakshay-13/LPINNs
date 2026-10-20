#!/usr/bin/env python3
"""Create matched per-seed neuron-by-input maps for localization gates."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from plot_three_million_gate_diagnostics import (
    FINAL_EPOCH,
    METHODS,
    load_campaign,
    profiles_at_3m,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "results"
    / "localization_gate_comparison_20261013"
    / "per_seed_neuron_maps_3m"
)
NEURON_COUNT = 16


def plot_seed(
    output: Path,
    seed_number: int,
    seed: int,
    field: np.ndarray,
    potential: np.ndarray,
    method_label: str,
) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(14.5, 12), constrained_layout=False)
    axes_flat = list(axes.flat)
    plots = [
        (field[index], "u", 0.0, 1.0, f"F{index + 1}")
        for index in range(6)
    ]
    plots.append((potential, "φ", 0.0, 1.8, "V"))
    image = None
    neuron_ids = np.arange(1, NEURON_COUNT + 1)

    for index, (values, coordinate, x_min, x_max, network) in enumerate(plots):
        ax = axes_flat[index]
        image = ax.imshow(
            values,
            origin="upper",
            aspect="auto",
            interpolation="nearest",
            extent=(x_min, x_max, NEURON_COUNT + 0.5, 0.5),
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
        )
        ax.set_title(f"{network} gate", loc="left", fontweight="bold")
        ax.set_xlabel(f"Input {coordinate}")
        ax.set_ylabel("Neuron")
        ax.set_yticks(neuron_ids)
        ax.set_yticklabels([str(n) for n in neuron_ids], fontsize=8)
        ax.set_xticks(np.linspace(x_min, x_max, 5))
        ax.set_xlim(x_min, x_max)
        ax.grid(False)

    note_ax = axes_flat[7]
    note_ax.axis("off")
    note_ax.text(
        0.02,
        0.95,
        "How to read this page\n\n"
        "One horizontal strip is one neuron's\n"
        "gate probability across the input.\n\n"
        "Color 0–1: dark suppresses; bright passes.\n"
        "These are gate probabilities, not the\n"
        "post-gate neuron activations.\n\n"
        "F1–F6: sweep u from 0 to 1. Other field\n"
        "inputs are held at this seed's median.\n\n"
        "V: sweep φ from 0 to 1.8.",
        va="top",
        ha="left",
        fontsize=10,
        linespacing=1.45,
        wrap=True,
    )
    fig.suptitle(
        f"{method_label} at 3M — seed {seed_number}/10 (seed={seed})\n"
        "Rows are the 16 first-layer neurons; columns are input coordinates",
        fontsize=15,
        y=0.98,
    )
    fig.subplots_adjust(left=0.075, right=0.88, top=0.91, bottom=0.06, hspace=0.36, wspace=0.23)
    colorbar_axis = fig.add_axes((0.92, 0.22, 0.018, 0.55))
    colorbar = fig.colorbar(image, cax=colorbar_axis)
    colorbar.set_label("Gate probability", rotation=90)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_index(output_dir: Path, seeds: list[int]) -> None:
    lines = [
        "# Per-seed neuron gate maps at 3M",
        "",
        "These maps show the saved 3M gate profiles for four methods, using the same ten matched seeds and the same layout.",
        "Each image has seven panels: F1–F6 field networks and V potential network. Within each panel, the vertical axis lists neurons 1–16 and the horizontal axis is that network's input coordinate. Color encodes gate probability from 0 (suppressed) to 1 (passed through).",
        "",
        "For F1–F6, `u` is swept from 0 to 1 while the other field inputs are held at that seed's median values. For V, `φ` is swept from 0 to 1.8. These are gate probabilities, not post-gate neuron activations.",
    ]
    map_methods = (
        ("gaussian_both", "Single Gaussian (K=1)", "gaussian"),
        ("neural_sigmoid_both", "Affine sigmoid", "affine_sigmoid"),
        ("nonlinear_tanh_sigmoid_both", "Nonlinear sigmoid", "nonlinear_sigmoid"),
        ("sparse_nonlinear_tanh_sigmoid_both", "Sparse nonlinear sigmoid (activity budget 0.5, coverage floor 5)", None),
    )
    for _method, label, prefix in map_methods:
        lines.extend(["", f"## {label}", ""])
        for seed_number, seed in enumerate(seeds, start=1):
            filename = f"{prefix}_seed_{seed}.png" if prefix else f"seed_{seed}.png"
            lines.extend(
                [
                    f"### Seed {seed_number}/10 — `{seed}`",
                    "",
                    f"![{label} per-neuron gate probabilities for seed {seed_number}, seed value {seed}]({filename})",
                    "",
                    f"[Open full-size image]({filename})",
                    "",
                ]
            )
    (output_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    seeds, rows = load_campaign()
    DEFAULT_OUTPUT.mkdir(parents=True, exist_ok=True)
    created = 0
    for method, label, _color, _root in METHODS[:3]:
        prefix = {
            "gaussian_both": "gaussian",
            "neural_sigmoid_both": "affine_sigmoid",
            "nonlinear_tanh_sigmoid_both": "nonlinear_sigmoid",
        }[method]
        for seed_number, seed in enumerate(seeds, start=1):
            row = rows[method][seed][FINAL_EPOCH]
            field = np.stack([profiles_at_3m(row, method, index) for index in range(6)])
            potential = profiles_at_3m(row, method, 6)
            if field.shape != (6, NEURON_COUNT, 51) or potential.shape != (NEURON_COUNT, 51):
                raise RuntimeError(f"Unexpected profile dimensions for {method}, seed={seed}.")
            if not all(np.isfinite(values).all() and values.min() >= 0.0 and values.max() <= 1.0 for values in (field, potential)):
                raise RuntimeError(f"Invalid gate probabilities for {method}, seed={seed}.")
            output = DEFAULT_OUTPUT / f"{prefix}_seed_{seed}.png"
            plot_seed(output, seed_number, seed, field, potential, label)
            created += 1
    write_index(DEFAULT_OUTPUT, seeds)
    print(f"Created {created} new per-seed maps and updated index: {DEFAULT_OUTPUT}")


if __name__ == "__main__":
    main()
