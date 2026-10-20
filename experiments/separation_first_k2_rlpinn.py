#!/usr/bin/env python3
"""Test a separation-first K=2 Gaussian gate in the original RL-PINN system.

Each neuron starts with two nearby, equal-width Gaussians whose union is
approximately one K1-sized hotspot. Their centers can move independently
within the input domain; there is no separation penalty or amplitude gate.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

from minimal_k2_gaussian_rlpinn import (  # noqa: E402
    BASE_LR,
    INITIAL_SIGMA,
    RL_PINN_ROOT,
    SEEDS,
    SIGMA_MAX,
    SIGMA_MIN,
    WARMUP_EPOCHS,
    WIDTH,
    _read_baseline_rows,
    _read_single_localization_rows,
    _reference_stats,
    build_solver,
    count_parameters,
    load_checkpoint,
    save_checkpoint,
    seed_everything,
    write_json,
)
from env_wrapper import LocalizedMLP, TorchHoloEnv  # noqa: E402

DEFAULT_OUT = HERE.parents[1] / "repro_runs" / "separation_first_k2_rlpinn_20261004"
MILESTONES = (10_000, 20_000, 25_000, *range(30_000, 100_001, 10_000))
CENTER_EPS = 1e-5
WIDTH_SCALE = 0.75
OFFSET_IN_WIDTHS = 0.25


class SeparationFirstLocalizedMLP(LocalizedMLP):
    """Two equal Gaussian hotspots, smoothly bounded to the input domain."""

    def __init__(self, *, center_directions: np.ndarray, **kwargs: Any):
        super().__init__(**kwargs)
        k1_centers = self.mu.detach().clone()
        width = k1_centers.numel()
        del self.mu
        self.mu = nn.Parameter(torch.zeros((width, 2), dtype=k1_centers.dtype))
        self.sigma = nn.Parameter(torch.empty((width, 2), dtype=k1_centers.dtype))
        self.register_buffer(
            "center_directions",
            torch.as_tensor(center_directions, dtype=k1_centers.dtype).reshape(width),
        )
        self.reset_localization_parameters(k1_centers=k1_centers)

    @property
    def centers(self) -> torch.Tensor:
        """Map unconstrained parameters smoothly into [coord_min, coord_max]."""
        return self.coord_min + (self.coord_max - self.coord_min) * self.mu.sigmoid()

    def _encode_centers(self, centers: torch.Tensor) -> torch.Tensor:
        scaled = (centers - self.coord_min) / (self.coord_max - self.coord_min)
        scaled = scaled.clamp(CENTER_EPS, 1.0 - CENTER_EPS)
        return torch.logit(scaled)

    def reset_localization_parameters(self, *, k1_centers: torch.Tensor | None = None) -> None:
        if k1_centers is None:
            k1_centers = torch.linspace(
                self.coord_min,
                self.coord_max,
                self.mu.shape[0],
                device=self.mu.device,
                dtype=self.mu.dtype,
            )
        else:
            k1_centers = k1_centers.to(device=self.mu.device, dtype=self.mu.dtype)
        k1_widths = torch.full_like(k1_centers, self.initial_sigma)
        hotspot_width = WIDTH_SCALE * k1_widths
        offset = OFFSET_IN_WIDTHS * hotspot_width
        direction = self.center_directions.to(device=self.mu.device, dtype=self.mu.dtype)
        first = (k1_centers - direction * offset).clamp(self.coord_min, self.coord_max)
        second = (k1_centers + direction * offset).clamp(self.coord_min, self.coord_max)
        with torch.no_grad():
            self.mu.copy_(self._encode_centers(torch.stack((first, second), dim=1)))
            self.sigma.copy_(hotspot_width[:, None].expand(-1, 2))

    def _gate(self, coordinate: torch.Tensor) -> torch.Tensor:
        sigma = self.sigma.abs().clamp(self.sigma_min, self.sigma_max).view(1, -1, 2)
        centers = self.centers.view(1, -1, 2)
        z = (coordinate.unsqueeze(-1) - centers) / sigma
        bumps = torch.exp(-0.5 * z.square())
        return 1.0 - (1.0 - bumps[..., 0]) * (1.0 - bumps[..., 1])


class SeparationFirstEnv(TorchHoloEnv):
    """Original RL-PINN with only the six first-layer gates changed to K=2."""

    def __init__(self, *, seed: int, cinns_path: str, device: torch.device):
        self.seed = int(seed)
        super().__init__(
            cinns_path=cinns_path,
            device=device,
            localization_target="pinn",
            localization_kernel="gaussian",
        )

    def _setup_pde(self) -> None:
        # Match the original K1 network and dense-weight initialization stream.
        TorchHoloEnv._setup_pde(self)
        original_nets = self.nets
        rng_state = torch.random.get_rng_state()
        direction_rng = np.random.default_rng(self.seed + 65001)
        two_hotspot_nets = []
        for original in original_nets:
            directions = direction_rng.choice(np.asarray([-1.0, 1.0]), size=WIDTH)
            net = SeparationFirstLocalizedMLP(
                center_directions=directions,
                n_input_units=3,
                hidden_units=(WIDTH, WIDTH),
                n_output_units=1,
                actv=nn.Softplus,
                coord_index=0,
                coord_min=0.0,
                coord_max=1.0,
                kernel="gaussian",
                initial_sigma=INITIAL_SIGMA,
                sigma_min=SIGMA_MIN,
                sigma_max=SIGMA_MAX,
            ).to(self.device).float()
            net.fc_in.load_state_dict(original.fc_in.state_dict())
            net.hidden_layers.load_state_dict(original.hidden_layers.state_dict())
            net.fc_out.load_state_dict(original.fc_out.state_dict())
            two_hotspot_nets.append(net)
        torch.random.set_rng_state(rng_state)
        self.nets = two_hotspot_nets
        params = list(self.V.parameters())
        for net in self.nets:
            params.extend(net.parameters())
        self.optimizer = torch.optim.Adam(params, lr=BASE_LR, foreach=False)
        build_solver(self)


def _residual_mse(env: SeparationFirstEnv, *, training: bool) -> float:
    generator = env.train_generator if training else env.valid_generator
    u, sigma, va = generator.get_examples()
    residuals = env._solver_residuals(
        u.to(env.device), sigma.to(env.device), va.to(env.device), best=False
    )
    values = [float(residual.square().mean().item()) for residual in residuals if residual is not None]
    return float(sum(values) / len(values)) if values else 1e9


def _capture_rng_state() -> tuple[Any, Any, torch.Tensor]:
    return random.getstate(), np.random.get_state(), torch.random.get_rng_state()


def _restore_rng_state(state: tuple[Any, Any, torch.Tensor]) -> None:
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.random.set_rng_state(state[2])


def evaluate(env: SeparationFirstEnv, epoch: int, started: float) -> dict[str, Any]:
    # Diagnostic sampling must not change the subsequent training trajectory.
    rng_state = _capture_rng_state()
    try:
        train_mse = _residual_mse(env, training=True)
    finally:
        _restore_rng_state(rng_state)
    valid_mse = float(env._compute_unweighted_loss(best=False))
    best_valid_mse = float(env._compute_unweighted_loss(best=True))
    phi, potential, theory = env.get_potential_curve(best=False)
    _, best_potential, _ = env.get_potential_curve(best=True)

    distances = []
    centers_by_field: list[list[list[float]]] = []
    widths_by_field: list[list[list[float]]] = []
    distance_by_field: list[list[float]] = []
    for net in env.nets:
        centers = net.centers.detach().cpu().numpy()
        widths = net.sigma.detach().abs().clamp(SIGMA_MIN, SIGMA_MAX).cpu().numpy()
        normalized = np.abs(centers[:, 0] - centers[:, 1]) / np.maximum(widths.mean(axis=1), 1e-12)
        centers_by_field.append(centers.tolist())
        widths_by_field.append(widths.tolist())
        distance_by_field.append(normalized.tolist())
        distances.extend(normalized.tolist())
    distance_values = np.asarray(distances, dtype=np.float64)

    return {
        "optimizer_epoch": int(epoch),
        "elapsed_sec": float(time.time() - started),
        "training_unweighted_residual_mse_on_train_generator": train_mse,
        "validation_unweighted_residual_mse_on_fixed_validation_generator": valid_mse,
        "validation_best_unweighted_residual_mse": best_valid_mse,
        "normalized_center_separation_median": float(np.median(distance_values)),
        "normalized_center_separation_mean": float(np.mean(distance_values)),
        "fraction_neurons_separation_ge_2": float(np.mean(distance_values >= 2.0)),
        "fraction_neurons_separation_lt_1": float(np.mean(distance_values < 1.0)),
        "normalized_center_separation_by_field_neuron": distance_by_field,
        "hotspot_centers_by_field_neuron": centers_by_field,
        "hotspot_widths_by_field_neuron": widths_by_field,
        "potential_current_rmse_100pt_0_to_1p8": float(np.sqrt(np.mean((potential - theory) ** 2))),
        "potential_best_rmse_100pt_0_to_1p8": float(np.sqrt(np.mean((best_potential - theory) ** 2))),
        "potential_grid": np.asarray(phi).tolist(),
    }


def run_seed(seed: int, output_root: Path) -> dict[str, Any]:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    seed_everything(seed)
    device = torch.device("cpu")
    arm_dir = output_root / f"seed_{seed}"
    arm_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    env = SeparationFirstEnv(seed=seed, cinns_path=str(RL_PINN_ROOT), device=device)
    history: list[dict[str, Any]] = []

    existing = sorted(arm_dir.glob("checkpoint_*.pt"))
    if existing:
        completed = load_checkpoint(env, existing[-1])
        summary_path = arm_dir / "summary.json"
        if summary_path.is_file():
            history = json.loads(summary_path.read_text(encoding="utf-8")).get("history", [])
        if not any(row.get("optimizer_epoch") == completed for row in history):
            history.append(evaluate(env, completed, started))
        print(f"[seed={seed}] resumed from epoch={completed}", flush=True)
    else:
        env.reset()
        completed = WARMUP_EPOCHS
        row = evaluate(env, completed, started)
        history.append(row)
        save_checkpoint(env, arm_dir / f"checkpoint_{completed:06d}.pt", completed)
        write_json(arm_dir / "summary.json", {
            "seed": seed,
            "device": str(device),
            "status": "running",
            "trainable_parameters": count_parameters(env),
            "history": history,
        })
        print(
            f"[seed={seed}] epoch={completed} "
            f"val_mse={row['validation_unweighted_residual_mse_on_fixed_validation_generator']:.6g} "
            f"D_median={row['normalized_center_separation_median']:.4f}",
            flush=True,
        )

    try:
        for milestone in MILESTONES:
            if milestone <= completed:
                continue
            for group in env.optimizer.param_groups:
                group["lr"] = BASE_LR
            env._fit_with_full_best_tracking(max_epochs=milestone - completed)
            completed = milestone
            row = evaluate(env, completed, started)
            history.append(row)
            save_checkpoint(env, arm_dir / f"checkpoint_{completed:06d}.pt", completed)
            result_summary = {
                "seed": seed,
                "device": str(device),
                "status": "running" if completed < MILESTONES[-1] else "ok",
                "trainable_parameters": count_parameters(env),
                "history": history,
            }
            write_json(arm_dir / "summary.json", result_summary)
            write_json(arm_dir / "progress.json", {"completed_epochs": completed, "latest": row})
            print(
                f"[seed={seed}] epoch={completed} "
                f"train_mse={row['training_unweighted_residual_mse_on_train_generator']:.6g} "
                f"val_mse={row['validation_unweighted_residual_mse_on_fixed_validation_generator']:.6g} "
                f"D_med={row['normalized_center_separation_median']:.4f} "
                f"split={row['fraction_neurons_separation_ge_2']:.3f}",
                flush=True,
            )

        result = {
            "seed": seed,
            "status": "ok",
            "device": str(device),
            "trainable_parameters": count_parameters(env),
            "elapsed_sec": time.time() - started,
            "history": history,
        }
        write_json(arm_dir / "summary.json", result)
        (arm_dir / "progress.json").unlink(missing_ok=True)
        (arm_dir / "failure.json").unlink(missing_ok=True)
        return result
    except Exception as exc:
        write_json(arm_dir / "failure.json", {
            "seed": seed,
            "status": "failed",
            "completed_epochs": completed,
            "error": repr(exc),
            "traceback": traceback.format_exc(),
            "elapsed_sec": time.time() - started,
        })
        raise


def run_seed_with_retry(seed: int, output_root: Path) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            return run_seed(seed, output_root)
        except Exception as exc:
            last_error = exc
            print(f"[seed={seed}] attempt={attempt}/3 failed: {exc!r}", flush=True)
            if attempt < 3:
                time.sleep(attempt)
    assert last_error is not None
    raise last_error


def _prior_run_rows(path: Path, epoch: int) -> dict[int, dict[str, Any]]:
    if not path.is_file():
        return {}
    summary = json.loads(path.read_text(encoding="utf-8"))
    rows = {}
    for result in summary.get("results", []):
        row = next((item for item in result.get("history", []) if item.get("optimizer_epoch") == epoch), None)
        if row is not None:
            rows[int(result["seed"])] = row
    return rows


def build_comparison(results: list[dict[str, Any]]) -> dict[str, Any]:
    simple_k2_path = HERE.parents[1] / "repro_runs/minimal_k2_gaussian_rlpinn_20261004/summary.json"
    selective_k2_path = HERE.parents[1] / "repro_runs/selective_second_hotspot_rlpinn_20261004/summary.json"
    stages: dict[str, Any] = {}
    for epoch in (50_000, 100_000):
        baseline_rows = _read_baseline_rows(epoch)
        single_rows = _read_single_localization_rows(epoch)
        single_by_seed = {int(row["seed"]): row for row in single_rows}
        current = {
            int(result["seed"]): next(
                (row for row in result["history"] if row["optimizer_epoch"] == epoch), None
            )
            for result in results
        }
        current = {seed: row for seed, row in current.items() if row is not None}
        simple_by_seed = _prior_run_rows(simple_k2_path, epoch)
        selective_by_seed = _prior_run_rows(selective_k2_path, epoch)
        paired = []
        for seed, row in sorted(current.items()):
            single = single_by_seed.get(seed)
            simple = simple_by_seed.get(seed)
            selective = selective_by_seed.get(seed)
            candidate_mse = float(row["validation_unweighted_residual_mse_on_fixed_validation_generator"])
            single_mse = float(single["current_unweighted"]) if single else None
            simple_mse = float(simple["legacy_validation_current_unweighted_mse"]) if simple else None
            selective_mse = float(selective["validation_unweighted_residual_mse_on_fixed_validation_generator"]) if selective else None
            paired.append({
                "seed": seed,
                "separation_first_k2_validation_mse": candidate_mse,
                "single_gaussian_same_seed_validation_mse": single_mse,
                "ratio_over_single_gaussian": candidate_mse / max(single_mse, 1e-15) if single_mse is not None else None,
                "simple_k2_same_seed_validation_mse": simple_mse,
                "ratio_over_simple_k2": candidate_mse / max(simple_mse, 1e-15) if simple_mse is not None else None,
                "selective_k2_same_seed_validation_mse": selective_mse,
                "ratio_over_selective_k2": candidate_mse / max(selective_mse, 1e-15) if selective_mse is not None else None,
                "normalized_center_separation_median": row["normalized_center_separation_median"],
                "fraction_neurons_separation_ge_2": row["fraction_neurons_separation_ge_2"],
            })
        vals = [row["validation_unweighted_residual_mse_on_fixed_validation_generator"] for row in current.values()]
        stages[str(epoch)] = {
            "n": len(vals),
            "validation_mse_median": statistics.median(vals) if vals else None,
            "training_mse_median": statistics.median(
                row["training_unweighted_residual_mse_on_train_generator"] for row in current.values()
            ) if current else None,
            "normalized_center_separation_median_across_seeds": statistics.median(
                row["normalized_center_separation_median"] for row in current.values()
            ) if current else None,
            "split_neuron_fraction_ge_2_median": statistics.median(
                row["fraction_neurons_separation_ge_2"] for row in current.values()
            ) if current else None,
            "merged_neuron_fraction_lt_1_median": statistics.median(
                row["fraction_neurons_separation_lt_1"] for row in current.values()
            ) if current else None,
            "baseline_no_localization": _reference_stats(baseline_rows) if baseline_rows else None,
            "single_pinn_gaussian": _reference_stats(single_rows) if single_rows else None,
            "paired_by_seed": paired,
        }
    return {
        "project": "MTP/LPINNs",
        "status": "ok" if all(result["status"] == "ok" for result in results) else "partial",
        "gate": "g=1-(1-g1)*(1-g2), equal Gaussian widths, independently learned centers",
        "comparison_metric": "Unweighted mean squared holographic residuals on train and fixed historical validation generators",
        "historical_results_read_only": True,
        "stages": stages,
    }


def smoke_test() -> None:
    seed_everything(1)
    env = SeparationFirstEnv(seed=1, cinns_path=str(RL_PINN_ROOT), device=torch.device("cpu"))
    assert len(env.nets) == 6
    assert all(tuple(net.mu.shape) == (WIDTH, 2) for net in env.nets)
    initial_distances = []
    for net in env.nets:
        centers = net.centers.detach()
        widths = net.sigma.detach()
        assert torch.all(centers >= 0.0) and torch.all(centers <= 1.0)
        assert torch.allclose(widths, torch.full((WIDTH, 2), WIDTH_SCALE * INITIAL_SIGMA))
        initial_distances.extend((centers[:, 0] - centers[:, 1]).abs().div(widths.mean(dim=1)).tolist())
    assert max(initial_distances) <= 0.5001 and min(initial_distances) > 0.249
    sample = torch.linspace(0.0, 1.0, 11).reshape(-1, 1)
    output = env.nets[0](torch.cat((sample, torch.zeros_like(sample), torch.zeros_like(sample)), dim=1))
    assert tuple(output.shape) == (11, 1)
    env.reset()
    row = evaluate(env, WARMUP_EPOCHS, time.time())
    print(json.dumps({
        "status": "smoke_ok",
        "networks": len(env.nets),
        "trainable_parameters": count_parameters(env),
        "initial_normalized_center_separation_range": [min(initial_distances), max(initial_distances)],
        "warmup_train_mse": row["training_unweighted_residual_mse_on_train_generator"],
        "warmup_validation_mse": row["validation_unweighted_residual_mse_on_fixed_validation_generator"],
        "warmup_separation_median": row["normalized_center_separation_median"],
    }), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.smoke_test:
        smoke_test()
        return 0
    output_root = args.output_root.resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output directory: {output_root}")
    if not (RL_PINN_ROOT / "Data/Curve_sofT_case3of5.csv").is_file():
        raise FileNotFoundError(f"RL-PINN data not found under {RL_PINN_ROOT}")
    if not (RL_PINN_ROOT / "logs/results/baseline/summary.json").is_file():
        raise FileNotFoundError("historical baseline summary is missing")
    if not (RL_PINN_ROOT / "logs/results/localisation/summary.json").is_file():
        raise FileNotFoundError("historical localization summary is missing")
    output_root.mkdir(parents=True, exist_ok=True)
    config = {
        "project": "MTP/LPINNs",
        "experiment": "separation-first two-Gaussian localization gate on the original RL-PINN system",
        "change_from_single_localizer": "replace each first-layer neuron Gaussian gate by a smooth union of two equal-width Gaussians whose centers are initialized nearby and independently learned",
        "gate": "g_j(u)=1-(1-g_j1(u))*(1-g_j2(u)); g_jk=exp(-0.5*((u-mu_jk)/sigma_jk)^2)",
        "initialization": {
            "width": f"{WIDTH_SCALE} of the K1 width",
            "center": f"K1 center +/- {OFFSET_IN_WIDTHS} times the initialized K2 width, clipped to domain",
            "random_direction": "seeded per seed and neuron; swapping the two symmetric hotspots leaves the gate unchanged",
        },
        "center_constraint": "smooth sigmoid mapping into [0,1]; no center separation constraint or penalty",
        "context_or_amplitude_network": "none",
        "other_changes": "none; original inputs, dense layers, holographic equations, losses, and Adam optimizer",
        "device": "cpu",
        "threads_per_worker": 1,
        "seeds": list(args.seeds),
        "workers": int(args.workers),
        "warmup_epochs": WARMUP_EPOCHS,
        "milestones": list(MILESTONES),
        "optimizer": "Adam, lr=1e-4, betas=(0.9,0.999), matching TorchHoloEnv",
        "baseline_reference": str(RL_PINN_ROOT / "logs/results/baseline/summary.json"),
        "single_localization_reference": str(RL_PINN_ROOT / "logs/results/localisation/summary.json"),
        "reference_files_are_read_only": True,
        "source": str(HERE),
        "rl_pinn_checkout": str(RL_PINN_ROOT),
    }
    write_json(output_root / "config.json", config)
    results: list[dict[str, Any]] = []
    failures = []
    with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as executor:
        futures = {executor.submit(run_seed_with_retry, seed, output_root): seed for seed in args.seeds}
        for future in as_completed(futures):
            seed = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                failures.append({"seed": seed, "error": repr(exc)})
    results.sort(key=lambda row: int(row["seed"]))
    comparison = build_comparison(results) if results else {}
    payload = {
        "config": config,
        "status": "failed" if failures else ("ok" if len(results) == len(args.seeds) else "partial"),
        "results": results,
        "failures": failures,
        "stage_comparisons": comparison,
    }
    write_json(output_root / "summary.json", payload)
    write_json(output_root / "comparison.json", comparison)
    print(json.dumps({"status": payload["status"], "stage_comparisons": comparison}, indent=2), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
