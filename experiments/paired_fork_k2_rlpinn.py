#!/usr/bin/env python3
"""Paired K1-to-K2 continuation on shared RL-PINN checkpoints.

Train a K1 trunk to 50k, then continue three branches to 100k: K1, an
identical K1 null branch, and a function-preserving two-Gaussian mixture.
The RL-PINN equations, input, dense networks, losses, and optimizer are fixed.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import statistics
import sys
import tempfile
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
    seed_everything,
    write_json,
)
from env_wrapper import LocalizedMLP, TorchHoloEnv  # noqa: E402

DEFAULT_OUT = HERE.parents[1] / "repro_runs" / "paired_fork_k2_rlpinn_20261004"
TRUNK_MILESTONES = (10_000, 20_000, 30_000, 40_000, 50_000)
BRANCH_MILESTONES = (60_000, 70_000, 80_000, 90_000, 100_000)
CENTER_EPS = 1e-5
FORK_OFFSET_IN_WIDTHS = 0.05
SPLIT_TEST_OFFSET_IN_WIDTHS = 0.5


def capture_rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.random.get_rng_state(),
    }


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.random.set_rng_state(state["torch"])


def save_checkpoint(env: TorchHoloEnv, path: Path, epoch: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "optimizer_epoch": int(epoch),
        "nets": [{key: value.detach().cpu().clone() for key, value in net.state_dict().items()} for net in env.nets],
        "potential": {key: value.detach().cpu().clone() for key, value in env.V.state_dict().items()},
        "optimizer": copy.deepcopy(env.optimizer.state_dict()),
        "best_state": copy.deepcopy(env.best_full_state),
        "s_v": np.asarray(env.s_v, dtype=np.float32).copy(),
        "rng_state": capture_rng_state(),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load_checkpoint(
    env: TorchHoloEnv,
    path: Path,
    *,
    load_optimizer: bool = True,
    restore_rng: bool = True,
) -> dict[str, Any]:
    state = torch.load(path, map_location=env.device, weights_only=False)
    for net, net_state in zip(env.nets, state["nets"]):
        net.load_state_dict(net_state)
    env.V.load_state_dict(state["potential"])
    if load_optimizer:
        env.optimizer.load_state_dict(state["optimizer"])
    env.best_full_state = copy.deepcopy(state.get("best_state"))
    env.s_v = np.asarray(state.get("s_v", np.ones(7)), dtype=np.float32).copy()
    env.optim_state["cnt"] = 0
    if restore_rng and state.get("rng_state") is not None:
        restore_rng_state(state["rng_state"])
    return state


class SplitProbeLocalizedMLP(LocalizedMLP):
    """K1 gate with an evaluation-only symmetric single-neuron split probe."""

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self._split_probe: tuple[int, float] | None = None

    def _gate(self, coordinate: torch.Tensor) -> torch.Tensor:
        sigma = self.sigma.abs().clamp(self.sigma_min, self.sigma_max).view(1, -1)
        mu = self.mu.view(1, -1)
        gates = torch.exp(-0.5 * ((coordinate - mu) / sigma).square())
        if self._split_probe is not None:
            index, offset = self._split_probe
            center = self.mu[index]
            width = self.sigma[index].abs().clamp(self.sigma_min, self.sigma_max)
            left = torch.exp(-0.5 * ((coordinate - (center - offset)) / width).square())
            right = torch.exp(-0.5 * ((coordinate - (center + offset)) / width).square())
            split_gate = 0.5 * (left + right)
            gates = torch.cat((gates[:, :index], split_gate, gates[:, index + 1 :]), dim=1)
        return gates


class MixtureTwoHotspotMLP(LocalizedMLP):
    """K1 Gaussian generalized to a trainable, two-component Gaussian mixture."""

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        k1_centers = self.mu.detach().clone()
        k1_widths = self.sigma.detach().clone()
        width = k1_centers.numel()
        self.mu = nn.Parameter(torch.zeros((width, 2), dtype=k1_centers.dtype))
        self.sigma = nn.Parameter(torch.empty((width, 2), dtype=k1_widths.dtype))
        self.rho = nn.Parameter(torch.zeros(width, dtype=k1_centers.dtype))
        self.initialize_from_k1(k1_centers, k1_widths)

    @property
    def centers(self) -> torch.Tensor:
        return self.coord_min + (self.coord_max - self.coord_min) * self.mu.sigmoid()

    def _encode_centers(self, centers: torch.Tensor) -> torch.Tensor:
        scaled = (centers - self.coord_min) / (self.coord_max - self.coord_min)
        return torch.logit(scaled.clamp(CENTER_EPS, 1.0 - CENTER_EPS))

    def initialize_from_k1(self, centers: torch.Tensor, widths: torch.Tensor) -> None:
        centers = centers.to(device=self.mu.device, dtype=self.mu.dtype).reshape(-1)
        widths = widths.to(device=self.sigma.device, dtype=self.sigma.dtype).reshape(-1)
        centers = centers.clamp(self.coord_min, self.coord_max)
        requested_offset = FORK_OFFSET_IN_WIDTHS * widths
        boundary_margin = torch.minimum(centers - self.coord_min, self.coord_max - centers)
        boundary_floor = 0.005 * widths
        offset = torch.where(
            boundary_margin < requested_offset,
            torch.minimum(requested_offset, torch.maximum(boundary_margin, boundary_floor)),
            requested_offset,
        )
        left = (centers - offset).clamp(self.coord_min, self.coord_max)
        right = (centers + offset).clamp(self.coord_min, self.coord_max)
        with torch.no_grad():
            self.mu.copy_(self._encode_centers(torch.stack((left, right), dim=1)))
            self.sigma.copy_(widths[:, None].expand(-1, 2))
            self.rho.zero_()

    def reset_localization_parameters(self) -> None:
        centers = torch.linspace(self.coord_min, self.coord_max, self.mu.shape[0], device=self.mu.device)
        widths = torch.full_like(centers, self.initial_sigma)
        self.initialize_from_k1(centers, widths)

    def _gate(self, coordinate: torch.Tensor) -> torch.Tensor:
        sigma = self.sigma.abs().clamp(self.sigma_min, self.sigma_max).view(1, -1, 2)
        centers = self.centers.view(1, -1, 2)
        z = (coordinate.unsqueeze(-1) - centers) / sigma
        bumps = torch.exp(-0.5 * z.square())
        pi = torch.sigmoid(self.rho).view(1, -1)
        return pi * bumps[..., 0] + (1.0 - pi) * bumps[..., 1]


class K1ForkEnv(TorchHoloEnv):
    def __init__(self, *, seed: int, cinns_path: str, device: torch.device):
        self.seed = int(seed)
        super().__init__(
            cinns_path=cinns_path,
            device=device,
            localization_target="pinn",
            localization_kernel="gaussian",
        )

    def _setup_pde(self) -> None:
        TorchHoloEnv._setup_pde(self)
        original_nets = self.nets
        rng_state = torch.random.get_rng_state()
        probe_nets = []
        for original in original_nets:
            net = SplitProbeLocalizedMLP(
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
            probe_nets.append(net)
        torch.random.set_rng_state(rng_state)
        self.nets = probe_nets
        params = list(self.V.parameters())
        for net in self.nets:
            params.extend(net.parameters())
        self.optimizer = torch.optim.Adam(params, lr=BASE_LR, foreach=False)
        build_solver(self)


class MixtureForkEnv(K1ForkEnv):
    def _setup_pde(self) -> None:
        TorchHoloEnv._setup_pde(self)
        original_nets = self.nets
        rng_state = torch.random.get_rng_state()
        mixture_nets = []
        for original in original_nets:
            net = MixtureTwoHotspotMLP(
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
            mixture_nets.append(net)
        torch.random.set_rng_state(rng_state)
        self.nets = mixture_nets
        params = list(self.V.parameters())
        for net in self.nets:
            params.extend(net.parameters())
        self.optimizer = torch.optim.Adam(params, lr=BASE_LR, foreach=False)
        build_solver(self)


def _residual_mse(env: TorchHoloEnv, *, training: bool) -> float:
    generator = env.train_generator if training else env.valid_generator
    u, sigma, va = generator.get_examples()
    residuals = env._solver_residuals(
        u.to(env.device), sigma.to(env.device), va.to(env.device), best=False
    )
    values = [float(residual.square().mean().item()) for residual in residuals if residual is not None]
    return float(sum(values) / len(values)) if values else 1e9


def _centers_and_widths(net: nn.Module) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(net, MixtureTwoHotspotMLP):
        centers = net.centers.detach().cpu().numpy()
        widths = net.sigma.detach().abs().clamp(SIGMA_MIN, SIGMA_MAX).cpu().numpy()
    else:
        centers = net.mu.detach().cpu().numpy()
        widths = net.sigma.detach().abs().clamp(SIGMA_MIN, SIGMA_MAX).cpu().numpy()
    return centers, widths


def evaluate(env: TorchHoloEnv, epoch: int, started: float) -> dict[str, Any]:
    rng_state = capture_rng_state()
    try:
        train_mse = _residual_mse(env, training=True)
    finally:
        restore_rng_state(rng_state)
    valid_mse = float(env._compute_unweighted_loss(best=False))
    best_valid_mse = float(env._compute_unweighted_loss(best=True))
    phi, potential, theory = env.get_potential_curve(best=False)
    _, best_potential, _ = env.get_potential_curve(best=True)
    centers_by_field, widths_by_field, distances, mixing_by_field = [], [], [], []
    for net in env.nets:
        centers, widths = _centers_and_widths(net)
        centers_by_field.append(centers.tolist())
        widths_by_field.append(widths.tolist())
        if centers.ndim == 2:
            d = np.abs(centers[:, 0] - centers[:, 1]) / np.maximum(widths.mean(axis=1), 1e-12)
            distances.extend(d.tolist())
            mixing_by_field.append(torch.sigmoid(net.rho.detach()).cpu().numpy().tolist())
    distance_values = np.asarray(distances, dtype=np.float64)
    metrics: dict[str, Any] = {
        "optimizer_epoch": int(epoch),
        "elapsed_sec": float(time.time() - started),
        "training_unweighted_residual_mse_on_train_generator": train_mse,
        "validation_unweighted_residual_mse_on_fixed_validation_generator": valid_mse,
        "validation_best_unweighted_residual_mse": best_valid_mse,
        "hotspot_centers_by_field_neuron": centers_by_field,
        "hotspot_widths_by_field_neuron": widths_by_field,
        "potential_current_rmse_100pt_0_to_1p8": float(np.sqrt(np.mean((potential - theory) ** 2))),
        "potential_best_rmse_100pt_0_to_1p8": float(np.sqrt(np.mean((best_potential - theory) ** 2))),
        "potential_grid": np.asarray(phi).tolist(),
    }
    if distance_values.size:
        pi_values = np.concatenate([np.asarray(values) for values in mixing_by_field])
        metrics.update({
            "normalized_center_separation_median": float(np.median(distance_values)),
            "normalized_center_separation_by_field_neuron": [
                (
                    np.abs(np.asarray(centers)[:, 0] - np.asarray(centers)[:, 1])
                    / np.maximum(np.asarray(widths).mean(axis=1), 1e-12)
                ).tolist()
                for centers, widths in zip(centers_by_field, widths_by_field)
            ],
            "fraction_neurons_separation_ge_2": float(np.mean(distance_values >= 2.0)),
            "fraction_neurons_separation_lt_1": float(np.mean(distance_values < 1.0)),
            "mixing_pi_median": float(np.median(pi_values)),
            "mixing_pi_fraction_below_0p1_or_above_0p9": float(np.mean((pi_values < 0.1) | (pi_values > 0.9))),
            "mixing_pi_by_field_neuron": mixing_by_field,
        })
    return metrics


def _training_objective(env: K1ForkEnv, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> float:
    u, sigma, va = batch
    residuals = env._solver_residuals(
        u.to(env.device), sigma.to(env.device), va.to(env.device), best=False
    )
    return float(sum(residual.square().mean() for residual in residuals if residual is not None).item())


def run_split_sensitivity(env: K1ForkEnv, output_path: Path, seed: int) -> dict[str, Any]:
    if output_path.is_file():
        return json.loads(output_path.read_text(encoding="utf-8"))
    rng_state = capture_rng_state()
    try:
        u, sigma, va = env.train_generator.get_examples()
        batch = (u.detach(), sigma.detach(), va.detach())
        base_loss = _training_objective(env, batch)
        rows = []
        for field_index, net in enumerate(env.nets):
            for neuron_index in range(net.mu.numel()):
                width = float(net.sigma[neuron_index].detach().abs().clamp(SIGMA_MIN, SIGMA_MAX))
                center = float(net.mu[neuron_index].detach())
                net._split_probe = (neuron_index, SPLIT_TEST_OFFSET_IN_WIDTHS * width)
                split_loss = _training_objective(env, batch)
                net._split_probe = None
                delta = split_loss - base_loss
                rows.append({
                    "field_index": field_index,
                    "neuron_index": neuron_index,
                    "center": center,
                    "width": width,
                    "base_training_objective": base_loss,
                    "split_training_objective": split_loss,
                    "delta_L": delta,
                    "relative_delta_L": delta / max(abs(base_loss), 1e-15),
                    "split_is_locally_helpful": delta < 0.0,
                })
            print(f"[seed={seed}] splitting sensitivity field={field_index + 1}/6 complete", flush=True)
        result = {
            "seed": seed,
            "epoch": 50_000,
            "probe": "replace one K1 Gaussian by an equal-weight mixture at c +/- 0.5*sigma, one neuron at a time",
            "objective": "sum of mean squared holographic residuals on one fixed train-generator batch",
            "base_training_objective": base_loss,
            "neurons_tested": len(rows),
            "negative_delta_fraction": float(np.mean([row["delta_L"] < 0.0 for row in rows])),
            "rows": rows,
        }
        write_json(output_path, result)
        return result
    finally:
        for net in env.nets:
            net._split_probe = None
        restore_rng_state(rng_state)


def _load_fork_state(env: TorchHoloEnv, trunk_path: Path, *, mixture: bool, seed: int) -> dict[str, Any]:
    trunk_state = torch.load(trunk_path, map_location=env.device, weights_only=False)
    if mixture:
        for net, k1_state in zip(env.nets, trunk_state["nets"]):
            net.fc_in.load_state_dict({key.removeprefix("fc_in."): value for key, value in k1_state.items() if key.startswith("fc_in.")})
            net.hidden_layers.load_state_dict({
                key.removeprefix("hidden_layers."): value for key, value in k1_state.items() if key.startswith("hidden_layers.")
            })
            net.fc_out.load_state_dict({key.removeprefix("fc_out."): value for key, value in k1_state.items() if key.startswith("fc_out.")})
            net.initialize_from_k1(k1_state["mu"], k1_state["sigma"])
    else:
        for net, k1_state in zip(env.nets, trunk_state["nets"]):
            net.load_state_dict(k1_state)
    env.V.load_state_dict(trunk_state["potential"])
    env.s_v = np.asarray(trunk_state.get("s_v", np.ones(7)), dtype=np.float32).copy()
    env.optimizer.state.clear()
    for group in env.optimizer.param_groups:
        group["lr"] = BASE_LR
        group["betas"] = (0.9, 0.999)
    env.best_full_state = None
    env.best_full_loss = None
    env.optim_state["cnt"] = 0
    restore_rng_state(trunk_state["rng_state"])
    return trunk_state


def _fork_gate_deviation(k1_states: list[dict[str, torch.Tensor]], env: MixtureForkEnv) -> float:
    coordinate = torch.linspace(0.0, 1.0, 257, device=env.device).reshape(-1, 1)
    deviations = []
    for k1_state, net in zip(k1_states, env.nets):
        k1_mu = k1_state["mu"].to(env.device).view(1, -1)
        k1_sigma = k1_state["sigma"].to(env.device).abs().clamp(SIGMA_MIN, SIGMA_MAX).view(1, -1)
        k1_gate = torch.exp(-0.5 * ((coordinate - k1_mu) / k1_sigma).square())
        k2_gate = net._gate(coordinate)
        deviations.append(float((k1_gate - k2_gate).abs().max().detach()))
    return max(deviations, default=0.0)


def _train_to_trunk(seed: int, output_root: Path, device: torch.device) -> tuple[K1ForkEnv, list[dict[str, Any]], float]:
    trunk_dir = output_root / f"seed_{seed}" / "trunk"
    trunk_dir.mkdir(parents=True, exist_ok=True)
    env = K1ForkEnv(seed=seed, cinns_path=str(RL_PINN_ROOT), device=device)
    started = time.time()
    history: list[dict[str, Any]] = []
    existing = sorted(trunk_dir.glob("checkpoint_*.pt"))
    if existing:
        state = load_checkpoint(env, existing[-1], load_optimizer=True, restore_rng=True)
        completed = int(state["optimizer_epoch"])
        summary_path = trunk_dir / "summary.json"
        if summary_path.is_file():
            history = json.loads(summary_path.read_text(encoding="utf-8")).get("history", [])
        if not any(row.get("optimizer_epoch") == completed for row in history):
            history.append(evaluate(env, completed, started))
        print(f"[seed={seed}] trunk resumed at {completed}", flush=True)
    else:
        seed_everything(seed)
        env.reset()
        completed = WARMUP_EPOCHS
        history.append(evaluate(env, completed, started))
        save_checkpoint(env, trunk_dir / f"checkpoint_{completed:06d}.pt", completed)
        write_json(trunk_dir / "summary.json", {"seed": seed, "status": "running", "history": history})
        print(f"[seed={seed}] trunk warmup completed", flush=True)

    for milestone in TRUNK_MILESTONES:
        if milestone <= completed:
            continue
        env._fit_with_full_best_tracking(max_epochs=milestone - completed)
        completed = milestone
        row = evaluate(env, completed, started)
        history.append(row)
        save_checkpoint(env, trunk_dir / f"checkpoint_{completed:06d}.pt", completed)
        write_json(trunk_dir / "summary.json", {
            "seed": seed,
            "status": "running" if completed < TRUNK_MILESTONES[-1] else "ok",
            "trainable_parameters": count_parameters(env),
            "history": history,
        })
        print(f"[seed={seed}] trunk epoch={completed} val_mse={row['validation_unweighted_residual_mse_on_fixed_validation_generator']:.6g}", flush=True)
    return env, history, started


def run_branch(
    seed: int,
    branch_name: str,
    trunk_path: Path,
    output_root: Path,
    device: torch.device,
    started: float,
) -> dict[str, Any]:
    mixture = branch_name == "B3_mixture_k2"
    env: TorchHoloEnv = (
        MixtureForkEnv(seed=seed, cinns_path=str(RL_PINN_ROOT), device=device)
        if mixture else K1ForkEnv(seed=seed, cinns_path=str(RL_PINN_ROOT), device=device)
    )
    arm_dir = output_root / f"seed_{seed}" / branch_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    existing = sorted(arm_dir.glob("checkpoint_*.pt"))
    if existing:
        state = load_checkpoint(env, existing[-1], load_optimizer=True, restore_rng=True)
        completed = int(state["optimizer_epoch"])
        summary_path = arm_dir / "summary.json"
        if summary_path.is_file():
            history = json.loads(summary_path.read_text(encoding="utf-8")).get("history", [])
        if not any(row.get("optimizer_epoch") == completed for row in history):
            history.append(evaluate(env, completed, started))
        print(f"[seed={seed} {branch_name}] resumed at {completed}", flush=True)
    else:
        trunk_state = _load_fork_state(env, trunk_path, mixture=mixture, seed=seed)
        completed = 50_000
        row = evaluate(env, completed, started)
        if mixture:
            row["function_preservation_max_abs_gate_error"] = _fork_gate_deviation(
                trunk_state["nets"], env  # type: ignore[arg-type]
            )
        history.append(row)
        save_checkpoint(env, arm_dir / "checkpoint_050000.pt", completed)
        write_json(arm_dir / "summary.json", {
            "seed": seed,
            "branch": branch_name,
            "status": "running",
            "trainable_parameters": count_parameters(env),
            "history": history,
        })
        print(
            f"[seed={seed} {branch_name}] fork val_mse="
            f"{row['validation_unweighted_residual_mse_on_fixed_validation_generator']:.6g}",
            flush=True,
        )
    try:
        for milestone in BRANCH_MILESTONES:
            if milestone <= completed:
                continue
            for group in env.optimizer.param_groups:
                group["lr"] = BASE_LR
            env._fit_with_full_best_tracking(max_epochs=milestone - completed)
            completed = milestone
            row = evaluate(env, completed, started)
            history.append(row)
            save_checkpoint(env, arm_dir / f"checkpoint_{completed:06d}.pt", completed)
            write_json(arm_dir / "summary.json", {
                "seed": seed,
                "branch": branch_name,
                "status": "running" if completed < BRANCH_MILESTONES[-1] else "ok",
                "trainable_parameters": count_parameters(env),
                "history": history,
            })
            write_json(arm_dir / "progress.json", {"completed_epochs": completed, "latest": row})
            print(
                f"[seed={seed} {branch_name}] epoch={completed} "
                f"val_mse={row['validation_unweighted_residual_mse_on_fixed_validation_generator']:.6g}"
                + (
                    f" D_med={row['normalized_center_separation_median']:.4f}"
                    f" split={row['fraction_neurons_separation_ge_2']:.3f}"
                    if mixture else ""
                ),
                flush=True,
            )
        result = {
            "seed": seed,
            "branch": branch_name,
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
            "branch": branch_name,
            "status": "failed",
            "completed_epochs": completed,
            "error": repr(exc),
            "traceback": traceback.format_exc(),
        })
        raise


def run_seed(seed: int, output_root: Path) -> dict[str, Any]:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    device = torch.device("cpu")
    started = time.time()
    seed_dir = output_root / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    trunk_path = seed_dir / "trunk" / "checkpoint_050000.pt"
    trunk_env, trunk_history, _ = _train_to_trunk(seed, output_root, device)
    trunk_split = run_split_sensitivity(
        trunk_env,
        seed_dir / "split_sensitivity.json",
        seed,
    )
    del trunk_env
    branches = []
    for branch_name in ("B1_K1_continued", "B2_K1_null_repeat", "B3_mixture_k2"):
        branches.append(run_branch(seed, branch_name, trunk_path, output_root, device, started))
    result = {
        "seed": seed,
        "status": "ok",
        "device": str(device),
        "elapsed_sec": time.time() - started,
        "trunk_history": trunk_history,
        "split_sensitivity": trunk_split,
        "branches": branches,
    }
    write_json(seed_dir / "summary.json", result)
    return result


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


def _epoch_row(history: list[dict[str, Any]], epoch: int) -> dict[str, Any] | None:
    return next((row for row in history if row.get("optimizer_epoch") == epoch), None)


def build_comparison(results: list[dict[str, Any]]) -> dict[str, Any]:
    epochs = (50_000, 100_000)
    stages: dict[str, Any] = {}
    for epoch in epochs:
        baseline = _read_baseline_rows(epoch)
        single = _read_single_localization_rows(epoch)
        single_by_seed = {int(row["seed"]): row for row in single}
        trunk_rows, branch_rows = {}, {}
        for result in results:
            seed = int(result["seed"])
            if epoch == 50_000:
                row = _epoch_row(result["trunk_history"], epoch)
                if row is not None:
                    trunk_rows[seed] = row
            else:
                branch_rows[seed] = {}
                for branch in result["branches"]:
                    row = _epoch_row(branch["history"], epoch)
                    if row is not None:
                        branch_rows[seed][branch["branch"]] = row
        vals = [row["validation_unweighted_residual_mse_on_fixed_validation_generator"] for row in trunk_rows.values()]
        paired = []
        if epoch == 100_000:
            for result in sorted(results, key=lambda item: int(item["seed"])):
                seed = int(result["seed"])
                arms = branch_rows.get(seed, {})
                b1 = arms.get("B1_K1_continued")
                b2 = arms.get("B2_K1_null_repeat")
                b3 = arms.get("B3_mixture_k2")
                if not (b1 and b2 and b3):
                    continue
                m1 = float(b1["validation_unweighted_residual_mse_on_fixed_validation_generator"])
                m2 = float(b2["validation_unweighted_residual_mse_on_fixed_validation_generator"])
                m3 = float(b3["validation_unweighted_residual_mse_on_fixed_validation_generator"])
                single_ref = single_by_seed.get(seed)
                null_ratio = m2 / max(m1, 1e-15)
                treatment_ratio = m3 / max(m1, 1e-15)
                paired.append({
                    "seed": seed,
                    "B1_K1_mse": m1,
                    "B2_K1_null_mse": m2,
                    "B3_mixture_k2_mse": m3,
                    "null_ratio_B2_over_B1": null_ratio,
                    "effect_ratio_B3_over_B1": treatment_ratio,
                    "null_band_upper_bound": min(null_ratio, 1.0 / max(null_ratio, 1e-15)),
                    "B3_below_empirical_null_band": treatment_ratio < min(null_ratio, 1.0 / max(null_ratio, 1e-15)),
                    "historical_single_gaussian_mse": float(single_ref["current_unweighted"]) if single_ref else None,
                    "B3_over_historical_single_ratio": m3 / max(float(single_ref["current_unweighted"]), 1e-15) if single_ref else None,
                    "B3_median_D": b3["normalized_center_separation_median"],
                    "B3_fraction_D_ge_2": b3["fraction_neurons_separation_ge_2"],
                    "B3_fraction_D_lt_1": b3["fraction_neurons_separation_lt_1"],
                    "B3_median_pi": b3["mixing_pi_median"],
                })
        split_test_rows = [
            row for result in results
            for row in result.get("split_sensitivity", {}).get("rows", [])
        ]
        split_test_negative_fraction = (
            float(np.mean([row["split_is_locally_helpful"] for row in split_test_rows]))
            if split_test_rows else None
        )
        stages[str(epoch)] = {
            "n": len(vals) if epoch == 50_000 else len(paired),
            "common_trunk_or_B1_validation_mse_median": statistics.median(vals) if vals else (
                statistics.median([row["B1_K1_mse"] for row in paired]) if paired else None
            ),
            "baseline_no_localization": _reference_stats(baseline) if baseline else None,
            "historical_single_pinn_gaussian": _reference_stats(single) if single else None,
            "split_sensitivity_negative_delta_fraction": split_test_negative_fraction,
            "paired_branches": paired,
            "median_B3_over_B1_ratio": statistics.median(row["effect_ratio_B3_over_B1"] for row in paired) if paired else None,
            "median_B2_over_B1_null_ratio": statistics.median(row["null_ratio_B2_over_B1"] for row in paired) if paired else None,
            "all_B3_below_null_band": bool(paired) and all(row["B3_below_empirical_null_band"] for row in paired),
            "median_effect_ratio_at_most_0p95": bool(paired) and statistics.median(row["effect_ratio_B3_over_B1"] for row in paired) <= 0.95,
            "median_split_fraction_at_least_0p1": bool(paired) and statistics.median(row["B3_fraction_D_ge_2"] for row in paired) >= 0.1,
        }
    return {
        "project": "MTP/LPINNs",
        "status": "ok" if all(result["status"] == "ok" for result in results) else "partial",
        "paired_design": "K1 trunk through 50k, then K1 continuation, K1 null repeat, and function-preserving K2 mixture continuation through 100k",
        "null_band": "min(B2/B1, B1/B2) per seed",
        "historical_results_read_only": True,
        "stages": stages,
    }


def smoke_test() -> None:
    seed_everything(1)
    k1_env = K1ForkEnv(seed=1, cinns_path=str(RL_PINN_ROOT), device=torch.device("cpu"))
    k2_env = MixtureForkEnv(seed=1, cinns_path=str(RL_PINN_ROOT), device=torch.device("cpu"))
    assert len(k1_env.nets) == len(k2_env.nets) == 6
    for net in k1_env.nets:
        assert isinstance(net, SplitProbeLocalizedMLP)
    for net in k2_env.nets:
        assert isinstance(net, MixtureTwoHotspotMLP)
        assert tuple(net.mu.shape) == (WIDTH, 2)
        assert tuple(net.sigma.shape) == (WIDTH, 2)
        assert torch.allclose(torch.sigmoid(net.rho), torch.full_like(net.rho, 0.5))
        assert torch.all((net.centers >= 0.0) & (net.centers <= 1.0))
    k1_env.reset()
    with tempfile.TemporaryDirectory(prefix="paired_fork_smoke_") as temp_dir:
        fork_path = Path(temp_dir) / "trunk.pt"
        save_checkpoint(k1_env, fork_path, 50_000)
        fork_state = _load_fork_state(k2_env, fork_path, mixture=True, seed=1)
    gate_deviation = _fork_gate_deviation(fork_state["nets"], k2_env)
    assert gate_deviation < 0.02
    assert all(
        torch.equal(k1_net.fc_in.weight, k2_net.fc_in.weight)
        for k1_net, k2_net in zip(k1_env.nets, k2_env.nets)
    )
    print(json.dumps({
        "status": "smoke_ok",
        "trainable_parameters_k1": count_parameters(k1_env),
        "trainable_parameters_k2": count_parameters(k2_env),
        "post_warmup_max_gate_deviation_after_fork": gate_deviation,
        "dense_weights_copied_exactly": True,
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
        "experiment": "paired K1 trunk fork into K1 null controls and function-preserving K2 mixture",
        "trunk_epochs": list(TRUNK_MILESTONES),
        "branch_epochs": list(BRANCH_MILESTONES),
        "branches": {
            "B1_K1_continued": "single Gaussian continued from the shared 50k trunk",
            "B2_K1_null_repeat": "identical K1 continuation from the same checkpoint and RNG state",
            "B3_mixture_k2": "two independently trainable Gaussian components mixed by a per-neuron sigmoid weight",
        },
        "K2_gate": "pi_i*G(u;c_i1,s_i1)+(1-pi_i)*G(u;c_i2,s_i2), pi_i=sigmoid(rho_i)",
        "K2_initialization": "pi=0.5, widths copied from K1, centers c +/- 0.05*sigma; offsets shrink at domain edges to keep centers in [0,1]",
        "K1_split_probe": "one neuron at a time, equal-weight symmetric centers c +/- 0.5*sigma; record change in fixed-batch unweighted residual objective",
        "center_bounds": "sigmoid mapped into [0,1]; widths use the original K1 band [0.05,0.75]",
        "optimizer_at_fork": "Adam state cleared identically in all three branches; Adam lr=1e-4 and betas=(0.9,0.999)",
        "other_changes": "none; original inputs, dense layers, equations, losses, and optimizer schedule",
        "device": "cpu",
        "threads_per_worker": 1,
        "seeds": list(args.seeds),
        "workers": int(args.workers),
        "historical_baseline_reference": str(RL_PINN_ROOT / "logs/results/baseline/summary.json"),
        "historical_single_localization_reference": str(RL_PINN_ROOT / "logs/results/localisation/summary.json"),
        "historical_references_read_only": True,
        "source": str(HERE),
    }
    write_json(output_root / "config.json", config)
    results, failures = [], []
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
        "comparison": comparison,
    }
    write_json(output_root / "summary.json", payload)
    write_json(output_root / "comparison.json", comparison)
    print(json.dumps({"status": payload["status"], "comparison": comparison}, indent=2), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
