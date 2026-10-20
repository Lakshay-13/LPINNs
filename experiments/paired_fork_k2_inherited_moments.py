#!/usr/bin/env python3
"""Continue shared 50k RL-PINN trunks into K1, tied-split, and free-split arms.

The K2 arms preserve the learned K1 center/width parameterization and Adam
history. A tiny equal-weight Gaussian mixture initializes the split, then B3
can learn independent centers, widths, and mixture weights.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import shutil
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

import paired_fork_k2_rlpinn as previous  # noqa: E402
from minimal_k2_gaussian_rlpinn import (  # noqa: E402
    BASE_LR,
    INITIAL_SIGMA,
    RL_PINN_ROOT,
    SEEDS,
    SIGMA_MAX,
    SIGMA_MIN,
    WIDTH,
    _read_baseline_rows,
    _read_single_localization_rows,
    _reference_stats,
    build_solver,
    count_parameters,
    write_json,
)
from env_wrapper import LocalizedMLP, TorchHoloEnv  # noqa: E402

DEFAULT_SOURCE = HERE.parents[1] / "repro_runs" / "paired_fork_k2_rlpinn_20261004"
DEFAULT_OUT = HERE.parents[1] / "repro_runs" / "paired_fork_k2_inherited_moments_20261005"
BRANCH_MILESTONES = (60_000, 70_000, 80_000, 90_000, 100_000)
START_EPSILON_RATIO = 0.01
MAX_ACCEPTANCE_RETRIES = 12


def _same_device_copy(value: Any) -> Any:
    return value.detach().clone() if torch.is_tensor(value) else copy.deepcopy(value)


class TiedSplitLocalizedMLP(LocalizedMLP):
    """B2*: two nearby copies tied to one K1 center/width, equal weights."""

    def __init__(self, *, directions: np.ndarray, epsilon_ratio: float, **kwargs: Any):
        super().__init__(**kwargs)
        self.register_buffer("directions", torch.as_tensor(directions, dtype=self.mu.dtype).reshape(-1))
        self.register_buffer("offset", torch.zeros_like(self.mu))
        self.epsilon_ratio = float(epsilon_ratio)

    def initialize_from_k1(self, centers: torch.Tensor, widths: torch.Tensor) -> None:
        centers = centers.to(device=self.mu.device, dtype=self.mu.dtype).reshape(-1)
        widths = widths.to(device=self.sigma.device, dtype=self.sigma.dtype).reshape(-1)
        effective_width = widths.abs().clamp(self.sigma_min, self.sigma_max)
        with torch.no_grad():
            self.mu.copy_(centers)
            self.sigma.copy_(widths)
            self.offset.copy_(self.directions * (self.epsilon_ratio * effective_width))

    def _gate(self, coordinate: torch.Tensor) -> torch.Tensor:
        sigma = self.sigma.abs().clamp(self.sigma_min, self.sigma_max).view(1, -1)
        center = self.mu.view(1, -1)
        left = torch.exp(-0.5 * ((coordinate - (center - self.offset.view(1, -1))) / sigma).square())
        right = torch.exp(-0.5 * ((coordinate - (center + self.offset.view(1, -1))) / sigma).square())
        return 0.5 * (left + right)


class FreeSplitLocalizedMLP(LocalizedMLP):
    """B3: two independently learned centers/widths and a learned mixture."""

    def __init__(self, *, directions: np.ndarray, epsilon_ratio: float, **kwargs: Any):
        super().__init__(**kwargs)
        base_centers = self.mu.detach().clone()
        base_widths = self.sigma.detach().clone()
        width = base_centers.numel()
        self.mu = nn.Parameter(torch.zeros((width, 2), dtype=base_centers.dtype))
        self.sigma = nn.Parameter(torch.empty((width, 2), dtype=base_widths.dtype))
        self.rho = nn.Parameter(torch.zeros(width, dtype=base_centers.dtype))
        self.register_buffer("directions", torch.as_tensor(directions, dtype=base_centers.dtype).reshape(width))
        self.epsilon_ratio = float(epsilon_ratio)
        self._initialize_from_k1(base_centers, base_widths)

    def _initialize_from_k1(self, centers: torch.Tensor, widths: torch.Tensor) -> None:
        centers = centers.to(device=self.mu.device, dtype=self.mu.dtype).reshape(-1)
        widths = widths.to(device=self.sigma.device, dtype=self.sigma.dtype).reshape(-1)
        effective_width = widths.abs().clamp(self.sigma_min, self.sigma_max)
        offset = self.epsilon_ratio * effective_width * self.directions
        with torch.no_grad():
            self.mu.copy_(torch.stack((centers - offset, centers + offset), dim=1))
            self.sigma.copy_(widths[:, None].expand(-1, 2))
            self.rho.zero_()

    def initialize_from_k1(self, centers: torch.Tensor, widths: torch.Tensor) -> None:
        self._initialize_from_k1(centers, widths)

    @property
    def centers(self) -> torch.Tensor:
        return self.mu

    def _gate(self, coordinate: torch.Tensor) -> torch.Tensor:
        sigma = self.sigma.abs().clamp(self.sigma_min, self.sigma_max).view(1, -1, 2)
        centers = self.centers.view(1, -1, 2)
        z = (coordinate.unsqueeze(-1) - centers) / sigma
        bumps = torch.exp(-0.5 * z.square())
        pi = torch.sigmoid(self.rho).view(1, -1)
        return pi * bumps[..., 0] + (1.0 - pi) * bumps[..., 1]


class SplitBranchEnv(TorchHoloEnv):
    def __init__(self, *, seed: int, arm: str, directions: np.ndarray, epsilon_ratio: float, device: torch.device):
        self.seed = int(seed)
        self.arm = arm
        self.directions = np.asarray(directions, dtype=np.float32)
        self.epsilon_ratio = float(epsilon_ratio)
        super().__init__(
            cinns_path=str(RL_PINN_ROOT),
            device=device,
            localization_target="pinn",
            localization_kernel="gaussian",
        )

    def _setup_pde(self) -> None:
        TorchHoloEnv._setup_pde(self)
        original_nets = self.nets
        rng_state = torch.random.get_rng_state()
        split_nets = []
        for index, original in enumerate(original_nets):
            common = dict(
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
            )
            if self.arm == "B2_tied_split":
                net = TiedSplitLocalizedMLP(
                    directions=self.directions[index], epsilon_ratio=self.epsilon_ratio, **common
                ).to(self.device).float()
            else:
                net = FreeSplitLocalizedMLP(
                    directions=self.directions[index], epsilon_ratio=self.epsilon_ratio, **common
                ).to(self.device).float()
            net.fc_in.load_state_dict(original.fc_in.state_dict())
            net.hidden_layers.load_state_dict(original.hidden_layers.state_dict())
            net.fc_out.load_state_dict(original.fc_out.state_dict())
            split_nets.append(net)
        torch.random.set_rng_state(rng_state)
        self.nets = split_nets
        params = list(self.V.parameters())
        for net in self.nets:
            params.extend(net.parameters())
        self.optimizer = torch.optim.Adam(params, lr=BASE_LR, foreach=False)
        build_solver(self)


def _directions(seed: int) -> np.ndarray:
    # Local RNG: does not shift the trunk or optimizer's saved random stream.
    return np.random.default_rng(seed + 88319).choice(np.asarray([-1.0, 1.0]), size=(6, WIDTH))


def _named_parameters(env: TorchHoloEnv) -> dict[str, nn.Parameter]:
    named = {}
    for field_index, net in enumerate(env.nets):
        for name, parameter in net.named_parameters():
            named[f"nets.{field_index}.{name}"] = parameter
    for name, parameter in env.V.named_parameters():
        named[f"V.{name}"] = parameter
    return named


def _copy_group_hyperparameters(source: TorchHoloEnv, target: TorchHoloEnv) -> None:
    if len(source.optimizer.param_groups) != len(target.optimizer.param_groups):
        raise ValueError("optimizer parameter-group count changed across fork")
    for source_group, target_group in zip(source.optimizer.param_groups, target.optimizer.param_groups):
        for key, value in source_group.items():
            if key != "params":
                target_group[key] = copy.deepcopy(value)


def _inherit_optimizer_moments(source: TorchHoloEnv, target: TorchHoloEnv) -> None:
    """Copy Adam moments by parameter name; broadcast K1 gate moments to B3 copies."""
    _copy_group_hyperparameters(source, target)
    source_params = _named_parameters(source)
    target_params = _named_parameters(target)
    for name, target_parameter in target_params.items():
        parent_parameter = source_params.get(name)
        if parent_parameter is None:
            # rho has zero moments at the fork; Adam initializes its state on update.
            continue
        parent_state = source.optimizer.state.get(parent_parameter)
        if not parent_state:
            continue
        state_copy: dict[str, Any] = {}
        for key, value in parent_state.items():
            if not torch.is_tensor(value) or value.numel() == 1:
                state_copy[key] = _same_device_copy(value)
            elif value.shape == target_parameter.shape:
                state_copy[key] = value.detach().clone()
            elif value.shape == parent_parameter.shape and target_parameter.ndim == parent_parameter.ndim + 1:
                state_copy[key] = value.unsqueeze(-1).expand_as(target_parameter).detach().clone()
            else:
                raise ValueError(
                    f"cannot map optimizer state for {name}: {tuple(value.shape)} -> {tuple(target_parameter.shape)}"
                )
        target.optimizer.state[target_parameter] = state_copy


def _load_trunk_state(env: TorchHoloEnv, checkpoint: dict[str, Any], *, restore_rng: bool) -> None:
    for net, net_state in zip(env.nets, checkpoint["nets"]):
        net.load_state_dict(net_state)
    env.V.load_state_dict(checkpoint["potential"])
    env.optimizer.load_state_dict(checkpoint["optimizer"])
    env.best_full_state = copy.deepcopy(checkpoint.get("best_state"))
    env.s_v = np.asarray(checkpoint.get("s_v", np.ones(7)), dtype=np.float32).copy()
    env.optim_state["cnt"] = 0
    if restore_rng and checkpoint.get("rng_state") is not None:
        previous.restore_rng_state(checkpoint["rng_state"])


def _initialize_split_from_parent(
    source_env: TorchHoloEnv,
    target_env: SplitBranchEnv,
    checkpoint: dict[str, Any],
    epsilon_ratio: float,
) -> None:
    for parent_net, target_net in zip(source_env.nets, target_env.nets):
        target_net.fc_in.load_state_dict(parent_net.fc_in.state_dict())
        target_net.hidden_layers.load_state_dict(parent_net.hidden_layers.state_dict())
        target_net.fc_out.load_state_dict(parent_net.fc_out.state_dict())
        target_net.epsilon_ratio = float(epsilon_ratio)
        target_net.initialize_from_k1(parent_net.mu.detach(), parent_net.sigma.detach())
    target_env.V.load_state_dict(source_env.V.state_dict())
    target_env.s_v = np.asarray(source_env.s_v, dtype=np.float32).copy()
    _inherit_optimizer_moments(source_env, target_env)
    target_env.best_full_state = None
    target_env.best_full_loss = None
    target_env.optim_state["cnt"] = 0


def _component_values(net: nn.Module) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(net, TiedSplitLocalizedMLP):
        centers = torch.stack((net.mu - net.offset, net.mu + net.offset), dim=1)
        widths = net.sigma.abs().clamp(net.sigma_min, net.sigma_max)[:, None].expand(-1, 2)
        pi = torch.full_like(net.mu, 0.5)
    elif isinstance(net, FreeSplitLocalizedMLP):
        centers = net.centers
        widths = net.sigma.abs().clamp(net.sigma_min, net.sigma_max)
        pi = torch.sigmoid(net.rho)
    else:
        raise TypeError(type(net))
    return centers.detach().cpu().numpy(), widths.detach().cpu().numpy(), pi.detach().cpu().numpy()


def _inside_domain_mass(centers: np.ndarray, widths: np.ndarray, pi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    root_two = math.sqrt(2.0)
    erf = np.vectorize(math.erf, otypes=[np.float64])
    z1 = (1.0 - centers) / (root_two * widths)
    z0 = (0.0 - centers) / (root_two * widths)
    component_mass = 0.5 * (erf(z1) - erf(z0))
    neuron_mass = pi * component_mass[:, 0] + (1.0 - pi) * component_mass[:, 1]
    return component_mass, neuron_mass


def _metrics(env: TorchHoloEnv, epoch: int, started: float) -> dict[str, Any]:
    rng_state = previous.capture_rng_state()
    try:
        train_mse = previous._residual_mse(env, training=True)
    finally:
        previous.restore_rng_state(rng_state)
    current_val = float(env._compute_unweighted_loss(best=False))
    best_val = float(env._compute_unweighted_loss(best=True))
    phi, potential, theory = env.get_potential_curve(best=False)
    _, best_potential, _ = env.get_potential_curve(best=True)
    centers_by_field, widths_by_field, pi_by_field, d_by_field = [], [], [], []
    outside_components, inside_components, inside_neurons = [], [], []
    all_d, all_pi = [], []
    for net in env.nets:
        if isinstance(net, (TiedSplitLocalizedMLP, FreeSplitLocalizedMLP)):
            centers, widths, pi = _component_values(net)
            d = np.abs(centers[:, 0] - centers[:, 1]) / np.maximum(widths.mean(axis=1), 1e-12)
            component_mass, neuron_mass = _inside_domain_mass(centers, widths, pi)
            centers_by_field.append(centers.tolist())
            widths_by_field.append(widths.tolist())
            pi_by_field.append(pi.tolist())
            d_by_field.append(d.tolist())
            all_d.extend(d.tolist())
            all_pi.extend(pi.tolist())
            outside_components.extend((centers < 0.0).reshape(-1).tolist())
            outside_components.extend((centers > 1.0).reshape(-1).tolist())
            inside_components.extend(component_mass.reshape(-1).tolist())
            inside_neurons.extend(neuron_mass.tolist())
    metrics: dict[str, Any] = {
        "optimizer_epoch": int(epoch),
        "elapsed_sec": float(time.time() - started),
        "training_unweighted_residual_mse_on_train_generator": train_mse,
        "validation_unweighted_residual_mse_on_fixed_validation_generator": current_val,
        "validation_best_unweighted_residual_mse": best_val,
        "potential_current_rmse_100pt_0_to_1p8": float(np.sqrt(np.mean((potential - theory) ** 2))),
        "potential_best_rmse_100pt_0_to_1p8": float(np.sqrt(np.mean((best_potential - theory) ** 2))),
        "potential_grid": np.asarray(phi).tolist(),
    }
    if all_d:
        d_values = np.asarray(all_d, dtype=np.float64)
        pi_values = np.asarray(all_pi, dtype=np.float64)
        metrics.update({
            "normalized_center_separation_by_field_neuron": d_by_field,
            "normalized_center_separation_median": float(np.median(d_values)),
            "fraction_neurons_separation_ge_2": float(np.mean(d_values >= 2.0)),
            "fraction_neurons_separation_lt_1": float(np.mean(d_values < 1.0)),
            "mixing_pi_by_field_neuron": pi_by_field,
            "mixing_pi_median": float(np.median(pi_values)),
            "fraction_pi_outside_0p1_to_0p9": float(np.mean((pi_values < 0.1) | (pi_values > 0.9))),
            "hotspot_centers_by_field_neuron": centers_by_field,
            "hotspot_widths_by_field_neuron": widths_by_field,
            "component_fraction_peaking_outside_domain": float(np.mean(outside_components)),
            "component_gaussian_mass_inside_domain_mean": float(np.mean(inside_components)),
            "component_gaussian_mass_inside_domain_median": float(np.median(inside_components)),
            "mixture_gate_mass_inside_domain_mean": float(np.mean(inside_neurons)),
        })
    return metrics


def _max_gate_difference(parent_states: list[dict[str, torch.Tensor]], env: TorchHoloEnv) -> float:
    x = torch.linspace(0.0, 1.0, 1001, device=env.device).reshape(-1, 1)
    errors = []
    for state, net in zip(parent_states, env.nets):
        center = state["mu"].to(env.device).view(1, -1)
        sigma = state["sigma"].to(env.device).abs().clamp(SIGMA_MIN, SIGMA_MAX).view(1, -1)
        base = torch.exp(-0.5 * ((x - center) / sigma).square())
        errors.append(float((base - net._gate(x)).abs().max().detach()))
    return max(errors, default=0.0)


def _make_branch_env(seed: int, arm: str, epsilon_ratio: float) -> TorchHoloEnv:
    if arm == "B1_K1_continued":
        return previous.K1ForkEnv(seed=seed, cinns_path=str(RL_PINN_ROOT), device=torch.device("cpu"))
    return SplitBranchEnv(
        seed=seed,
        arm=arm,
        directions=_directions(seed),
        epsilon_ratio=epsilon_ratio,
        device=torch.device("cpu"),
    )


def _fork_acceptance(
    seed: int,
    source_env: TorchHoloEnv,
    checkpoint: dict[str, Any],
    directions: np.ndarray,
    epsilon_ratio: float,
) -> dict[str, Any]:
    k1_mse = float(source_env._compute_unweighted_loss(best=False))
    arm_results = {}
    for arm in ("B2_tied_split", "B3_free_split"):
        env = SplitBranchEnv(
            seed=seed,
            arm=arm,
            directions=directions,
            epsilon_ratio=epsilon_ratio,
            device=torch.device("cpu"),
        )
        _initialize_split_from_parent(source_env, env, checkpoint, epsilon_ratio)
        env._restore_full_state(env._capture_full_state())
        mse = float(env._compute_unweighted_loss(best=False))
        arm_results[arm] = {
            "validation_mse_at_fork": mse,
            "relative_validation_mse_change": abs(mse - k1_mse) / max(abs(k1_mse), 1e-15),
            "max_abs_gate_difference": _max_gate_difference(checkpoint["nets"], env),
        }
    gate_error = max(value["max_abs_gate_difference"] for value in arm_results.values())
    max_mse_change = max(value["relative_validation_mse_change"] for value in arm_results.values())
    return {
        "seed": seed,
        "epsilon_ratio": epsilon_ratio,
        "K1_validation_mse_at_fork": k1_mse,
        "arms": arm_results,
        "max_abs_gate_difference": gate_error,
        "max_relative_validation_mse_change": max_mse_change,
        "accepted": gate_error <= 1e-4 and max_mse_change <= 0.02,
    }


def _choose_epsilon(
    seed: int,
    source_env: TorchHoloEnv,
    checkpoint: dict[str, Any],
    directions: np.ndarray,
) -> dict[str, Any]:
    epsilon_ratio = START_EPSILON_RATIO
    attempts = []
    for _ in range(MAX_ACCEPTANCE_RETRIES):
        report = _fork_acceptance(seed, source_env, checkpoint, directions, epsilon_ratio)
        attempts.append(report)
        if report["accepted"]:
            report["attempts"] = attempts
            return report
        epsilon_ratio *= 0.5
    return {"seed": seed, "accepted": False, "attempts": attempts}


def _load_branch_checkpoint(env: TorchHoloEnv, path: Path) -> dict[str, Any]:
    state = torch.load(path, map_location=env.device, weights_only=False)
    for net, net_state in zip(env.nets, state["nets"]):
        net.load_state_dict(net_state)
    env.V.load_state_dict(state["potential"])
    env.optimizer.load_state_dict(state["optimizer"])
    env.best_full_state = copy.deepcopy(state.get("best_state"))
    env.s_v = np.asarray(state.get("s_v", np.ones(7)), dtype=np.float32).copy()
    env.optim_state["cnt"] = 0
    if state.get("rng_state") is not None:
        previous.restore_rng_state(state["rng_state"])
    return state


def _initialize_branch(
    env: TorchHoloEnv,
    arm: str,
    trunk_env: TorchHoloEnv,
    trunk_checkpoint: dict[str, Any],
    epsilon_ratio: float,
) -> None:
    if arm == "B1_K1_continued":
        _load_trunk_state(env, trunk_checkpoint, restore_rng=True)
    else:
        _initialize_split_from_parent(trunk_env, env, trunk_checkpoint, epsilon_ratio)
        previous.restore_rng_state(trunk_checkpoint["rng_state"])
    # Start best-state tracking at the shared fork for all arms; retain Adam state.
    env.best_full_state = None
    env.best_full_loss = None
    env.solver.metrics_history.clear()
    env.optim_state["cnt"] = 0


def run_branch(
    seed: int,
    arm: str,
    output_root: Path,
    trunk_env: TorchHoloEnv,
    trunk_checkpoint: dict[str, Any],
    epsilon_ratio: float,
    started: float,
) -> dict[str, Any]:
    arm_dir = output_root / f"seed_{seed}" / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    env = _make_branch_env(seed, arm, epsilon_ratio)
    history: list[dict[str, Any]] = []
    existing = sorted(arm_dir.glob("checkpoint_*.pt"))
    if existing:
        state = _load_branch_checkpoint(env, existing[-1])
        completed = int(state["optimizer_epoch"])
        summary_path = arm_dir / "summary.json"
        if summary_path.is_file():
            history = json.loads(summary_path.read_text(encoding="utf-8")).get("history", [])
        if not any(row.get("optimizer_epoch") == completed for row in history):
            history.append(_metrics(env, completed, started))
        print(f"[seed={seed} {arm}] resumed at {completed}", flush=True)
    else:
        _initialize_branch(env, arm, trunk_env, trunk_checkpoint, epsilon_ratio)
        completed = 50_000
        row = _metrics(env, completed, started)
        history.append(row)
        previous.save_checkpoint(env, arm_dir / "checkpoint_050000.pt", completed)
        write_json(arm_dir / "summary.json", {
            "seed": seed,
            "branch": arm,
            "status": "running",
            "epsilon_ratio": epsilon_ratio if arm != "B1_K1_continued" else None,
            "trainable_parameters": count_parameters(env),
            "history": history,
        })
        print(f"[seed={seed} {arm}] fork validation MSE={row['validation_unweighted_residual_mse_on_fixed_validation_generator']:.6g}", flush=True)
    try:
        for milestone in BRANCH_MILESTONES:
            if milestone <= completed:
                continue
            env._fit_with_full_best_tracking(max_epochs=milestone - completed)
            completed = milestone
            row = _metrics(env, completed, started)
            history.append(row)
            previous.save_checkpoint(env, arm_dir / f"checkpoint_{completed:06d}.pt", completed)
            write_json(arm_dir / "summary.json", {
                "seed": seed,
                "branch": arm,
                "status": "running" if completed < BRANCH_MILESTONES[-1] else "ok",
                "epsilon_ratio": epsilon_ratio if arm != "B1_K1_continued" else None,
                "trainable_parameters": count_parameters(env),
                "history": history,
            })
            write_json(arm_dir / "progress.json", {"completed_epochs": completed, "latest": row})
            extra = ""
            if "normalized_center_separation_median" in row:
                extra = f" D_med={row['normalized_center_separation_median']:.4f} split={row['fraction_neurons_separation_ge_2']:.3f}"
            print(
                f"[seed={seed} {arm}] epoch={completed} "
                f"train_mse={row['training_unweighted_residual_mse_on_train_generator']:.6g} "
                f"val_mse={row['validation_unweighted_residual_mse_on_fixed_validation_generator']:.6g}{extra}",
                flush=True,
            )
        result = {
            "seed": seed,
            "branch": arm,
            "status": "ok",
            "epsilon_ratio": epsilon_ratio if arm != "B1_K1_continued" else None,
            "device": str(env.device),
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
            "branch": arm,
            "status": "failed",
            "completed_epochs": completed,
            "error": repr(exc),
            "traceback": traceback.format_exc(),
        })
        raise


def _load_trunk_state(env: TorchHoloEnv, state: dict[str, Any], *, restore_rng: bool) -> None:
    for net, net_state in zip(env.nets, state["nets"]):
        net.load_state_dict(net_state)
    env.V.load_state_dict(state["potential"])
    env.optimizer.load_state_dict(state["optimizer"])
    env.best_full_state = copy.deepcopy(state.get("best_state"))
    env.s_v = np.asarray(state.get("s_v", np.ones(7)), dtype=np.float32).copy()
    env.optim_state["cnt"] = 0
    if restore_rng and state.get("rng_state") is not None:
        previous.restore_rng_state(state["rng_state"])


def _read_or_prepare_seed(seed: int, source_root: Path, output_root: Path, *, copy_source: bool) -> None:
    source_seed = source_root / f"seed_{seed}"
    target_seed = output_root / f"seed_{seed}"
    if copy_source:
        trunk_src = source_seed / "trunk"
        split_src = source_seed / "split_sensitivity.json"
        if not (trunk_src / "checkpoint_050000.pt").is_file() or not split_src.is_file():
            raise FileNotFoundError(f"source K1 50k trunk/split diagnostic missing for seed {seed}")
        shutil.copytree(trunk_src, target_seed / "trunk")
        shutil.copy2(split_src, target_seed / split_src.name)


def run_seed(seed: int, output_root: Path) -> dict[str, Any]:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    started = time.time()
    seed_dir = output_root / f"seed_{seed}"
    trunk_path = seed_dir / "trunk" / "checkpoint_050000.pt"
    trunk_checkpoint = torch.load(trunk_path, map_location="cpu", weights_only=False)
    trunk_env = previous.K1ForkEnv(seed=seed, cinns_path=str(RL_PINN_ROOT), device=torch.device("cpu"))
    _load_trunk_state(trunk_env, trunk_checkpoint, restore_rng=True)
    split_path = seed_dir / "split_sensitivity.json"
    split_sensitivity = json.loads(split_path.read_text(encoding="utf-8"))
    directions = _directions(seed)

    acceptance_path = seed_dir / "fork_acceptance.json"
    if acceptance_path.is_file():
        acceptance = json.loads(acceptance_path.read_text(encoding="utf-8"))
    else:
        acceptance = _choose_epsilon(seed, trunk_env, trunk_checkpoint, directions)
        write_json(acceptance_path, acceptance)
    if not acceptance.get("accepted"):
        raise RuntimeError(f"K2 gate/MSE fork acceptance failed for seed {seed} after epsilon halvings")
    epsilon_ratio = float(acceptance["epsilon_ratio"])
    branches = []
    for arm in ("B1_K1_continued", "B2_tied_split", "B3_free_split"):
        branches.append(run_branch(
            seed,
            arm,
            output_root,
            trunk_env,
            trunk_checkpoint,
            epsilon_ratio,
            started,
        ))
    result = {
        "seed": seed,
        "status": "ok",
        "device": "cpu",
        "elapsed_sec": time.time() - started,
        "fork_acceptance": acceptance,
        "split_sensitivity": split_sensitivity,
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


def _history_at(branch: dict[str, Any], epoch: int) -> dict[str, Any] | None:
    return next((row for row in branch.get("history", []) if row.get("optimizer_epoch") == epoch), None)


def build_comparison(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_seed = {int(row["seed"]): row for row in results}
    stage: dict[str, Any] = {}
    for epoch in (50_000, 100_000):
        baseline = _read_baseline_rows(epoch)
        historical_k1 = _read_single_localization_rows(epoch)
        k1_by_seed = {int(row["seed"]): row for row in historical_k1}
        if epoch == 50_000:
            common = []
            for seed in sorted(by_seed):
                trunk = json.loads((Path(by_seed[seed]["output_dir"]) / "trunk/summary.json").read_text()) if by_seed[seed].get("output_dir") else None
                if trunk:
                    common.append(trunk["history"][-1]["validation_unweighted_residual_mse_on_fixed_validation_generator"])
            stage[str(epoch)] = {
                "baseline_no_localization": _reference_stats(baseline) if baseline else None,
                "historical_single_pinn_gaussian": _reference_stats(historical_k1) if historical_k1 else None,
                "shared_trunk_validation_mse": statistics.median(common) if common else None,
            }
            continue
        paired = []
        for seed, result in sorted(by_seed.items()):
            arms = {branch["branch"]: branch for branch in result["branches"]}
            b1 = _history_at(arms["B1_K1_continued"], epoch)
            b2 = _history_at(arms["B2_tied_split"], epoch)
            b3 = _history_at(arms["B3_free_split"], epoch)
            if not (b1 and b2 and b3):
                continue
            m1 = float(b1["validation_unweighted_residual_mse_on_fixed_validation_generator"])
            m2 = float(b2["validation_unweighted_residual_mse_on_fixed_validation_generator"])
            m3 = float(b3["validation_unweighted_residual_mse_on_fixed_validation_generator"])
            historical = k1_by_seed.get(seed)
            split_rows = result["split_sensitivity"].get("rows", [])
            negative = {
                (row["field_index"], row["neuron_index"])
                for row in split_rows if row["split_is_locally_helpful"]
            }
            split_ids = {
                (field, neuron)
                for field, per_field in enumerate(b3["normalized_center_separation_by_field_neuron"])
                for neuron, distance in enumerate(per_field)
                if distance >= 2.0
            }
            paired.append({
                "seed": seed,
                "B1_K1_mse": m1,
                "B2_tied_split_mse": m2,
                "B3_free_split_mse": m3,
                "B2_over_B1": m2 / max(m1, 1e-15),
                "B3_over_B1": m3 / max(m1, 1e-15),
                "B3_over_B2": m3 / max(m2, 1e-15),
                "B3_split_fraction_D_ge_2": b3["fraction_neurons_separation_ge_2"],
                "B3_merged_fraction_D_lt_1": b3["fraction_neurons_separation_lt_1"],
                "B3_median_D": b3["normalized_center_separation_median"],
                "B3_median_pi": b3["mixing_pi_median"],
                "fraction_split_neurons_flagged_by_test": (
                    len(split_ids & negative) / len(split_ids) if split_ids else None
                ),
                "B3_component_fraction_outside_domain": b3["component_fraction_peaking_outside_domain"],
                "B3_component_gaussian_mass_inside_domain_mean": b3["component_gaussian_mass_inside_domain_mean"],
                "B3_gate_mass_inside_domain_mean": b3["mixture_gate_mass_inside_domain_mean"],
                "historical_single_gaussian_mse": float(historical["current_unweighted"]) if historical else None,
                "B1_over_historical_single_ratio": m1 / max(float(historical["current_unweighted"]), 1e-15) if historical else None,
                "fork_acceptance_gate_error": result["fork_acceptance"]["max_abs_gate_difference"],
                "fork_acceptance_mse_change": result["fork_acceptance"]["max_relative_validation_mse_change"],
            })
        ratios_b1 = [row["B2_over_B1"] for row in paired]
        ratio_b3_b1 = [row["B3_over_B1"] for row in paired]
        ratio_b3_b2 = [row["B3_over_B2"] for row in paired]
        split = [row["B3_split_fraction_D_ge_2"] for row in paired]
        stage[str(epoch)] = {
            "n": len(paired),
            "baseline_no_localization": _reference_stats(baseline) if baseline else None,
            "historical_single_pinn_gaussian": _reference_stats(historical_k1) if historical_k1 else None,
            "median_B2_over_B1": statistics.median(ratios_b1) if ratios_b1 else None,
            "median_B3_over_B1": statistics.median(ratio_b3_b1) if ratio_b3_b1 else None,
            "median_B3_over_B2": statistics.median(ratio_b3_b2) if ratio_b3_b2 else None,
            "two_hotspot_acceptance_all_three": bool(paired)
            and sum(row["B3_over_B2"] <= 0.95 and row["B3_over_B1"] <= 0.95 for row in paired) >= math.ceil(2 * len(paired) / 3)
            and statistics.median(split) >= 0.1,
            "tied_split_control_within_20pct_all": bool(paired) and all(abs(row["B2_over_B1"] - 1.0) <= 0.2 for row in paired),
            "paired_by_seed": paired,
        }
    return {
        "project": "MTP/LPINNs",
        "status": "ok" if all(result["status"] == "ok" for result in results) else "partial",
        "design": "shared K1 trunk to 50k; B1 K1 continuation, B2 tied tiny split, B3 free two-component mixture to 100k",
        "optimizer": "B1 retains K1 Adam; B2/B3 inherit K1 moments for parent parameters; B3 rho starts with zero moments",
        "historical_results_read_only": True,
        "stages": stage,
    }


def _copy_reusable_source(source_root: Path, output_root: Path, seeds: list[int]) -> None:
    for seed in seeds:
        source_seed = source_root / f"seed_{seed}"
        target_seed = output_root / f"seed_{seed}"
        trunk = source_seed / "trunk"
        split = source_seed / "split_sensitivity.json"
        if not (trunk / "checkpoint_050000.pt").is_file() or not split.is_file():
            raise FileNotFoundError(f"missing reusable 50k trunk or split test for seed {seed}: {source_seed}")
        shutil.copytree(trunk, target_seed / "trunk")
        shutil.copy2(split, target_seed / split.name)


def smoke_test() -> None:
    torch.set_num_threads(1)
    seed = 1
    rng = np.random.default_rng(seed + 88319)
    directions = rng.choice(np.asarray([-1.0, 1.0]), size=(6, WIDTH))
    seed_everything(seed)
    k1 = previous.K1ForkEnv(seed=seed, cinns_path=str(RL_PINN_ROOT), device=torch.device("cpu"))
    k1.reset()
    tied = SplitBranchEnv(seed=seed, arm="B2_tied_split", directions=directions, epsilon_ratio=0.01, device=torch.device("cpu"))
    free = SplitBranchEnv(seed=seed, arm="B3_free_split", directions=directions, epsilon_ratio=0.01, device=torch.device("cpu"))
    state = {
        "nets": [{key: value.detach().cpu().clone() for key, value in net.state_dict().items()} for net in k1.nets],
        "potential": {key: value.detach().cpu().clone() for key, value in k1.V.state_dict().items()},
        "optimizer": copy.deepcopy(k1.optimizer.state_dict()),
        "best_state": None,
        "s_v": np.asarray(k1.s_v, dtype=np.float32).copy(),
    }
    _initialize_split_from_parent(k1, tied, state, 0.01)
    _initialize_split_from_parent(k1, free, state, 0.01)
    error_tied = _max_gate_difference(state["nets"], tied)
    error_free = _max_gate_difference(state["nets"], free)
    assert error_tied <= 1e-4 and error_free <= 1e-4
    # Confirm parent Adam moments reached tied/split gate parameters.
    source_named, tied_named, free_named = _named_parameters(k1), _named_parameters(tied), _named_parameters(free)
    assert k1.optimizer.state[source_named["nets.0.mu"]]
    assert tied.optimizer.state[tied_named["nets.0.mu"]]
    assert free.optimizer.state[free_named["nets.0.mu"]]["exp_avg"].shape == (WIDTH, 2)
    assert "nets.0.rho" not in free_named or free_named["nets.0.rho"] not in free.optimizer.state
    print(json.dumps({
        "status": "smoke_ok",
        "tied_gate_max_abs_error": error_tied,
        "free_gate_max_abs_error": error_free,
        "parent_adam_moments_inherited": True,
        "new_rho_moments_zero": True,
    }), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.smoke_test:
        smoke_test()
        return 0
    output_root = args.output_root.resolve()
    source_root = args.source_root.resolve()
    if output_root.exists() and any(output_root.iterdir()):
        if not args.resume:
            raise FileExistsError(f"refusing to overwrite non-empty output directory: {output_root}")
        config_path = output_root / "config.json"
        if not config_path.is_file():
            raise ValueError("--resume requires an existing config.json in the output directory")
        prior_config = json.loads(config_path.read_text(encoding="utf-8"))
        if prior_config.get("source_root") != str(source_root) or prior_config.get("seeds") != list(args.seeds):
            raise ValueError("resume config does not match source root and seeds")
    else:
        output_root.mkdir(parents=True, exist_ok=True)
        _copy_reusable_source(source_root, output_root, list(args.seeds))
    if not (RL_PINN_ROOT / "Data/Curve_sofT_case3of5.csv").is_file():
        raise FileNotFoundError(f"RL-PINN data not found under {RL_PINN_ROOT}")
    config = {
        "project": "MTP/LPINNs",
        "experiment": "paired K1 continuation against tied tiny split and free K2 mixture",
        "source_root": str(source_root),
        "source_trunks_are_copied_read_only": True,
        "trunk_checkpoint_epoch": 50_000,
        "branch_milestones": list(BRANCH_MILESTONES),
        "branches": {
            "B1_K1_continued": "K1 with its 50k Adam state untouched",
            "B2_tied_split": "two equal Gaussian copies, shared free center and width, fixed offset, no learnable mixture weight",
            "B3_free_split": "two independent centers and widths plus learned per-neuron sigmoid mixture weight",
        },
        "gate": "pi*G(c1,s1)+(1-pi)*G(c2,s2)",
        "initialization": "c1,c2=c +/- 0.01*sigma*v; pi=0.5; centers unbounded exactly as K1; epsilon halves until gate max error <=1e-4 and fork validation MSE change <=2%",
        "optimizer": "K1 Adam state retained for B1 and inherited by all K1-parent parameters in B2/B3; new B3 rho has zero moments; schedule unchanged",
        "split_test": "reuse per-neuron symmetric +/-0.5*sigma train-objective sensitivity from the shared 50k K1 trunk",
        "off_domain_reporting": "component peak fraction outside [0,1] and Gaussian mass inside [0,1]",
        "other_changes": "none; original inputs, dense layers, holographic equations, residual losses, and optimizer schedule",
        "device": "cpu",
        "threads_per_worker": 1,
        "seeds": list(args.seeds),
        "workers": int(args.workers),
        "historical_baseline_reference": str(RL_PINN_ROOT / "logs/results/baseline/summary.json"),
        "historical_single_localization_reference": str(RL_PINN_ROOT / "logs/results/localisation/summary.json"),
        "historical_results_read_only": True,
        "source": str(HERE),
    }
    write_json(output_root / "config.json", config)
    results, failures = [], []
    with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as executor:
        futures = {executor.submit(run_seed_with_retry, seed, output_root): seed for seed in args.seeds}
        for future in as_completed(futures):
            seed = futures[future]
            try:
                result = future.result()
                result["output_dir"] = str(output_root / f"seed_{seed}")
                results.append(result)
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
