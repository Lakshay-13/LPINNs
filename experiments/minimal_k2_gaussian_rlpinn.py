#!/usr/bin/env python3
"""Test a two-Gaussian localization gate on the original RL-PINN system.

The only model change from the existing one-hotspot PINN localizer is that
each first-layer neuron has two learned Gaussian centers and widths, combined
by a smooth union gate. The ODE, field MLPs, global potential, losses, and
optimizer schedule come from the existing RL-PINN environment.
"""

from __future__ import annotations

import argparse
import copy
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
from torch.nn import functional as F


HERE = Path(__file__).resolve()
MTP_ROOT = HERE.parents[2]
RL_PINN_ROOT = MTP_ROOT / "rl-pinn"
sys.path.insert(0, str(RL_PINN_ROOT))

from env_wrapper import LocalizedMLP, SolverWithAdditionalLoss, TorchHoloEnv  # noqa: E402

DEFAULT_OUT = HERE.parents[1] / "repro_runs" / "minimal_k2_gaussian_rlpinn_20261004"
BOUNDED_K2_OUT = HERE.parents[1] / "repro_runs" / "bounded_k2_gaussian_rlpinn_20261005"
BASELINE_SUMMARY = RL_PINN_ROOT / "logs/results/baseline/summary.json"
LOCALISATION_SUMMARY = RL_PINN_ROOT / "logs/results/localisation/summary.json"
SEEDS = (1, 2, 3)
TOTAL_EPOCHS = 300_000
MILESTONES = tuple(range(10_000, TOTAL_EPOCHS + 1, 10_000))
BASE_LR = 1e-4
WARMUP_EPOCHS = 50
WIDTH = 16
# A Gaussian's displayed core span is center +/- sigma, so 2*sigma is its
# total 1-sigma width. Keep that total span in [5%, 30%] of the domain and
# initialize at 15%; the exact width remains trainable.
INITIAL_SIGMA = 0.075
SIGMA_MIN = 0.025
SIGMA_MAX = 0.15
K1_INITIAL_SIGMA = 0.25
K1_SIGMA_MIN = 0.05
K1_SIGMA_MAX = 0.75


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def save_checkpoint(env: TorchHoloEnv, path: Path, epoch: int) -> None:
    """Atomically persist enough state to resume at the next milestone."""
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "optimizer_epoch": int(epoch),
        "nets": [{key: value.detach().cpu().clone() for key, value in net.state_dict().items()} for net in env.nets],
        "potential": {key: value.detach().cpu().clone() for key, value in env.V.state_dict().items()},
        "optimizer": copy.deepcopy(env.optimizer.state_dict()),
        "best_state": copy.deepcopy(env.best_full_state),
        "s_v": np.asarray(env.s_v, dtype=np.float32).copy(),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


class TwoHotspotLocalizedMLP(LocalizedMLP):
    """Two learned Gaussian gates with ordered centers and bounded widths."""

    def __init__(self, **kwargs: Any):
        if kwargs.get("kernel", "gaussian") != "gaussian":
            raise ValueError("minimal K=2 comparison supports Gaussian gates only")
        super().__init__(**kwargs)
        domain = self.coord_max - self.coord_min
        if domain <= 0:
            raise ValueError("localization coordinate domain must have positive width")
        width = self.mu.numel()
        # LocalizedMLP initializes one-center parameters. Remove those unused
        # parameters and store unconstrained logits instead; sigmoid transforms
        # keep trained centers and widths inside their prescribed ranges.
        del self.mu
        del self.sigma
        center_fraction = ((torch.arange(width, dtype=torch.float32) + 0.5) / width).view(-1, 1).expand(-1, 2)
        self.center_logits = nn.Parameter(torch.logit(center_fraction))
        width_fraction = (self.initial_sigma - self.sigma_min) / (self.sigma_max - self.sigma_min)
        initial_width_logits = torch.logit(torch.tensor(width_fraction)).expand(width, 2).clone()
        self.width_logits = nn.Parameter(initial_width_logits)

    def reset_localization_parameters(self) -> None:
        width = self.center_logits.shape[0]
        center_fraction = (
            (torch.arange(width, device=self.center_logits.device, dtype=self.center_logits.dtype) + 0.5)
            / width
        ).view(-1, 1).expand(-1, 2)
        width_fraction = (self.initial_sigma - self.sigma_min) / (self.sigma_max - self.sigma_min)
        with torch.no_grad():
            self.center_logits.copy_(torch.logit(center_fraction))
            self.width_logits.fill_(float(torch.logit(torch.tensor(width_fraction))))

    def hotspot_centers(self) -> torch.Tensor:
        midpoint = 0.5 * (self.coord_min + self.coord_max)
        fractions = self.center_logits.sigmoid()
        first = self.coord_min + fractions[:, 0] * (midpoint - self.coord_min)
        second = midpoint + fractions[:, 1] * (self.coord_max - midpoint)
        return torch.stack((first, second), dim=1)

    def hotspot_sigmas(self) -> torch.Tensor:
        return self.sigma_min + self.width_logits.sigmoid() * (self.sigma_max - self.sigma_min)

    def _gate(self, coordinate: torch.Tensor) -> torch.Tensor:
        sigma = self.hotspot_sigmas().view(1, -1, 2)
        mu = self.hotspot_centers().view(1, -1, 2)
        z = (coordinate.unsqueeze(-1) - mu) / sigma
        gates = torch.exp(-0.5 * z.square())
        return 1.0 - (1.0 - gates[..., 0]) * (1.0 - gates[..., 1])


class BoundedGaussianGate(nn.Module):
    """Learnable Gaussian center(s) and widths constrained to domain fractions."""

    MIN_FULL_WIDTH_FRACTION = 0.005

    def __init__(
        self,
        hidden_width: int,
        *,
        coord_min: float,
        coord_max: float,
        hotspot_count: int,
        max_full_width_fraction: float,
        initial_full_width_fraction: float,
        min_separation_fraction: float = 0.30,
        initial_center_separation_fraction: float | None = None,
    ):
        super().__init__()
        if hotspot_count not in {1, 2}:
            raise ValueError("only one- and two-hotspot Gaussian gates are supported")
        if coord_max <= coord_min:
            raise ValueError("coordinate domain must have positive width")
        low, high = 0.05, 0.95
        if hotspot_count == 2 and not 0 <= min_separation_fraction < high - low:
            raise ValueError("two-hotspot minimum separation must fit inside the bounded center range")
        if hotspot_count == 2 and initial_center_separation_fraction is not None:
            if not min_separation_fraction <= initial_center_separation_fraction < high - low:
                raise ValueError("initial center separation must respect the minimum and bounded center range")
        if not self.MIN_FULL_WIDTH_FRACTION < initial_full_width_fraction < max_full_width_fraction:
            raise ValueError("initial Gaussian width must lie between its numerical floor and maximum")

        self.coord_min = float(coord_min)
        self.coord_max = float(coord_max)
        self.hotspot_count = int(hotspot_count)
        self.low_fraction = low
        self.high_fraction = high
        self.min_separation_fraction = float(min_separation_fraction)
        self.initial_center_separation_fraction = (
            None if initial_center_separation_fraction is None
            else float(initial_center_separation_fraction)
        )
        self.max_full_width_fraction = float(max_full_width_fraction)
        self.initial_full_width_fraction = float(initial_full_width_fraction)

        position = (torch.arange(hidden_width, dtype=torch.float32) + 0.5) / hidden_width
        if hotspot_count == 1:
            initial_centers = low + position * (high - low)
            center_logits = torch.logit((initial_centers - low) / (high - low))[:, None]
        else:
            # Optionally use identical physical starting centers across a
            # separated and merge-allowed comparison.  The learned gap remains
            # governed by min_separation_fraction.
            if initial_center_separation_fraction is None:
                movable_span = (high - low - min_separation_fraction) / 2.0
                first = low + position * movable_span
                second = high - (1.0 - position) * movable_span
            else:
                movable_span = high - low - initial_center_separation_fraction
                first = low + position * movable_span
                second = first + initial_center_separation_fraction
            first_logit = torch.logit((first - low) / (high - low - min_separation_fraction))
            remaining = high - first - min_separation_fraction
            second_fraction = (second - first - min_separation_fraction) / remaining
            second_logit = torch.logit(second_fraction)
            center_logits = torch.stack((first_logit, second_logit), dim=1)

        width_fraction = (initial_full_width_fraction - self.MIN_FULL_WIDTH_FRACTION) / (
            max_full_width_fraction - self.MIN_FULL_WIDTH_FRACTION
        )
        shape = (hidden_width,) if hotspot_count == 1 else (hidden_width, 2)
        self.center_logits = nn.Parameter(center_logits.reshape(shape))
        self.width_logits = nn.Parameter(torch.full(shape, float(torch.logit(torch.tensor(width_fraction)))))

    def reset_parameters(self) -> None:
        with torch.no_grad():
            hidden_width = self.center_logits.shape[0]
            replacement = BoundedGaussianGate(
                hidden_width,
                coord_min=self.coord_min,
                coord_max=self.coord_max,
                hotspot_count=self.hotspot_count,
                max_full_width_fraction=self.max_full_width_fraction,
                initial_full_width_fraction=self.initial_full_width_fraction,
                min_separation_fraction=self.min_separation_fraction,
                initial_center_separation_fraction=self.initial_center_separation_fraction,
            )
            self.center_logits.copy_(replacement.center_logits.to(self.center_logits))
            self.width_logits.copy_(replacement.width_logits.to(self.width_logits))

    def hotspot_centers(self) -> torch.Tensor:
        domain = self.coord_max - self.coord_min
        first_logit = self.center_logits[:, 0] if self.hotspot_count == 2 else self.center_logits
        center_span = (
            self.high_fraction - self.low_fraction - self.min_separation_fraction
            if self.hotspot_count == 2 else self.high_fraction - self.low_fraction
        )
        first_fraction = self.low_fraction + first_logit.sigmoid() * center_span
        first = self.coord_min + domain * first_fraction
        if self.hotspot_count == 1:
            return first
        second_room = self.high_fraction - first_fraction - self.min_separation_fraction
        second_fraction = first_fraction + self.min_separation_fraction + self.center_logits[:, 1].sigmoid() * second_room
        second = self.coord_min + domain * second_fraction
        return torch.stack((first, second), dim=1)

    def hotspot_sigmas(self) -> torch.Tensor:
        width = self.MIN_FULL_WIDTH_FRACTION + self.width_logits.sigmoid() * (
            self.max_full_width_fraction - self.MIN_FULL_WIDTH_FRACTION
        )
        return width * (self.coord_max - self.coord_min) / 2.0

    def forward(self, coordinate: torch.Tensor) -> torch.Tensor:
        centers = self.hotspot_centers()
        sigmas = self.hotspot_sigmas()
        if self.hotspot_count == 1:
            z = (coordinate - centers.view(1, -1)) / sigmas.view(1, -1)
            return torch.exp(-0.5 * z.square())
        z = (coordinate.unsqueeze(-1) - centers.unsqueeze(0)) / sigmas.unsqueeze(0)
        gates = torch.exp(-0.5 * z.square())
        return 1.0 - (1.0 - gates[..., 0]) * (1.0 - gates[..., 1])


class BoundedGaussianLocalizedMLP(LocalizedMLP):
    """Original field MLP with bounded, learnable Gaussian hotspot parameters."""

    def __init__(
        self,
        *,
        hotspot_count: int,
        max_full_width_fraction: float,
        initial_full_width_fraction: float,
        min_separation_fraction: float = 0.30,
        initial_center_separation_fraction: float | None = None,
        **kwargs: Any,
    ):
        domain = float(kwargs["coord_max"]) - float(kwargs["coord_min"])
        super().__init__(
            **kwargs,
            sigma_min=domain * BoundedGaussianGate.MIN_FULL_WIDTH_FRACTION / 2.0,
            sigma_max=domain * max_full_width_fraction / 2.0,
            initial_sigma=domain * initial_full_width_fraction / 2.0,
        )
        hidden_width = self.fc_in.out_features
        del self.mu
        del self.sigma
        self.localization_gate = BoundedGaussianGate(
            hidden_width,
            coord_min=self.coord_min,
            coord_max=self.coord_max,
            hotspot_count=hotspot_count,
            max_full_width_fraction=max_full_width_fraction,
            initial_full_width_fraction=initial_full_width_fraction,
            min_separation_fraction=min_separation_fraction,
            initial_center_separation_fraction=initial_center_separation_fraction,
        )

    def reset_localization_parameters(self) -> None:
        self.localization_gate.reset_parameters()

    def hotspot_centers(self) -> torch.Tensor:
        return self.localization_gate.hotspot_centers()

    def hotspot_sigmas(self) -> torch.Tensor:
        return self.localization_gate.hotspot_sigmas()

    def _gate(self, coordinate: torch.Tensor) -> torch.Tensor:
        return self.localization_gate(coordinate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        coordinate = x[..., self.coord_index:self.coord_index + 1].float()
        hidden = self.actv(self.fc_in(x.float())) * self._gate(coordinate)
        for layer in self.hidden_layers:
            hidden = self.actv(layer(hidden))
        return self.fc_out(hidden).float()


class BoundedGaussianVPhi(nn.Module):
    """Original potential MLP with a bounded Gaussian gate after its first layer."""

    def __init__(
        self,
        original: nn.Module,
        *,
        hotspot_count: int,
        max_full_width_fraction: float,
        initial_full_width_fraction: float,
        min_separation_fraction: float = 0.30,
        initial_center_separation_fraction: float | None = None,
    ):
        super().__init__()
        for name in ("fc_in", "hidden_layers", "fc_out", "actv", "coord_index"):
            setattr(self, name, getattr(original, name))
        self.localization_gate = BoundedGaussianGate(
            self.fc_in.out_features,
            coord_min=0.0,
            coord_max=1.8,
            hotspot_count=hotspot_count,
            max_full_width_fraction=max_full_width_fraction,
            initial_full_width_fraction=initial_full_width_fraction,
            min_separation_fraction=min_separation_fraction,
            initial_center_separation_fraction=initial_center_separation_fraction,
        )

    def reset_localization_parameters(self) -> None:
        self.localization_gate.reset_parameters()

    def hotspot_centers(self) -> torch.Tensor:
        return self.localization_gate.hotspot_centers()

    def hotspot_sigmas(self) -> torch.Tensor:
        return self.localization_gate.hotspot_sigmas()

    def gate_probabilities(self, phi: torch.Tensor) -> torch.Tensor:
        return self.localization_gate(phi.float())

    def forward(self, phi: torch.Tensor) -> torch.Tensor:
        hidden = self.actv(self.fc_in(phi.float())) * self.gate_probabilities(phi)
        for layer in self.hidden_layers:
            hidden = self.actv(layer(hidden))
        return self.fc_out(hidden).float()


class BoundedHotspotGaussianEnv(TorchHoloEnv):
    """Matched RL-PINN with a bounded single- or double-Gaussian gate on fields and V."""

    def __init__(
        self,
        *,
        cinns_path: str,
        device: torch.device,
        hotspot_count: int,
        min_separation_fraction: float = 0.30,
        initial_center_separation_fraction: float | None = None,
    ):
        if hotspot_count not in {1, 2}:
            raise ValueError(f"unsupported hotspot count: {hotspot_count}")
        self.hotspot_count = int(hotspot_count)
        self.max_full_width_fraction = 0.40 if hotspot_count == 1 else 0.20
        self.initial_full_width_fraction = 0.20 if hotspot_count == 1 else 0.10
        self.min_separation_fraction = float(min_separation_fraction)
        self.initial_center_separation_fraction = initial_center_separation_fraction
        super().__init__(
            cinns_path=cinns_path,
            device=device,
            localization_target="both",
            localization_kernel="gaussian",
        )

    def _setup_pde(self) -> None:
        TorchHoloEnv._setup_pde(self)
        original_nets, original_v = self.nets, self.V
        rng_state = torch.random.get_rng_state()
        localized_nets = []
        for original in original_nets:
            net = BoundedGaussianLocalizedMLP(
                n_input_units=3,
                hidden_units=(WIDTH, WIDTH),
                n_output_units=1,
                actv=nn.Softplus,
                coord_index=0,
                coord_min=0.0,
                coord_max=1.0,
                kernel="gaussian",
                hotspot_count=self.hotspot_count,
                max_full_width_fraction=self.max_full_width_fraction,
                initial_full_width_fraction=self.initial_full_width_fraction,
                min_separation_fraction=self.min_separation_fraction,
                initial_center_separation_fraction=self.initial_center_separation_fraction,
            ).to(self.device).float()
            net.fc_in.load_state_dict(original.fc_in.state_dict())
            net.hidden_layers.load_state_dict(original.hidden_layers.state_dict())
            net.fc_out.load_state_dict(original.fc_out.state_dict())
            localized_nets.append(net)
        localized_v = BoundedGaussianVPhi(
            original_v,
            hotspot_count=self.hotspot_count,
            max_full_width_fraction=self.max_full_width_fraction,
            initial_full_width_fraction=self.initial_full_width_fraction,
            min_separation_fraction=self.min_separation_fraction,
            initial_center_separation_fraction=self.initial_center_separation_fraction,
        ).to(self.device).float()
        torch.random.set_rng_state(rng_state)
        self.nets = localized_nets
        self.V = localized_v
        params = list(self.V.parameters())
        for net in self.nets:
            params.extend(net.parameters())
        self.optimizer = torch.optim.Adam(params, lr=BASE_LR, foreach=False)
        build_solver(self)


def build_solver(env: TorchHoloEnv) -> None:
    env.solver = SolverWithAdditionalLoss(
        ode_system=env.equations,
        conditions=env.conditions,
        t_min=env.delta,
        t_max=1.0,
        yago_data=env.yago_data,
        optim_state=env.optim_state,
        device=env.device,
        train_generator=env.train_generator,
        valid_generator=env.valid_generator,
        optimizer=env.optimizer,
        nets=env.nets,
        n_batches_valid=0,
        eq_param_index=(),
    )


class MinimalK2Env(TorchHoloEnv):
    """Original PINN model with a selectable single- or two-Gaussian gate."""

    def __init__(self, *, cinns_path: str, device: torch.device, gate_mode: str = "k2"):
        if gate_mode not in {"k1", "k2"}:
            raise ValueError(f"unsupported gate mode: {gate_mode}")
        self.gate_mode = gate_mode
        super().__init__(
            cinns_path=cinns_path,
            device=device,
            localization_target="pinn",
            localization_kernel="gaussian",
        )

    def _setup_pde(self) -> None:
        # Construct the exact original system first, then replace only the six
        # one-Gaussian field gates. Preserve the post-construction RNG state so
        # env.reset() initializes dense weights as it did in the K=1 runner.
        TorchHoloEnv._setup_pde(self)
        original_nets = self.nets
        rng_state = torch.random.get_rng_state()
        localized_nets = []
        for original in original_nets:
            net_class = LocalizedMLP if self.gate_mode == "k1" else TwoHotspotLocalizedMLP
            net = net_class(
                n_input_units=3,
                hidden_units=(WIDTH, WIDTH),
                n_output_units=1,
                actv=nn.Softplus,
                coord_index=0,
                coord_min=0.0,
                coord_max=1.0,
                kernel="gaussian",
                initial_sigma=INITIAL_SIGMA if self.gate_mode == "k2" else K1_INITIAL_SIGMA,
                sigma_min=SIGMA_MIN if self.gate_mode == "k2" else K1_SIGMA_MIN,
                sigma_max=SIGMA_MAX if self.gate_mode == "k2" else K1_SIGMA_MAX,
            ).to(self.device).float()
            net.fc_in.load_state_dict(original.fc_in.state_dict())
            net.hidden_layers.load_state_dict(original.hidden_layers.state_dict())
            net.fc_out.load_state_dict(original.fc_out.state_dict())
            localized_nets.append(net)
        torch.random.set_rng_state(rng_state)
        self.nets = localized_nets
        params = list(self.V.parameters())
        for net in self.nets:
            params.extend(net.parameters())
        self.optimizer = torch.optim.Adam(params, lr=BASE_LR, foreach=False)
        build_solver(self)


def count_parameters(env: TorchHoloEnv) -> int:
    return sum(parameter.numel() for module in (*env.nets, env.V) for parameter in module.parameters())


def evaluate(env: MinimalK2Env, epoch: int, started: float) -> dict[str, Any]:
    current_legacy = float(env._compute_unweighted_loss(best=False))
    best_legacy = float(env._compute_unweighted_loss(best=True))
    phi, current_potential, theory = env.get_potential_curve(best=False)
    _, best_potential, _ = env.get_potential_curve(best=True)
    current_potential_rmse = float(np.sqrt(np.mean((current_potential - theory) ** 2)))
    best_potential_rmse = float(np.sqrt(np.mean((best_potential - theory) ** 2)))
    centers = [
        (net.hotspot_centers() if hasattr(net, "hotspot_centers") else net.mu)
        .detach().cpu().numpy().tolist()
        for net in env.nets
    ]
    widths = [
        (net.hotspot_sigmas() if hasattr(net, "hotspot_sigmas") else net.sigma.abs().clamp(net.sigma_min, net.sigma_max))
        .detach().cpu().numpy().tolist()
        for net in env.nets
    ]
    return {
        "optimizer_epoch": int(epoch),
        "elapsed_sec": float(time.time() - started),
        "legacy_validation_current_unweighted_mse": current_legacy,
        "legacy_validation_best_unweighted_mse": best_legacy,
        "potential_current_rmse_100pt_0_to_1p8": current_potential_rmse,
        "potential_best_rmse_100pt_0_to_1p8": best_potential_rmse,
        "potential_grid": np.asarray(phi).tolist(),
        "hotspot_centers_by_field_neuron": centers,
        "hotspot_widths_by_field_neuron": widths,
    }


def load_checkpoint(env: MinimalK2Env, path: Path) -> int:
    checkpoint = torch.load(path, map_location=env.device, weights_only=False)
    for net, state in zip(env.nets, checkpoint["nets"]):
        net.load_state_dict(state)
    env.V.load_state_dict(checkpoint["potential"])
    env.optimizer.load_state_dict(checkpoint["optimizer"])
    env.best_full_state = checkpoint.get("best_state")
    env.s_v = np.asarray(checkpoint.get("s_v", np.ones(7)), dtype=np.float32).copy()
    return int(checkpoint["optimizer_epoch"])


def run_seed(seed: int, output_root: Path, gate_mode: str = "k2", end_epoch: int = 100_000) -> dict[str, Any]:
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
    env = MinimalK2Env(cinns_path=str(RL_PINN_ROOT), device=device, gate_mode=gate_mode)
    history: list[dict[str, Any]] = []

    existing = sorted(arm_dir.glob("checkpoint_*.pt"))
    if existing:
        completed = load_checkpoint(env, existing[-1])
        summary_path = arm_dir / "summary.json"
        if summary_path.is_file():
            history = json.loads(summary_path.read_text(encoding="utf-8")).get("history", [])
            prior_elapsed = max((float(row.get("elapsed_sec", 0.0)) for row in history), default=0.0)
            started = time.time() - prior_elapsed
        if not any(row.get("optimizer_epoch") == completed for row in history):
            history.append(evaluate(env, completed, started))
        print(f"[seed={seed}] resumed from epoch={completed}", flush=True)
    else:
        env.reset()
        completed = WARMUP_EPOCHS
        warmup = evaluate(env, completed, started)
        history.append(warmup)
        save_checkpoint(env, arm_dir / f"checkpoint_{completed:06d}.pt", completed)
        write_json(arm_dir / "summary.json", {
            "seed": seed,
            "gate_mode": gate_mode,
            "device": str(device),
            "status": "running",
            "trainable_parameters": count_parameters(env),
            "history": history,
        })
        print(f"[seed={seed}] epoch={completed} warmup_mse={warmup['legacy_validation_current_unweighted_mse']:.6g}", flush=True)

    try:
        for milestone in MILESTONES:
            if milestone <= completed or milestone > end_epoch:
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
                "gate_mode": gate_mode,
                "device": str(device),
                "status": (
                    "ok" if completed >= end_epoch == TOTAL_EPOCHS
                    else "phase_complete" if completed >= end_epoch
                    else "running"
                ),
                "trainable_parameters": count_parameters(env),
                "history": history,
            })
            write_json(arm_dir / "progress.json", {"completed_epochs": completed, "latest": row})
            print(
                f"[seed={seed}] epoch={completed} legacy_mse={row['legacy_validation_current_unweighted_mse']:.6g} "
                f"best={row['legacy_validation_best_unweighted_mse']:.6g} "
                f"V_RMSE={row['potential_current_rmse_100pt_0_to_1p8']:.6g}",
                flush=True,
            )
        result = {
            "seed": seed,
            "gate_mode": gate_mode,
            "status": "phase_complete" if completed >= end_epoch and end_epoch < TOTAL_EPOCHS else "ok",
            "completed_through_epoch": completed,
            "requested_stage_end_epoch": end_epoch,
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


def run_seed_with_retry(seed: int, output_root: Path, gate_mode: str = "k2", end_epoch: int = 100_000) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            return run_seed(seed, output_root, gate_mode, end_epoch)
        except Exception as exc:
            last_error = exc
            print(f"[seed={seed}] attempt={attempt}/3 failed: {exc!r}", flush=True)
            if attempt < 3:
                time.sleep(attempt)
    assert last_error is not None
    raise last_error


def _read_baseline_rows(epochs: int) -> list[dict[str, Any]]:
    rows = []
    label = f"{epochs // 1000}k"
    for path in sorted((RL_PINN_ROOT / "logs/results/baseline/trials").glob(f"trial_*_{label}/summary.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("status") == "completed" and int(row.get("epochs", -1)) == epochs:
            row["source_path"] = str(path)
            rows.append(row)
    return rows


def _read_single_localization_rows(epochs: int) -> list[dict[str, Any]]:
    label = f"{epochs // 1000}k"
    root = RL_PINN_ROOT / "logs/results/localisation"
    period = "short" if epochs <= 50_000 else "long"
    rows = []
    for path in sorted((root / period / "runs").glob(f"pinn_gaussian_{label}_rep_*/summary.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("status") == "completed" and row.get("target") == "pinn" and row.get("kernel") == "gaussian":
            row["source_path"] = str(path)
            rows.append(row)
    return rows


def _potential_rmse(row: dict[str, Any]) -> float | None:
    potential = row.get("potential") or {}
    values, theory = potential.get("current"), potential.get("theory")
    if not values or not theory:
        return None
    return float(np.sqrt(np.mean((np.asarray(values, dtype=np.float64) - np.asarray(theory, dtype=np.float64)) ** 2)))


def _reference_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    current = [float(row["current_unweighted"]) for row in rows]
    best = [float(row["best_unweighted"]) for row in rows]
    potential = [value for row in rows if (value := _potential_rmse(row)) is not None]
    elapsed = [float(row["elapsed_sec"]) for row in rows if row.get("elapsed_sec") is not None]
    return {
        "n": len(rows),
        "current_unweighted_mse_median": statistics.median(current),
        "current_unweighted_mse_range": [min(current), max(current)],
        "best_unweighted_mse_median": statistics.median(best),
        "potential_rmse_median": statistics.median(potential) if potential else None,
        "mean_elapsed_sec": statistics.mean(elapsed) if elapsed else None,
        "source_paths": [row["source_path"] for row in rows],
    }


def build_comparison(results: list[dict[str, Any]]) -> dict[str, Any]:
    stages = {}
    for epoch in (50_000, 100_000, 300_000):
        baseline_rows = _read_baseline_rows(epoch)
        single_rows = _read_single_localization_rows(epoch)
        k2_by_seed = {}
        for result in results:
            row = next((item for item in result["history"] if item["optimizer_epoch"] == epoch), None)
            if row is not None:
                k2_by_seed[int(result["seed"])] = row
        single_by_seed = {int(row["seed"]): row for row in single_rows}
        k2_current = [row["legacy_validation_current_unweighted_mse"] for row in k2_by_seed.values()]
        k2_best = [row["legacy_validation_best_unweighted_mse"] for row in k2_by_seed.values()]
        paired = []
        for seed, row in sorted(k2_by_seed.items()):
            single = single_by_seed.get(seed)
            paired.append({
                "seed": seed,
                "k2_current_unweighted_mse": row["legacy_validation_current_unweighted_mse"],
                "k2_best_unweighted_mse": row["legacy_validation_best_unweighted_mse"],
                "single_gaussian_same_seed_current_mse": float(single["current_unweighted"]) if single else None,
                "k2_over_single_gaussian_current_ratio": (
                    row["legacy_validation_current_unweighted_mse"] / max(float(single["current_unweighted"]), 1e-15)
                    if single else None
                ),
            })
        stages[str(epoch)] = {
            "k2_n": len(k2_current),
            "k2_current_mse_median": statistics.median(k2_current) if k2_current else None,
            "k2_best_mse_median": statistics.median(k2_best) if k2_best else None,
            "k2_over_baseline_median_ratio": (
                statistics.median(k2_current) / max(_reference_stats(baseline_rows)["current_unweighted_mse_median"], 1e-15)
                if k2_current and baseline_rows else None
            ),
            "baseline_no_localization": _reference_stats(baseline_rows) if baseline_rows else None,
            "single_pinn_gaussian": _reference_stats(single_rows) if single_rows else None,
            "paired_k2_vs_single_gaussian": paired,
        }
    return {
        "project": "MTP/LPINNs",
        "status": "ok" if all(result["status"] in {"ok", "phase_complete"} for result in results) else "partial",
        "comparison_metric": "TorchHoloEnv._compute_unweighted_loss on the historical 16-u by 41-state validation grid",
        "potential_metric": "RMSE against V_or on the historical 100-point [0, 1.8] grid",
        "historical_results_read_only": True,
        "historical_sources": [str(BASELINE_SUMMARY), str(LOCALISATION_SUMMARY)],
        "stages": stages,
    }


def build_matched_k1_k2_comparison(k1_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare fresh same-script K1 controls with the existing same-seed K2 run."""
    k2_payload = json.loads((DEFAULT_OUT / "summary.json").read_text(encoding="utf-8"))
    k2_by_seed = {int(row["seed"]): row for row in k2_payload["results"]}
    k1_by_seed = {int(row["seed"]): row for row in k1_results}
    stages: dict[str, Any] = {}
    for epoch in (50_000, 100_000):
        paired = []
        for seed in sorted(set(k1_by_seed) & set(k2_by_seed)):
            k1 = next((row for row in k1_by_seed[seed]["history"] if row["optimizer_epoch"] == epoch), None)
            k2 = next((row for row in k2_by_seed[seed]["history"] if row["optimizer_epoch"] == epoch), None)
            if not (k1 and k2):
                continue
            k1_mse = float(k1["legacy_validation_current_unweighted_mse"])
            k2_mse = float(k2["legacy_validation_current_unweighted_mse"])
            paired.append({
                "seed": seed,
                "same_script_k1_mse": k1_mse,
                "k2_mse": k2_mse,
                "k2_over_k1": k2_mse / max(k1_mse, 1e-15),
            })

        timings = []
        if epoch == 100_000:
            for seed in sorted(set(k1_by_seed) & set(k2_by_seed)):
                k1_history = {row["optimizer_epoch"]: row for row in k1_by_seed[seed]["history"]}
                k2_history = {row["optimizer_epoch"]: row for row in k2_by_seed[seed]["history"]}
                if all(checkpoint in k1_history and checkpoint in k2_history for checkpoint in (20_000, 100_000)):
                    k1_per_1k = (k1_history[100_000]["elapsed_sec"] - k1_history[20_000]["elapsed_sec"]) / 80
                    k2_per_1k = (k2_history[100_000]["elapsed_sec"] - k2_history[20_000]["elapsed_sec"]) / 80
                    timings.append({
                        "seed": seed,
                        "k1_seconds_per_1k_epochs": k1_per_1k,
                        "k2_seconds_per_1k_epochs": k2_per_1k,
                        "k2_over_k1_time_ratio": k2_per_1k / max(k1_per_1k, 1e-15),
                    })
        stages[str(epoch)] = {
            "n": len(paired),
            "median_k1_mse": statistics.median([row["same_script_k1_mse"] for row in paired]) if paired else None,
            "median_k2_mse": statistics.median([row["k2_mse"] for row in paired]) if paired else None,
            "median_k2_over_k1": statistics.median([row["k2_over_k1"] for row in paired]) if paired else None,
            "paired_by_seed": paired,
            "steady_state_timing_by_seed_seconds_per_1k_epochs": timings,
            "median_k2_over_k1_time_ratio": statistics.median([row["k2_over_k1_time_ratio"] for row in timings]) if timings else None,
        }
    return {
        "project": "MTP/LPINNs",
        "comparison": "fresh same-script single-hotspot control versus the existing two-hotspot run, paired by seed",
        "k2_results_source": str(DEFAULT_OUT / "summary.json"),
        "historical_results_read_only": True,
        "stages": stages,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=BOUNDED_K2_OUT)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--gate-mode", choices=("k1", "k2"), default="k2")
    parser.add_argument("--end-epoch", type=int, default=100_000,
                        help="checkpoint and stop at this epoch; resume later with --resume (default: 100000)")
    parser.add_argument("--resume", action="store_true", help="resume the existing output root from its latest checkpoints")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_root = args.output_root.resolve()
    if args.end_epoch not in MILESTONES:
        raise ValueError(f"--end-epoch must be one of the 10k milestones from 10000 through {TOTAL_EPOCHS}")
    output_exists = output_root.exists() and any(output_root.iterdir())
    if output_exists and not args.resume:
        raise FileExistsError(f"refusing to overwrite non-empty output directory without --resume: {output_root}")
    if args.resume and not output_exists:
        raise FileNotFoundError(f"cannot resume missing or empty output directory: {output_root}")
    if not (RL_PINN_ROOT / "Data/Curve_sofT_case3of5.csv").is_file():
        raise FileNotFoundError(f"RL-PINN data not found under {RL_PINN_ROOT}")
    if not BASELINE_SUMMARY.is_file() or not LOCALISATION_SUMMARY.is_file():
        raise FileNotFoundError("historical baseline or localization summary is missing")
    output_root.mkdir(parents=True, exist_ok=True)
    config = {
        "project": "MTP/LPINNs",
        "experiment": "minimal Gaussian localization gate on the original RL-PINN system",
        "gate_mode": args.gate_mode,
        "change_from_single_localizer": "K1 uses the original one-Gaussian gate; K2 uses two learned Gaussians and a smooth union. Dense layers, inputs, ODE, potential, losses, and optimizer remain original.",
        "gate": (
            "g_j(u)=exp(-0.5*((u-mu_j)/sigma_j)^2)"
            if args.gate_mode == "k1"
            else "g_j(u)=1-(1-g_j1(u))*(1-g_j2(u)); g_jk=exp(-0.5*((u-mu_jk)/sigma_jk)^2), with mu_j1 in [0,0.5], mu_j2 in [0.5,1], and 2*sigma_jk in [0.05,0.30] of the full domain"
        ),
        "center_parameterization": "learned sigmoid logits constrain hotspot 1 to the left half and hotspot 2 to the right half of the coordinate domain",
        "spread_parameterization": {
            "trainable": True,
            "sigma_min": SIGMA_MIN,
            "sigma_initial": INITIAL_SIGMA,
            "sigma_max": SIGMA_MAX,
            "full_1sigma_span_min_fraction_of_domain": 2 * SIGMA_MIN,
            "initial_fraction_of_domain": 2 * INITIAL_SIGMA,
            "full_1sigma_span_max_fraction_of_domain": 2 * SIGMA_MAX,
            "ideal_learned_span_fraction_of_domain": [0.10, 0.20],
        },
        "context_or_amplitude_network": "none",
        "device": "cpu",
        "threads_per_worker": 1,
        "seeds": list(args.seeds),
        "workers": int(args.workers),
        "warmup_epochs": WARMUP_EPOCHS,
        "milestones": list(MILESTONES),
        "planned_total_epochs": TOTAL_EPOCHS,
        "initial_stage_end_epoch": args.end_epoch if not args.resume else None,
        "optimizer": "Adam, lr=1e-4, betas=(0.9,0.999), matching TorchHoloEnv",
        "baseline_reference": str(BASELINE_SUMMARY),
        "single_localization_reference": str(LOCALISATION_SUMMARY),
        "reference_files_are_read_only": True,
        "source": str(HERE),
        "rl_pinn_checkout": str(RL_PINN_ROOT),
    }
    config_path = output_root / "config.json"
    if args.resume:
        existing_config = json.loads(config_path.read_text(encoding="utf-8"))
        for key in ("project", "gate_mode", "seeds", "source", "planned_total_epochs"):
            if existing_config.get(key) != config.get(key):
                raise ValueError(f"resume configuration mismatch for {key}: {existing_config.get(key)!r} != {config.get(key)!r}")
        config = existing_config
    else:
        write_json(config_path, config)
    write_json(output_root / "run_state.json", {
        "status": "running",
        "stage_end_epoch": args.end_epoch,
        "resume": bool(args.resume),
        "seeds": list(args.seeds),
    })
    results = []
    failures = []
    with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as executor:
        futures = {
            executor.submit(run_seed_with_retry, seed, output_root, args.gate_mode, args.end_epoch): seed
            for seed in args.seeds
        }
        for future in as_completed(futures):
            seed = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                failures.append({"seed": seed, "error": repr(exc)})
    results.sort(key=lambda row: int(row["seed"]))
    payload = {
        "config": config,
        "status": "failed" if failures else (
            "phase_complete" if len(results) == len(args.seeds) and args.end_epoch < TOTAL_EPOCHS
            else "ok" if len(results) == len(args.seeds) else "partial"
        ),
        "completed_through_epoch": min((int(row.get("completed_through_epoch", 0)) for row in results), default=0),
        "requested_stage_end_epoch": args.end_epoch,
        "results": results,
        "failures": failures,
        "stage_comparisons": (
            build_matched_k1_k2_comparison(results)
            if args.gate_mode == "k1" and results
            else build_comparison(results) if results else {}
        ),
    }
    write_json(output_root / "summary.json", payload)
    write_json(output_root / "comparison.json", payload["stage_comparisons"])
    write_json(output_root / "run_state.json", {
        "status": payload["status"],
        "stage_end_epoch": args.end_epoch,
        "resume": bool(args.resume),
        "seeds": list(args.seeds),
        "failed_seeds": failures,
    })
    print(json.dumps({"status": payload["status"], "stage_comparisons": payload["stage_comparisons"]}, indent=2), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
