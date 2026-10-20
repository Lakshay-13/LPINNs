#!/usr/bin/env python3
"""Dual-hotspot, context-routed first-layer prototype on the RL-PINN equations.

This standalone experiment leaves both the LPINN campaign runner and the RL-PINN
checkout untouched.  It reuses the RL-PINN ODE, data, hard boundary transforms,
and auxiliary-data objective, replacing only the six bulk-field networks in the
candidate arm.  The shared scalar potential remains global and unconditioned.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


HERE = Path(__file__).resolve()
MTP_ROOT = HERE.parents[2]
RL_PINN_ROOT = MTP_ROOT / "rl-pinn"
sys.path.insert(0, str(RL_PINN_ROOT))

from env_wrapper import (  # noqa: E402
    SolverWithAdditionalLoss,
    TorchHoloEnv,
)


DEFAULT_OUT = HERE.parents[1] / "repro_runs" / "dual_hotspot_context_rlpinn_20261003"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def logit(value: float) -> float:
    value = min(max(value, 1e-6), 1.0 - 1e-6)
    return math.log(value / (1.0 - value))


class DualHotspotPatchMLP(nn.Module):
    """A dense MLP whose first layer has two context-routed local patches.

    The physical vector x is passed unchanged to fc_in.  The separate context
    encoder reads only the two thermodynamic bundle parameters; its output
    controls local patch coefficients in the first-layer preactivation.
    """

    def __init__(
        self,
        *,
        context_min: torch.Tensor | None = None,
        context_max: torch.Tensor | None = None,
        context_mean: torch.Tensor | None = None,
        context_std: torch.Tensor | None = None,
        context_scaling: str = "minmax",
        seed: int,
        hidden_units: tuple[int, ...] = (16, 16),
        context_width: int = 16,
        context_dim: int = 8,
        coord_min: float = 0.0,
        coord_max: float = 1.0,
        sigma_min: float = 0.08,
        sigma_initial: float = 0.10,
        sigma_max: float = 0.20,
        patch_amplitude: float = 0.5,
    ):
        super().__init__()
        if not hidden_units:
            raise ValueError("hidden_units must be non-empty")
        if not (coord_min < coord_max and sigma_min < sigma_initial < sigma_max):
            raise ValueError("invalid coordinate or width bounds")

        self.coord_min = float(coord_min)
        self.coord_max = float(coord_max)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.sigma_initial = float(sigma_initial)
        self.context_dim = int(context_dim)
        self.patch_amplitude = float(patch_amplitude)

        if context_scaling not in {"minmax", "standardize"}:
            raise ValueError("context_scaling must be 'minmax' or 'standardize'")
        self.context_scaling = context_scaling
        if context_scaling == "standardize":
            if context_mean is None or context_std is None:
                raise ValueError("standardized context requires context_mean and context_std")
            context_location = context_mean.detach().float()
            context_scale = context_std.detach().float().clamp_min(1e-8)
        else:
            if context_min is None or context_max is None:
                raise ValueError("min-max context scaling requires context_min and context_max")
            context_location = context_min.detach().float()
            context_scale = (context_max.detach().float() - context_location).clamp_min(1e-8)
        # Keep checkpoint buffer names stable. In standardize mode these store
        # the training-state mean and standard deviation, respectively.
        self.register_buffer("context_min", context_location.clone())
        self.register_buffer("context_range", context_scale.clone())

        width = int(hidden_units[0])
        self.fc_in = nn.Linear(3, width)
        self.hidden_layers = nn.ModuleList(
            nn.Linear(hidden_units[index], hidden_units[index + 1])
            for index in range(len(hidden_units) - 1)
        )
        self.fc_out = nn.Linear(hidden_units[-1], 1)
        self.activation = nn.Softplus()
        self.context_net = nn.Sequential(
            nn.Linear(2, context_width),
            nn.Tanh(),
            nn.Linear(context_width, context_dim),
            nn.Tanh(),
        )

        # Pair low and high scrambled-Sobol centers.  Each pair begins well
        # separated, while the full set still covers the radial coordinate.
        engine = torch.quasirandom.SobolEngine(1, scramble=True, seed=int(seed))
        points = engine.draw(2 * width).squeeze(-1).sort().values
        paired = torch.stack((points[:width], points[width:]), dim=1)
        self.register_buffer("initial_centers", paired.unsqueeze(-1))
        self.raw_centers = nn.Parameter(torch.logit(paired.clamp(1e-5, 1 - 1e-5)))

        sorted_points = points.sort().values
        nearest = torch.diff(sorted_points).median().item()
        self.center_drift = 0.5 * float(nearest)
        self.center_delta = nn.Parameter(torch.zeros(width, 2, 1))

        rho0 = logit((sigma_initial - sigma_min) / (sigma_max - sigma_min))
        self.raw_widths = nn.Parameter(torch.full((width, 2, 1), rho0))

        # a0 and M start at zero, so initial predictions are context-blind.
        # M is per neuron, hotspot and local feature [1, r].
        self.patch_bias = nn.Parameter(torch.zeros(width, 2, 2))
        self.context_map = nn.Parameter(torch.zeros(width, 2, 2, context_dim))

    def localization_parameters(self) -> tuple[torch.Tensor, torch.Tensor]:
        domain = self.coord_max - self.coord_min
        center_logits = self.raw_centers + (4.0 * self.center_drift / domain) * torch.tanh(
            self.center_delta.squeeze(-1)
        )
        centers = self.coord_min + domain * torch.sigmoid(center_logits)
        widths = self.sigma_min + (self.sigma_max - self.sigma_min) * torch.sigmoid(self.raw_widths)
        return centers.unsqueeze(-1), widths

    def context_coefficients(self, xi: torch.Tensor) -> torch.Tensor:
        if self.context_scaling == "standardize":
            normalized = (xi - self.context_min) / self.context_range
        else:
            normalized = 2.0 * (xi - self.context_min) / self.context_range - 1.0
        e = self.context_net(normalized)
        projection = torch.einsum("nkpm,bm->bnkp", self.context_map, e)
        return self.patch_amplitude * torch.tanh(self.patch_bias.unsqueeze(0) + projection)

    def gates(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        centers, widths = self.localization_parameters()
        r = (u[:, None, None, :] - centers[None, :, :, :]) / widths[None, :, :, :]
        gates = torch.exp(-0.5 * r.square()).prod(dim=-1)
        union = 1.0 - (1.0 - gates[..., 0]) * (1.0 - gates[..., 1])
        return gates, union, r.squeeze(-1)

    def reset_localization_parameters(self) -> None:
        with torch.no_grad():
            self.raw_centers.copy_(torch.logit(self.initial_centers.squeeze(-1).clamp(1e-5, 1 - 1e-5)))
            rho0 = logit((self.sigma_initial - self.sigma_min) / (self.sigma_max - self.sigma_min))
            self.raw_widths.fill_(rho0)
            self.center_delta.zero_()
            self.patch_bias.zero_()
            self.context_map.zero_()

    def parameter_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
        dense = list(self.fc_in.parameters()) + list(self.hidden_layers.parameters()) + list(self.fc_out.parameters())
        geometry = [self.raw_centers, self.center_delta, self.raw_widths]
        context = list(self.context_net.parameters()) + [self.patch_bias, self.context_map]
        return dense, geometry, context

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Keep the original physical vector available to the ordinary ridge
        # feature. Detaching xi prevents PDE derivatives from flowing through
        # the conditioning branch; network weights still train normally.
        xi = x[..., 1:3].detach()
        u = x[..., 0:1]
        gates, union, r = self.gates(u)
        phi = gates.unsqueeze(-1) * torch.stack((torch.ones_like(gates), r), dim=-1)
        coeff = self.context_coefficients(xi)
        patch = (coeff * phi).sum(dim=(-1, -2))

        hidden = self.activation(self.fc_in(x) + patch) * union
        for layer in self.hidden_layers:
            hidden = self.activation(layer(hidden))
        return self.fc_out(hidden)


class DualHotspotContextEnv(TorchHoloEnv):
    """RL-PINN system with context-routed K=2 gates on its six bulk fields."""

    def __init__(self, *, seed: int, cinns_path: str, device: torch.device):
        self.hotspot_seed = int(seed)
        super().__init__(
            cinns_path=cinns_path,
            device=device,
            localization_target="pinn",
            localization_kernel="gaussian",
        )

    def _setup_pde(self) -> None:
        super()._setup_pde()
        # The scalar potential V(phi) remains global across all thermodynamic
        # states; only the six bulk-field networks receive boundary context.
        context_min = torch.stack((self.Sigma_uh_all.min(), self.Va_uh_all.min()))
        context_max = torch.stack((self.Sigma_uh_all.max(), self.Va_uh_all.max()))
        self.nets = [
            DualHotspotPatchMLP(
                context_min=context_min,
                context_max=context_max,
                seed=self.hotspot_seed + index,
            ).to(self.device).float()
            for index in range(6)
        ]

        params: list[dict[str, Any]] = []
        params.append({"params": list(self.V.parameters()), "lr": 1e-4, "lr_scale": 1.0})
        for net in self.nets:
            dense, geometry, context = net.parameter_groups()
            params.extend(
                (
                    {"params": dense, "lr": 1e-4, "lr_scale": 1.0},
                    {"params": geometry, "lr": 1e-5, "lr_scale": 0.1},
                    {"params": context, "lr": 1e-5, "lr_scale": 0.1, "weight_decay": 1e-4},
                )
            )

        self.optimizer = torch.optim.Adam(params, lr=1e-4, foreach=False)
        self.solver = SolverWithAdditionalLoss(
            ode_system=self.equations,
            conditions=self.conditions,
            t_min=self.delta,
            t_max=1.0,
            yago_data=self.yago_data,
            optim_state=self.optim_state,
            device=self.device,
            train_generator=self.train_generator,
            valid_generator=self.valid_generator,
            optimizer=self.optimizer,
            nets=self.nets,
            n_batches_valid=0,
            eq_param_index=(),
        )


def count_parameters(env: TorchHoloEnv) -> int:
    modules = [*env.nets, env.V]
    return sum(parameter.numel() for module in modules for parameter in module.parameters())


def hotspot_diagnostics(env: DualHotspotContextEnv) -> dict[str, float]:
    xi = torch.stack((env.Sigma_uh_all, env.Va_uh_all), dim=1).detach()
    spreads: list[float] = []
    active_fraction: list[float] = []
    separations: list[float] = []
    coverage_min: list[float] = []
    saturated: list[float] = []
    u_grid = torch.linspace(0.0, 1.0, 401, device=env.device).reshape(-1, 1)
    for net in env.nets:
        coeff = net.context_coefficients(xi)
        per_hotspot_spread = coeff.std(dim=0, unbiased=False).norm(dim=-1).mean(dim=0)
        spreads.extend(per_hotspot_spread.detach().cpu().tolist())
        active_fraction.append(float((per_hotspot_spread >= 0.1 * net.patch_amplitude).float().mean().item()))
        saturated.append(float((coeff.abs() >= 0.9 * net.patch_amplitude).float().mean().item()))

        centers, widths = net.localization_parameters()
        scaled_gap = (centers[:, 0, 0] - centers[:, 1, 0]).abs() / (
            0.5 * (widths[:, 0, 0] + widths[:, 1, 0])
        )
        separations.append(float((scaled_gap >= 2.0).float().mean().item()))
        gates, _, _ = net.gates(u_grid)
        coverage_min.append(float(gates.sum(dim=(-1, -2)).min().item()))

    return {
        "context_coeff_std_mean": float(np.mean(spreads)) if spreads else 0.0,
        "context_responsive_hotspot_fraction": float(np.mean(active_fraction)) if active_fraction else 0.0,
        "distinct_hotspot_neuron_fraction": float(np.mean(separations)) if separations else 0.0,
        "minimum_gate_coverage_per_field_net": float(np.min(coverage_min)) if coverage_min else 0.0,
        "saturated_context_coefficient_fraction": float(np.mean(saturated)) if saturated else 0.0,
    }


def evaluate(env: TorchHoloEnv, epoch: int, elapsed: float) -> dict[str, Any]:
    residuals = env.get_residuals(best=True)
    components = residuals.square().mean(dim=(1, 2)).cpu().tolist()
    _, best_potential, reference_potential = env.get_potential_curve(best=True)
    potential_rmse = float(np.sqrt(np.mean((best_potential - reference_potential) ** 2)))
    row: dict[str, Any] = {
        "optimizer_epoch": int(epoch),
        "elapsed_sec": float(elapsed),
        "weighted_loss": float(env._compute_current_loss()),
        "unweighted_pde_mse": float(env._compute_unweighted_loss(best=True)),
        "residual_mse_by_equation": [float(v) for v in components],
        "residual_abs_mean": float(residuals.abs().mean().item()),
        "residual_abs_max": float(residuals.abs().max().item()),
        "potential_rmse": potential_rmse,
    }
    if isinstance(env, DualHotspotContextEnv):
        row.update(hotspot_diagnostics(env))
    return row


def save_checkpoint(env: TorchHoloEnv, path: Path, epoch: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "optimizer_epoch": epoch,
            "nets": [net.state_dict() for net in env.nets],
            "potential": env.V.state_dict(),
            "optimizer": env.optimizer.state_dict(),
            "best_state": env.best_full_state,
            "s_v": np.asarray(env.s_v, dtype=np.float32),
        },
        path,
    )


def fit_chunk(env: TorchHoloEnv, epochs: int, base_lr: float) -> None:
    for group in env.optimizer.param_groups:
        group["lr"] = base_lr * float(group.get("lr_scale", 1.0))
        group.setdefault("betas", (0.9, 0.999))
    env._fit_with_full_best_tracking(max_epochs=int(epochs))


def run_arm(
    arm: str,
    *,
    seed: int,
    epochs: int,
    milestones: list[int],
    device: torch.device,
    output_root: Path,
    base_lr: float,
) -> dict[str, Any]:
    seed_everything(seed)
    arm_dir = output_root / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    result: dict[str, Any] = {
        "arm": arm,
        "seed": seed,
        "requested_epochs": epochs,
        "status": "failed",
        "device": str(device),
    }
    try:
        if arm == "single":
            env: TorchHoloEnv = TorchHoloEnv(
                cinns_path=str(RL_PINN_ROOT),
                device=device,
                localization_target="pinn",
                localization_kernel="gaussian",
            )
        elif arm == "dual_context":
            env = DualHotspotContextEnv(
                seed=seed,
                cinns_path=str(RL_PINN_ROOT),
                device=device,
            )
        else:
            raise ValueError(f"unknown arm: {arm}")

        env.reset()  # Includes the retained 50-epoch warm-up used by RL-PINN.
        completed = 50
        history = [evaluate(env, completed, time.time() - started)]
        save_checkpoint(env, arm_dir / "checkpoint_000050.pt", completed)
        write_json(arm_dir / "progress.json", {"arm": arm, "completed_epochs": completed, "latest": history[-1]})
        print(f"[{arm}] epoch={completed} loss={history[-1]['unweighted_pde_mse']:.6g}", flush=True)

        milestones = sorted({min(int(m), epochs) for m in milestones if int(m) > completed} | {epochs})
        for milestone in milestones:
            delta = milestone - completed
            if delta <= 0:
                continue
            fit_chunk(env, delta, base_lr)
            completed = milestone
            row = evaluate(env, completed, time.time() - started)
            history.append(row)
            save_checkpoint(env, arm_dir / f"checkpoint_{completed:06d}.pt", completed)
            write_json(arm_dir / "progress.json", {"arm": arm, "completed_epochs": completed, "latest": row})
            print(
                f"[{arm}] epoch={completed} pde_mse={row['unweighted_pde_mse']:.6g} "
                f"V_rmse={row['potential_rmse']:.6g} elapsed={row['elapsed_sec'] / 3600:.2f}h",
                flush=True,
            )

        result.update(
            {
                "status": "ok",
                "elapsed_sec": time.time() - started,
                "trainable_parameters": count_parameters(env),
                "history": history,
                "final": history[-1],
            }
        )
        write_json(arm_dir / "summary.json", result)
    except Exception as exc:
        result.update(
            {
                "error": repr(exc),
                "traceback": traceback.format_exc(),
                "elapsed_sec": time.time() - started,
            }
        )
        write_json(arm_dir / "summary.json", result)
        print(f"[{arm}] FAILED: {exc!r}", flush=True)
    return result


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")
    temporary.replace(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--arms", nargs="+", choices=("single", "dual_context"), default=("single", "dual_context"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, default=100_000, help="Total optimizer epochs, including the 50-epoch warm-up.")
    parser.add_argument("--milestones", nargs="+", type=int, default=(1_000, 5_000, 10_000, 25_000, 50_000, 75_000, 100_000))
    parser.add_argument("--base-lr", type=float, default=1e-4)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    return parser


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    device = torch.device(requested)
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def main() -> int:
    args = build_parser().parse_args()
    if args.epochs < 51:
        raise ValueError("--epochs must include at least one epoch after the 50-epoch warm-up")
    if not RL_PINN_ROOT.joinpath("Data/Curve_sofT_case3of5.csv").is_file():
        raise FileNotFoundError(f"RL-PINN data not found under {RL_PINN_ROOT}")
    output_root = args.output_root.resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output directory: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

    config = {
        "project": "MTP/LPINNs",
        "benchmark": "RL-PINN holographic Einstein-Klein-Gordon inverse system",
        "equations": "7 coupled first-order residual channels in radial coordinate u",
        "context": "thermodynamic bundle parameters (Sigma_uh, Va_uh)",
        "potential_network": "shared, global, unconditioned VPhi",
        "epochs_per_arm": args.epochs,
        "warmup_epochs": 50,
        "seed": args.seed,
        "arms": list(args.arms),
        "device": str(device),
        "loss": "seven unweighted PDE residual channels plus the RL-PINN decayed auxiliary A/Sigma/Phi data loss; existing hard boundary transforms",
        "candidate": "K=2 smooth Gaussian union with local-linear patches routed by a separate context MLP; raw [u,Sigma,Va] retained in fc_in",
        "source": str(HERE),
        "rl_pinn_checkout": str(RL_PINN_ROOT),
    }
    write_json(output_root / "config.json", config)
    results = []
    for arm in args.arms:
        result = run_arm(
            arm,
            seed=args.seed,
            epochs=args.epochs,
            milestones=args.milestones,
            device=device,
            output_root=output_root,
            base_lr=args.base_lr,
        )
        results.append(result)
        write_json(output_root / "summary.json", {"config": config, "results": results})

    failed = [result for result in results if result.get("status") != "ok"]
    status = "failed" if failed else "ok"
    write_json(output_root / "summary.json", {"config": config, "status": status, "results": results})
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
