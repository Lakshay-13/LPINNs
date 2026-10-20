#!/usr/bin/env python3
"""Test whether state-specific hotspot amplitudes add value to K=2 localization.

The candidate and control share the same cap-5 dual-hotspot architecture and
state-conditioned patch coefficients. Only the candidate lets a separate
per-neuron, per-hotspot amplitude gate vary with the thermodynamic state; the
control evaluates that gate at the training-state mean. RL-PINN equations,
hard transforms, auxiliary-data loss, and global potential remain unchanged.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

import sys

HERE = Path(__file__).resolve()
MTP_ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(MTP_ROOT / "rl-pinn"))

from context_only_dual_hotspot_rlpinn import (  # noqa: E402
    BASE_LR,
    ContextOnlyDualHotspotEnv,
    ContextOnlyDualHotspotPatchMLP,
    RL_PINN_ROOT,
    TorchHoloEnv,
    build_solver,
    choose_device,
    evaluate_final_state,
    fit_chunk,
    fixed_pde_mse,
    identifiable_potential_rmse,
    parameter_breakdown,
    save_checkpoint,
    seed_everything,
    state_table,
    write_json,
    yago_mse,
)


DEFAULT_OUT = HERE.parents[1] / "repro_runs" / "alpha_specialization_rlpinn_20261004"
SEEDS = (17, 18, 19)
ARMS = ("stateful_alpha", "mean_state_alpha")
PATCH_AMPLITUDE = 5.0
STAGES = (50_000, 100_000)
N_U_EVAL = 256
N_RADIAL_BINS = 10


class AlphaGatedDualHotspotMLP(ContextOnlyDualHotspotPatchMLP):
    """Contextual patches with an explicit per-hotspot amplitude gate."""

    def __init__(
        self,
        *,
        seed: int,
        context_mean: torch.Tensor,
        context_std: torch.Tensor,
        patch_amplitude: float,
        state_conditioned_alpha: bool,
    ):
        super().__init__(
            seed=seed,
            context_mean=context_mean,
            context_std=context_std,
            patch_amplitude=patch_amplitude,
        )
        width = self.fc_in.out_features
        self.state_conditioned_alpha = bool(state_conditioned_alpha)
        self.register_buffer("alpha_reference", context_mean.detach().float().clone())
        self.alpha_bias = nn.Parameter(torch.zeros(width, 2))
        self.alpha_map = nn.Parameter(torch.zeros(width, 2, self.context_dim))
        self._forced_alpha: torch.Tensor | None = None

    def alpha_values(self, xi: torch.Tensor) -> torch.Tensor:
        """Return gates with shape [state, neuron, hotspot]."""
        if self.state_conditioned_alpha:
            alpha_xi = xi
        else:
            alpha_xi = self.alpha_reference.to(device=xi.device, dtype=xi.dtype).expand_as(xi)
        normalized = (alpha_xi - self.context_min) / self.context_range
        encoded = self.context_net(normalized)
        logits = self.alpha_bias.unsqueeze(0) + torch.einsum("nkm,bm->bnk", self.alpha_map, encoded)
        return torch.sigmoid(logits)

    def parameter_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
        dense, geometry, context = super().parameter_groups()
        context.extend((self.alpha_bias, self.alpha_map))
        return dense, geometry, context

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xi = x[..., 1:3].detach()
        if self._forced_context is not None:
            xi = self._forced_context.to(device=xi.device, dtype=xi.dtype).expand_as(xi)
        u = x[..., 0:1]
        gates, union, r = self.gates(u)
        phi = gates.unsqueeze(-1) * torch.stack((torch.ones_like(gates), r), dim=-1)
        coeff = self.context_coefficients(xi)

        if self._forced_alpha is None:
            alpha = self.alpha_values(xi)
        else:
            forced = self._forced_alpha.to(device=xi.device, dtype=xi.dtype)
            if forced.ndim == 2:
                forced = forced.unsqueeze(0)
            alpha = forced.expand(xi.shape[0], -1, -1)
        patch = (coeff * alpha.unsqueeze(-1) * phi).sum(dim=(-1, -2))

        hidden = self.activation(self.fc_in(u) + patch) * union
        for layer in self.hidden_layers:
            hidden = self.activation(layer(hidden))
        return self.fc_out(hidden)


class AlphaSpecializationEnv(ContextOnlyDualHotspotEnv):
    """RL-PINN wrapper that changes only the six field networks."""

    def __init__(
        self,
        *,
        seed: int,
        cinns_path: str,
        device: torch.device,
        state_conditioned_alpha: bool,
    ):
        self.state_conditioned_alpha = bool(state_conditioned_alpha)
        super().__init__(
            seed=seed,
            cinns_path=cinns_path,
            device=device,
            patch_amplitude=PATCH_AMPLITUDE,
        )

    def _setup_pde(self) -> None:
        TorchHoloEnv._setup_pde(self)
        xi = state_table(self)
        context_mean = xi.mean(dim=0)
        context_std = xi.std(dim=0, unbiased=False).clamp_min(1e-8)
        self.nets = [
            AlphaGatedDualHotspotMLP(
                seed=self.hotspot_seed + index,
                context_mean=context_mean,
                context_std=context_std,
                patch_amplitude=PATCH_AMPLITUDE,
                state_conditioned_alpha=self.state_conditioned_alpha,
            ).to(self.device).float()
            for index in range(6)
        ]

        groups: list[dict[str, Any]] = [
            {"params": list(self.V.parameters()), "lr": BASE_LR, "lr_scale": 1.0, "weight_decay": 0.0}
        ]
        for net in self.nets:
            dense, geometry, context = net.parameter_groups()
            groups.extend(
                (
                    {"params": dense, "lr": BASE_LR, "lr_scale": 1.0, "weight_decay": 0.0},
                    {"params": geometry, "lr": BASE_LR * 0.1, "lr_scale": 0.1, "weight_decay": 0.0},
                    {"params": context, "lr": BASE_LR, "lr_scale": 1.0, "weight_decay": 0.0},
                )
            )
        self.optimizer = torch.optim.Adam(groups, lr=BASE_LR, foreach=False)
        build_solver(self)


def count_parameters(env: AlphaSpecializationEnv) -> int:
    return sum(parameter.numel() for module in (*env.nets, env.V) for parameter in module.parameters())


def pde_mse_on_states(env: AlphaSpecializationEnv, states: torch.Tensor) -> tuple[float, list[float]]:
    u_grid = torch.linspace(0.0, 1.0, N_U_EVAL, device=env.device)
    u = u_grid.repeat(states.shape[0])
    sigma = states[:, 0].repeat_interleave(N_U_EVAL)
    va = states[:, 1].repeat_interleave(N_U_EVAL)
    residuals = env.solver.get_residuals(u, sigma, va, best=False)
    per_equation = [float(residual.detach().square().mean().cpu().item()) for residual in residuals]
    return float(np.mean(per_equation)), per_equation


def midpoint_pde_mse(env: AlphaSpecializationEnv) -> tuple[float, list[float]]:
    states = state_table(env)
    if states.shape[0] < 2:
        raise ValueError("midpoint residual requires at least two training states")
    midpoints = 0.5 * (states[:-1] + states[1:])
    return pde_mse_on_states(env, midpoints)


def alpha_state_map(env: AlphaSpecializationEnv) -> tuple[np.ndarray, list[float]]:
    states = state_table(env)
    counts = np.zeros(N_RADIAL_BINS, dtype=np.float64)
    off_counts = np.zeros((states.shape[0], N_RADIAL_BINS), dtype=np.float64)
    with torch.no_grad():
        for net in env.nets:
            centers, _ = net.localization_parameters()
            centers = centers.squeeze(-1).detach().cpu().numpy()
            alpha = net.alpha_values(states).detach().cpu().numpy()
            for neuron in range(centers.shape[0]):
                for hotspot in range(2):
                    radial_bin = min(int(centers[neuron, hotspot] * N_RADIAL_BINS), N_RADIAL_BINS - 1)
                    counts[radial_bin] += 1
                    off_counts[:, radial_bin] += (alpha[:, neuron, hotspot] < 0.1)
    fractions = np.divide(
        off_counts,
        counts[None, :],
        out=np.full_like(off_counts, np.nan),
        where=counts[None, :] > 0,
    )
    valid_bins = np.flatnonzero(counts > 0).tolist()
    return fractions, valid_bins


def alpha_diagnostics(env: AlphaSpecializationEnv) -> dict[str, Any]:
    states = state_table(env)
    summaries = []
    with torch.no_grad():
        for net in env.nets:
            alpha = net.alpha_values(states)
            summaries.append(
                {
                    "mean": float(alpha.mean().cpu().item()),
                    "state_std_mean": float(alpha.std(dim=0, unbiased=False).mean().cpu().item()),
                    "fraction_below_0_1": float((alpha < 0.1).float().mean().cpu().item()),
                }
            )
    state_map, valid_bins = alpha_state_map(env)
    state_map_json = [
        [float(value) if np.isfinite(value) else None for value in row]
        for row in state_map
    ]
    return {
        "mean_alpha": float(np.mean([row["mean"] for row in summaries])),
        "mean_alpha_state_std": float(np.mean([row["state_std_mean"] for row in summaries])),
        "fraction_alpha_below_0_1": float(np.mean([row["fraction_below_0_1"] for row in summaries])),
        "state_radial_off_fraction": state_map_json,
        "occupied_radial_bins": valid_bins,
    }


def evaluate(env: AlphaSpecializationEnv, *, seed: int, arm: str, epoch: int, started: float) -> dict[str, Any]:
    row = evaluate_final_state(env, epoch, started)
    row["A_Sigma_Phi_yago_mse"] = yago_mse(env)
    row["alpha_diagnostics"] = alpha_diagnostics(env)
    midpoint, midpoint_by_equation = midpoint_pde_mse(env)
    row["midpoint_state_pde_mse"] = midpoint
    row["midpoint_state_residual_mse_by_equation"] = midpoint_by_equation

    if arm == "stateful_alpha":
        states = state_table(env)
        previous = [net._forced_alpha for net in env.nets]
        try:
            with torch.no_grad():
                for net in env.nets:
                    net._forced_alpha = net.alpha_values(states).mean(dim=0).detach()
            row["alpha_state_mean_ablation_pde_mse"] = fixed_pde_mse(env)[0]
            row["alpha_state_mean_ablation_thermodynamic_mse"] = sum(yago_mse(env).values())
        finally:
            for net, value in zip(env.nets, previous):
                net._forced_alpha = value
    else:
        row["alpha_mode"] = "computed from mean thermodynamic state; patch coefficients still receive each actual state"
    return row


def save_arm_progress(output_root: Path, result: dict[str, Any], row: dict[str, Any]) -> None:
    result["history"].append(row)
    result["latest"] = row
    result["status"] = "ok"
    result["elapsed_sec"] = row["elapsed_sec"]
    arm_dir = output_root / f"seed_{result['seed']}" / result["arm"]
    save_checkpoint(result["env"], arm_dir / f"checkpoint_{row['optimizer_epoch']:06d}.pt", row["optimizer_epoch"])
    write_json(arm_dir / "summary.json", {key: value for key, value in result.items() if key != "env"})


def compare_stage(results: list[dict[str, Any]], epoch: int) -> dict[str, Any]:
    by_seed: dict[int, dict[str, dict[str, Any]]] = {}
    for result in results:
        row = next(row for row in result["history"] if row["optimizer_epoch"] == epoch)
        by_seed.setdefault(int(result["seed"]), {})[result["arm"]] = row

    paired = []
    for seed in SEEDS:
        candidate = by_seed[seed]["stateful_alpha"]
        control = by_seed[seed]["mean_state_alpha"]
        paired.append(
            {
                "seed": seed,
                "candidate_pde_mse": candidate["unweighted_pde_mse"],
                "mean_state_alpha_pde_mse": control["unweighted_pde_mse"],
                "pde_ratio_candidate_over_control": candidate["unweighted_pde_mse"]
                / max(control["unweighted_pde_mse"], 1e-15),
                "candidate_thermodynamic_mse": sum(candidate["A_Sigma_Phi_yago_mse"].values()),
                "mean_state_alpha_thermodynamic_mse": sum(control["A_Sigma_Phi_yago_mse"].values()),
                "thermodynamic_ratio_candidate_over_control": sum(candidate["A_Sigma_Phi_yago_mse"].values())
                / max(sum(control["A_Sigma_Phi_yago_mse"].values()), 1e-15),
                "candidate_E_V": candidate["potential_rmse_identifiable"],
                "mean_state_alpha_E_V": control["potential_rmse_identifiable"],
                "midpoint_pde_ratio_candidate_over_control": candidate["midpoint_state_pde_mse"]
                / max(control["midpoint_state_pde_mse"], 1e-15),
                "candidate_alpha_mean_state_std": candidate["alpha_diagnostics"]["mean_alpha_state_std"],
                "candidate_alpha_mean_ablation_pde_mse": candidate.get("alpha_state_mean_ablation_pde_mse"),
                "candidate_alpha_mean_ablation_thermodynamic_mse": candidate.get(
                    "alpha_state_mean_ablation_thermodynamic_mse"
                ),
            }
        )

    maps = {
        seed: np.asarray(
            by_seed[seed]["stateful_alpha"]["alpha_diagnostics"]["state_radial_off_fraction"],
            dtype=np.float64,
        )
        for seed in SEEDS
    }
    correlations = {}
    for left_index, left_seed in enumerate(SEEDS):
        for right_seed in SEEDS[left_index + 1 :]:
            left, right = maps[left_seed], maps[right_seed]
            mask = np.isfinite(left) & np.isfinite(right)
            if int(mask.sum()) >= 2 and np.std(left[mask]) > 0 and np.std(right[mask]) > 0:
                value = float(np.corrcoef(left[mask], right[mask])[0, 1])
            else:
                value = None
            correlations[f"{left_seed}-{right_seed}"] = value
    return {
        "epoch": epoch,
        "paired_seeds": paired,
        "median_pde_ratio_candidate_over_control": statistics.median(
            row["pde_ratio_candidate_over_control"] for row in paired
        ),
        "median_thermodynamic_ratio_candidate_over_control": statistics.median(
            row["thermodynamic_ratio_candidate_over_control"] for row in paired
        ),
        "median_midpoint_pde_ratio_candidate_over_control": statistics.median(
            row["midpoint_pde_ratio_candidate_over_control"] for row in paired
        ),
        "aggregate_state_radial_alpha_map_seed_correlations": correlations,
    }


def main() -> int:
    output_root = DEFAULT_OUT.resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output directory: {output_root}")
    if not RL_PINN_ROOT.joinpath("Data/Curve_sofT_case3of5.csv").is_file():
        raise FileNotFoundError(f"RL-PINN data not found under {RL_PINN_ROOT}")
    output_root.mkdir(parents=True, exist_ok=True)
    device = choose_device("auto")
    torch.set_num_threads(max(1, min(4, __import__("os").cpu_count() or 1)))

    results: list[dict[str, Any]] = []
    for seed in SEEDS:
        for arm, stateful in (("stateful_alpha", True), ("mean_state_alpha", False)):
            seed_everything(seed)
            started = time.time()
            env = AlphaSpecializationEnv(
                seed=seed,
                cinns_path=str(RL_PINN_ROOT),
                device=device,
                state_conditioned_alpha=stateful,
            )
            env.reset()
            results.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "status": "running",
                    "device": str(device),
                    "trainable_parameters": count_parameters(env),
                    "parameter_breakdown": parameter_breakdown(env),
                    "requested_epochs": 100_000,
                    "history": [],
                    "env": env,
                    "started": started,
                }
            )

    parameter_counts = [result["trainable_parameters"] for result in results]
    if len(set(parameter_counts)) != 1:
        raise ValueError(f"candidate/control parameter counts differ: {parameter_counts}")
    config = {
        "project": "MTP/LPINNs",
        "experiment": "state-conditioned versus mean-state hotspot amplitude gates",
        "device": str(device),
        "seeds": list(SEEDS),
        "stages": list(STAGES),
        "candidate": "per-neuron, per-hotspot alpha varies with the full thermodynamic state; patch coefficients also use the full state",
        "control": "same architecture, but alpha uses the training-state mean; patch coefficients still use each actual state",
        "hotspots_per_neuron": 2,
        "patch_amplitude_cap": PATCH_AMPLITUDE,
        "trainable_parameters_each_arm": parameter_counts[0],
        "fixed_metrics": "seven-equation PDE MSE, A/Sigma/Phi reference MSE, identifiable potential RMSE, and midpoint-state PDE MSE",
        "midpoint_states": "arithmetic midpoints of consecutive thermodynamic states in the RL-PINN training order",
        "alpha_specialization_diagnostics": "state variation, off fraction below 0.1, per-state by radial-bin aggregate maps, and cross-seed map correlations",
        "source": str(HERE),
        "rl_pinn_checkout": str(RL_PINN_ROOT),
    }
    write_json(output_root / "config.json", config)

    try:
        for result in results:
            env = result["env"]
            row = evaluate(env, seed=result["seed"], arm=result["arm"], epoch=50, started=result["started"])
            save_arm_progress(output_root, result, row)
            print(f"[seed={result['seed']} {result['arm']}] epoch=50 pde={row['unweighted_pde_mse']:.6g}", flush=True)

        stage_comparisons = []
        prior_epoch = 50
        for epoch in STAGES:
            for result in results:
                fit_chunk(result["env"], epoch - prior_epoch, BASE_LR)
                row = evaluate(
                    result["env"],
                    seed=result["seed"],
                    arm=result["arm"],
                    epoch=epoch,
                    started=result["started"],
                )
                save_arm_progress(output_root, result, row)
                print(
                    f"[seed={result['seed']} {result['arm']}] epoch={epoch} "
                    f"pde={row['unweighted_pde_mse']:.6g} E_V={row['potential_rmse_identifiable']:.6g} "
                    f"midpoint={row['midpoint_state_pde_mse']:.6g} "
                    f"alpha_std={row['alpha_diagnostics']['mean_alpha_state_std']:.6g}",
                    flush=True,
                )
            stage_comparisons.append(compare_stage(results, epoch))
            prior_epoch = epoch

        payload = {
            "config": config,
            "status": "ok",
            "stage_comparisons": stage_comparisons,
            "results": [{key: value for key, value in result.items() if key not in {"env", "started"}} for result in results],
        }
        write_json(output_root / "summary.json", payload)
        write_json(output_root / "comparison.json", {"stage_comparisons": stage_comparisons})
        print(json.dumps(stage_comparisons, indent=2), flush=True)
    except Exception as exc:
        write_json(
            output_root / "failure.json",
            {"status": "failed", "error": repr(exc), "elapsed_sec": time.time() - min(r["started"] for r in results)},
        )
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
