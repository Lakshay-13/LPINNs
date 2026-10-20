#!/usr/bin/env python3
"""Matched RL-PINN run with two u-hotspots and context-only state routing.

The candidate keeps the RL-PINN equations, losses, hard transforms, global
potential, and optimizer schedule.  Its six bulk-field networks receive u in
their dense path; (Sigma, Va) reach them only through the separate context
encoder and two local patch coefficient vectors.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import traceback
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

from dual_hotspot_context_rlpinn import (  # noqa: E402
    HERE,
    MTP_ROOT,
    RL_PINN_ROOT,
    DualHotspotPatchMLP,
    TorchHoloEnv,
    choose_device,
    count_parameters,
    fit_chunk,
    hotspot_diagnostics,
    save_checkpoint,
    seed_everything,
    write_json,
)
from dual_hotspot_context_rlpinn_matched import MatchedSingleHotspotEnv, build_solver  # noqa: E402
from env_wrapper import V_or  # noqa: E402


DEFAULT_OUT = HERE.parents[1] / "repro_runs" / "context_only_dual_hotspot_rlpinn_20261004"
ARMS = ("single_matched", "dual_context_only")
DEFAULT_SEEDS = (17, 18, 19)
BASE_LR = 1e-4
PATCH_AMPLITUDE = 2.0
N_U_EVAL = 256
N_PHI_EVAL = 512


class ContextOnlyDualHotspotPatchMLP(DualHotspotPatchMLP):
    """K=2 localized field MLP with no raw thermodynamic input path."""

    def __init__(
        self,
        *,
        seed: int,
        context_mean: torch.Tensor,
        context_std: torch.Tensor,
        patch_amplitude: float = PATCH_AMPLITUDE,
    ):
        super().__init__(
            context_mean=context_mean,
            context_std=context_std,
            context_scaling="standardize",
            seed=seed,
            patch_amplitude=patch_amplitude,
        )
        width = self.fc_in.out_features
        self.fc_in = nn.Linear(1, width)
        # Temporary evaluation-only intervention; it is not part of the model
        # state dict and is None during all training forwards.
        self._forced_context: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xi = x[..., 1:3].detach()
        if self._forced_context is not None:
            xi = self._forced_context.to(device=xi.device, dtype=xi.dtype).expand_as(xi)
        u = x[..., 0:1]
        gates, union, r = self.gates(u)
        phi = gates.unsqueeze(-1) * torch.stack((torch.ones_like(gates), r), dim=-1)
        coeff = self.context_coefficients(xi)
        patch = (coeff * phi).sum(dim=(-1, -2))

        hidden = self.activation(self.fc_in(u) + patch) * union
        for layer in self.hidden_layers:
            hidden = self.activation(layer(hidden))
        return self.fc_out(hidden)


class ContextOnlyDualHotspotEnv(TorchHoloEnv):
    """RL-PINN system with u-only K=2 gates and context-only state routing."""

    def __init__(
        self,
        *,
        seed: int,
        cinns_path: str,
        device: torch.device,
        patch_amplitude: float = PATCH_AMPLITUDE,
    ):
        self.hotspot_seed = int(seed)
        self.patch_amplitude = float(patch_amplitude)
        super().__init__(
            cinns_path=cinns_path,
            device=device,
            localization_target="pinn",
            localization_kernel="gaussian",
        )

    def _setup_pde(self) -> None:
        TorchHoloEnv._setup_pde(self)
        xi = torch.stack((self.Sigma_uh_all, self.Va_uh_all), dim=1)
        context_mean = xi.mean(dim=0)
        context_std = xi.std(dim=0, unbiased=False).clamp_min(1e-8)
        self.nets = [
            ContextOnlyDualHotspotPatchMLP(
                context_mean=context_mean,
                context_std=context_std,
                seed=self.hotspot_seed + index,
                patch_amplitude=self.patch_amplitude,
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


def single_hotspot_total(width: int) -> int:
    return 6 * (width * width + 8 * width + 1) + 865


def matched_width(candidate_parameters: int) -> tuple[int, int]:
    candidates = [(abs(single_hotspot_total(width) - candidate_parameters), width) for width in range(4, 129)]
    _, width = min(candidates)
    count = single_hotspot_total(width)
    if abs(count - candidate_parameters) / candidate_parameters > 0.03:
        raise ValueError("no single-hotspot width matches the candidate within ±3%")
    return width, count


def parameter_breakdown(env: TorchHoloEnv) -> dict[str, int]:
    global_v = sum(p.numel() for p in env.V.parameters())
    field_dense = geometry = context = 0
    for net in env.nets:
        dense_group, geometry_group, context_group = net.parameter_groups()
        field_dense += sum(p.numel() for p in dense_group)
        geometry += sum(p.numel() for p in geometry_group)
        context += sum(p.numel() for p in context_group)
    return {
        "field_dense": field_dense,
        "hotspot_geometry": geometry,
        "context_encoder_and_readouts": context,
        "global_VPhi": global_v,
        "total": field_dense + geometry + context + global_v,
    }


def state_table(env: TorchHoloEnv) -> torch.Tensor:
    return torch.stack((env.Sigma_uh_all, env.Va_uh_all), dim=1).detach()


def fixed_pde_mse(env: TorchHoloEnv) -> tuple[float, list[float]]:
    """Unweighted seven-equation MSE on the same fixed 256x41 state mesh."""
    states = state_table(env)
    n_states = int(states.shape[0])
    u_grid = torch.linspace(0.0, 1.0, N_U_EVAL, device=env.device)
    u = u_grid.repeat(n_states)
    sigma = states[:, 0].repeat_interleave(N_U_EVAL)
    va = states[:, 1].repeat_interleave(N_U_EVAL)
    residuals = env.solver.get_residuals(u, sigma, va, best=False)
    per_equation = [float(r.detach().square().mean().cpu().item()) for r in residuals]
    return float(np.mean(per_equation)), per_equation


def identifiable_potential_rmse(env: TorchHoloEnv) -> tuple[float, list[float]]:
    # The fixed reference interval is the Yago scalar-profile range.  The
    # reference potential is the analytical RL-PINN V_or used by its equations.
    phi_lo = 0.0
    phi_hi = float(env.solver.yago_Phi.max().detach().cpu().item())
    if not np.isfinite(phi_hi) or phi_hi <= phi_lo:
        raise ValueError(f"invalid identifiable scalar interval [0, {phi_hi}]")
    phi = torch.linspace(phi_lo, phi_hi, N_PHI_EVAL, device=env.device).reshape(-1, 1)
    with torch.no_grad():
        predicted = env.V(phi).reshape(-1)
        reference = V_or(phi).reshape(-1)
        error = float(torch.mean((predicted - reference).square()).sqrt().cpu().item())
    return error, [phi_lo, phi_hi]


def yago_mse(env: TorchHoloEnv) -> dict[str, float]:
    with torch.no_grad():
        solution = env.solver.get_solution(copy=False, best=False)
        outputs = solution(
            env.solver.yago_u.reshape(-1),
            env.solver.Sigma_uh_fixed.reshape(-1),
            env.solver.Va_uh_fixed.reshape(-1),
        )
        targets = {"Sigma": env.solver.yago_Sigma, "A": env.solver.yago_A, "Phi": env.solver.yago_Phi}
        predictions = {"Sigma": outputs[3], "A": outputs[4], "Phi": outputs[5]}
        return {
            name: float(torch.mean((predictions[name].reshape(-1, 1) - targets[name]).square()).cpu().item())
            for name in targets
        }


def both_hotspot_usage(env: ContextOnlyDualHotspotEnv) -> float:
    states = state_table(env)
    u_grid = torch.linspace(0.0, 1.0, 201, device=env.device).reshape(-1, 1)
    weaker_mass_ratios: list[float] = []
    with torch.no_grad():
        for net in env.nets:
            gates, _, r = net.gates(u_grid)
            coeff = net.context_coefficients(states)
            gates = gates.permute(1, 2, 0).unsqueeze(0)
            r = r.permute(1, 2, 0).unsqueeze(0)
            patch = coeff[..., 0].unsqueeze(-1) * gates + coeff[..., 1].unsqueeze(-1) * gates * r
            mass = patch.abs().mean(dim=(0, 3))
            ratio = mass.min(dim=1).values / mass.max(dim=1).values.clamp_min(1e-12)
            weaker_mass_ratios.extend(ratio.cpu().tolist())
    return float(np.mean(np.asarray(weaker_mass_ratios) >= 0.1))


def evaluate_final_state(env: TorchHoloEnv, epoch: int, started: float) -> dict[str, Any]:
    pde_mse, per_equation = fixed_pde_mse(env)
    potential_rmse, phi_range = identifiable_potential_rmse(env)
    row: dict[str, Any] = {
        "optimizer_epoch": int(epoch),
        "elapsed_sec": float(time.time() - started),
        "pde_eval": {"u_points_per_state": N_U_EVAL, "state_count": int(state_table(env).shape[0])},
        "unweighted_pde_mse": pde_mse,
        "residual_mse_by_equation": per_equation,
        "potential_rmse_identifiable": potential_rmse,
        "identifiable_phi_range": phi_range,
        "A_Sigma_Phi_yago_mse": yago_mse(env),
    }
    if isinstance(env, ContextOnlyDualHotspotEnv):
        row.update(hotspot_diagnostics(env))
        row["fraction_neurons_both_hotspots_used_10pct"] = both_hotspot_usage(env)
        xi = state_table(env)
        previous_overrides = [net._forced_context for net in env.nets]
        mean_pde = None
        try:
            for net in env.nets:
                net._forced_context = xi.mean(dim=0, keepdim=True)
            mean_pde, _ = fixed_pde_mse(env)
        finally:
            for net, previous in zip(env.nets, previous_overrides):
                net._forced_context = previous
        row["context_mean_intervention_pde_mse"] = mean_pde
        row["context_mean_intervention_factor"] = float(mean_pde / max(pde_mse, 1e-15))
    return row


def make_env(arm: str, seed: int, baseline_width: int, device: torch.device) -> TorchHoloEnv:
    if arm == "single_matched":
        return MatchedSingleHotspotEnv(width=baseline_width, cinns_path=str(RL_PINN_ROOT), device=device)
    if arm == "dual_context_only":
        return ContextOnlyDualHotspotEnv(seed=seed, cinns_path=str(RL_PINN_ROOT), device=device)
    raise ValueError(f"unknown arm: {arm}")


def make_config(
    *, args: argparse.Namespace, device: torch.device, candidate_count: int, baseline_width: int, baseline_count: int
) -> dict[str, Any]:
    return {
        "project": "MTP/LPINNs",
        "benchmark": "RL-PINN holographic Einstein-Klein-Gordon inverse system",
        "equations": "seven coupled first-order residual channels in u",
        "arms": list(args.arms),
        "seeds": list(args.seeds),
        "device": str(device),
        "base_learning_rate": BASE_LR,
        "epochs_and_stages": [20_000, 80_000, 100_000, 300_000],
        "early_stop_rule_20k": "stop if median paired candidate/baseline fixed-grid PDE MSE ratio > 10",
        "potential_metric": "final-state RMSE of V_theta vs analytical V_or on 512 fixed phi values over [0, max(Yago Phi)]",
        "pde_metric": "final-state mean squared unweighted seven RL-PINN residuals on all 41 states x 256 fixed u values in [0,1]",
        "candidate_architecture": "K=2 Gaussian soft-union hotspots over u; bump+ramp patches; separate standardized per-field context MLP; raw [Sigma,Va] excluded from fc_in; patch coefficient amplitude cap 2.0; global VPhi unconditioned",
        "candidate_context_optimizer": "Adam; dense/context=1e-4, geometry=1e-5; weight decay=0",
        "candidate_loss": "unchanged seven unweighted EKG residual channels plus unchanged exponentially decayed A/Sigma/Phi auxiliary loss and hard transforms",
        "parameter_counts": {
            "candidate": {"total": candidate_count, "six_field_nets": 6, "hidden_width": 16, "context_dim": 8, "hotspots_per_neuron": 2},
            "matched_single_hotspot": {"total": baseline_count, "six_field_nets": 6, "hidden_width": baseline_width},
        },
        "parameter_match_relative_difference": abs(candidate_count - baseline_count) / candidate_count,
        "source": str(Path(__file__).resolve()),
        "rl_pinn_checkout": str(RL_PINN_ROOT),
    }


def save_progress(output_root: Path, row: dict[str, Any]) -> None:
    write_json(output_root / f"seed_{row['seed']}" / row["arm"] / "progress.json", row)


def summarize_checkpoint(results: list[dict[str, Any]], epoch: int) -> dict[str, Any]:
    by_seed: dict[int, dict[str, dict[str, Any]]] = {}
    for result in results:
        row = next((r for r in result["history"] if r["optimizer_epoch"] == epoch), None)
        if row is not None:
            by_seed.setdefault(int(result["seed"]), {})[result["arm"]] = row
    paired = []
    for seed, arms in sorted(by_seed.items()):
        if set(ARMS).issubset(arms):
            candidate = arms["dual_context_only"]
            baseline = arms["single_matched"]
            paired.append(
                {
                    "seed": seed,
                    "candidate_pde_mse": candidate["unweighted_pde_mse"],
                    "baseline_pde_mse": baseline["unweighted_pde_mse"],
                    "pde_ratio": candidate["unweighted_pde_mse"] / max(baseline["unweighted_pde_mse"], 1e-15),
                    "candidate_E_V": candidate["potential_rmse_identifiable"],
                    "baseline_E_V": baseline["potential_rmse_identifiable"],
                    "E_V_ratio": candidate["potential_rmse_identifiable"] / max(baseline["potential_rmse_identifiable"], 1e-15),
                    "context_mean_intervention_factor": candidate.get("context_mean_intervention_factor"),
                    "saturated_context_coefficient_fraction": candidate.get("saturated_context_coefficient_fraction"),
                    "both_hotspots_used_fraction": candidate.get("fraction_neurons_both_hotspots_used_10pct"),
                }
            )
    return {
        "epoch": epoch,
        "paired_seeds": paired,
        "median_pde_ratio_Q": statistics.median(row["pde_ratio"] for row in paired) if paired else None,
        "median_potential_ratio_R": statistics.median(row["E_V_ratio"] for row in paired) if paired else None,
    }


def run_stage(
    envs: dict[tuple[int, str], TorchHoloEnv],
    results: list[dict[str, Any]],
    *,
    epoch: int,
    output_root: Path,
    started_by_arm: dict[tuple[int, str], float],
) -> None:
    prior = max((r["optimizer_epoch"] for result in results for r in result["history"]), default=50)
    delta = epoch - prior
    for seed in sorted({key[0] for key in envs}):
        for arm in ARMS:
            key = (seed, arm)
            env = envs[key]
            if delta > 0:
                fit_chunk(env, delta, BASE_LR)
            result = next(r for r in results if r["seed"] == seed and r["arm"] == arm)
            row = evaluate_final_state(env, epoch, started_by_arm[key])
            result["history"].append(row)
            result["latest"] = row
            result["status"] = "ok"
            result["elapsed_sec"] = time.time() - started_by_arm[key]
            arm_dir = output_root / f"seed_{seed}" / arm
            save_checkpoint(env, arm_dir / f"checkpoint_{epoch:06d}.pt", epoch)
            write_json(arm_dir / "summary.json", result)
            save_progress(output_root, {"seed": seed, "arm": arm, **row})
            print(
                f"[seed={seed} {arm}] epoch={epoch} pde_mse={row['unweighted_pde_mse']:.6g} "
                f"E_V={row['potential_rmse_identifiable']:.6g} "
                f"context_mean_x={row.get('context_mean_intervention_factor', float('nan')):.4g} "
                f"elapsed={row['elapsed_sec'] / 3600:.2f}h",
                flush=True,
            )


def finish(
    output_root: Path,
    config: dict[str, Any],
    results: list[dict[str, Any]],
    *,
    decision: str,
    stages: list[dict[str, Any]],
) -> None:
    payload = {
        "config": config,
        "status": "ok" if all(row["status"] == "ok" for row in results) else "failed",
        "decision": decision,
        "stage_comparisons": stages,
        "results": results,
    }
    write_json(output_root / "summary.json", payload)
    write_json(output_root / "decision.json", {"decision": decision, "stage_comparisons": stages})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not RL_PINN_ROOT.joinpath("Data/Curve_sofT_case3of5.csv").is_file():
        raise FileNotFoundError(f"RL-PINN data not found under {RL_PINN_ROOT}")
    output_root = args.output_root.resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output directory: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

    count_env = ContextOnlyDualHotspotEnv(
        seed=args.seeds[0], cinns_path=str(RL_PINN_ROOT), device=device
    )
    candidate_count = count_parameters(count_env)
    width, baseline_count = matched_width(candidate_count)
    if len(args.arms) != 2 or set(args.arms) != set(ARMS):
        raise ValueError("this matched run requires both arms")
    config = make_config(
        args=args,
        device=device,
        candidate_count=candidate_count,
        baseline_width=width,
        baseline_count=baseline_count,
    )
    write_json(output_root / "config.json", config)
    print(json.dumps(config["parameter_counts"], indent=2), flush=True)
    print(f"Selected device: {device}; parameter relative difference: {config['parameter_match_relative_difference']:.3%}", flush=True)

    envs: dict[tuple[int, str], TorchHoloEnv] = {}
    started_by_arm: dict[tuple[int, str], float] = {}
    results: list[dict[str, Any]] = []
    try:
        for seed in args.seeds:
            for arm in ARMS:
                seed_everything(seed)
                key = (seed, arm)
                started_by_arm[key] = time.time()
                env = make_env(arm, seed, width, device)
                envs[key] = env
                result = {
                    "seed": seed,
                    "arm": arm,
                    "status": "running",
                    "device": str(device),
                    "trainable_parameters": count_parameters(env),
                    "parameter_breakdown": parameter_breakdown(env) if arm == "dual_context_only" else {
                        "field_networks_and_localization": count_parameters(env) - sum(p.numel() for p in env.V.parameters()),
                        "global_VPhi": sum(p.numel() for p in env.V.parameters()),
                        "total": count_parameters(env),
                    },
                    "history": [],
                }
                result["requested_epochs"] = 300_000
                env.reset()
                warmup = evaluate_final_state(env, 50, started_by_arm[key])
                result["history"].append(warmup)
                result["latest"] = warmup
                results.append(result)
                arm_dir = output_root / f"seed_{seed}" / arm
                save_checkpoint(env, arm_dir / "checkpoint_000050.pt", 50)
                write_json(arm_dir / "summary.json", result)

        run_stage(envs, results, epoch=20_000, output_root=output_root, started_by_arm=started_by_arm)
        at20 = summarize_checkpoint(results, 20_000)
        stage_comparisons = [at20]
        q20 = at20["median_pde_ratio_Q"]
        if q20 is None:
            raise RuntimeError("unable to form paired 20k comparison")
        if q20 > 10.0:
            decision = "STOP_AT_20K_PDE_GUARDRAIL"
            finish(output_root, config, results, decision=decision, stages=stage_comparisons)
            print(f"Decision: {decision}; median PDE ratio Q={q20:.6g}", flush=True)
            return 0

        run_stage(envs, results, epoch=80_000, output_root=output_root, started_by_arm=started_by_arm)
        at80 = summarize_checkpoint(results, 80_000)
        stage_comparisons.append(at80)
        run_stage(envs, results, epoch=100_000, output_root=output_root, started_by_arm=started_by_arm)
        at100 = summarize_checkpoint(results, 100_000)
        stage_comparisons.append(at100)
        validity100 = [
            row["context_mean_intervention_factor"]
            for row in at100["paired_seeds"]
            if row["context_mean_intervention_factor"] is not None
        ]
        if len(validity100) != len(args.seeds) or min(validity100) < 100.0:
            decision = "INVALID_CONTEXT_ROUTING_AT_100K"
            finish(output_root, config, results, decision=decision, stages=stage_comparisons)
            print(f"Decision: {decision}; intervention factors={validity100}", flush=True)
            return 0
        r100 = at100["median_potential_ratio_R"]
        q100 = at100["median_pde_ratio_Q"]
        if r100 is None or q100 is None:
            raise RuntimeError("unable to form paired 100k comparison")

        if r100 <= 0.90 and q100 <= 2.0:
            decision = "GO_AT_100K"
        elif r100 >= 1.10:
            decision = "STOP_AT_100K_POTENTIAL_ERROR"
        else:
            improvements = []
            for arm in ARMS:
                rows80 = [p for p in at80["paired_seeds"]]
                rows100 = [p for p in at100["paired_seeds"]]
                ratios = []
                for row80, row100 in zip(rows80, rows100):
                    key = "candidate_E_V" if arm == "dual_context_only" else "baseline_E_V"
                    ratios.append(row100[key] / max(row80[key], 1e-15))
                improvements.append(statistics.median(ratios))
            if all(ratio <= 0.95 for ratio in improvements):
                run_stage(envs, results, epoch=300_000, output_root=output_root, started_by_arm=started_by_arm)
                at300 = summarize_checkpoint(results, 300_000)
                stage_comparisons.append(at300)
                validity300 = [
                    row["context_mean_intervention_factor"]
                    for row in at300["paired_seeds"]
                    if row["context_mean_intervention_factor"] is not None
                ]
                if len(validity300) != len(args.seeds) or min(validity300) < 100.0:
                    decision = "INVALID_CONTEXT_ROUTING_AT_300K"
                else:
                    r300 = at300["median_potential_ratio_R"]
                    q300 = at300["median_pde_ratio_Q"]
                    decision = "GO_AT_300K" if r300 <= 0.90 and q300 <= 2.0 else "STOP_AT_300K"
            else:
                decision = "STOP_AT_100K_NOT_IMPROVING"

        finish(output_root, config, results, decision=decision, stages=stage_comparisons)
        print(f"Decision: {decision}; R={r100:.6g}, Q={q100:.6g}", flush=True)
    except Exception as exc:
        for result in results:
            if result["status"] == "running":
                result["status"] = "failed"
                result["error"] = repr(exc)
                result["traceback"] = traceback.format_exc()
        write_json(
            output_root / "summary.json",
            {"config": config, "status": "failed", "error": repr(exc), "results": results},
        )
        print(f"FAILED: {exc!r}", flush=True)
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
