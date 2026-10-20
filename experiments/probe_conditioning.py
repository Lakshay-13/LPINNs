#!/usr/bin/env python3
"""Calibrate raw/context state routes and run optional 5k refit probes."""

from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

HERE = Path(__file__).resolve()
MTP_ROOT = HERE.parents[2]
RL_PINN_ROOT = MTP_ROOT / "rl-pinn"
sys.path.insert(0, str(RL_PINN_ROOT))
sys.path.insert(0, str(HERE.parent))

from env_wrapper import TorchHoloEnv  # noqa: E402
from dual_hotspot_context_rlpinn import (  # noqa: E402
    DualHotspotContextEnv,
    seed_everything,
)
from dual_hotspot_context_rlpinn_matched import (  # noqa: E402
    MatchedSingleHotspotEnv,
    StandardizedDualHotspotEnv,
)

RUN_ROOT = HERE.parents[1] / "repro_runs" / "dual_hotspot_context_rlpinn_20261003_long"


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable")
    return torch.device(name)


def state_table(env: TorchHoloEnv) -> torch.Tensor:
    return torch.stack((env.Sigma_uh_all, env.Va_uh_all), dim=1).detach()


def nearest_state_indices(xi: torch.Tensor, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    flat = xi.reshape(-1, 2)
    distance = torch.cdist(flat.float(), states.float())
    values, indices = distance.min(dim=1)
    return indices.reshape(xi.shape[:-1]), values.reshape(xi.shape[:-1])


def measure(env: TorchHoloEnv) -> dict[str, Any]:
    residuals = env.get_residuals(best=False)
    per_state = residuals.square().mean(dim=(0, 1)).detach().cpu().tolist()
    component = residuals.square().mean(dim=(1, 2)).detach().cpu().tolist()
    solution = env.solver.get_solution(copy=False, best=False)
    out = solution(
        env.solver.yago_u.reshape(-1),
        env.solver.Sigma_uh_fixed.reshape(-1),
        env.solver.Va_uh_fixed.reshape(-1),
    )
    targets = {
        "Sigma": env.solver.yago_Sigma.reshape(-1),
        "A": env.solver.yago_A.reshape(-1),
        "Phi": env.solver.yago_Phi.reshape(-1),
    }
    predictions = {"Sigma": out[3], "A": out[4], "Phi": out[5]}
    return {
        "unweighted_pde_mse": float(env._compute_unweighted_loss(best=False)),
        "residual_mse_by_equation": [float(value) for value in component],
        "residual_mse_by_state": [float(value) for value in per_state],
        "state_order": state_table(env).cpu().tolist(),
        "A_Sigma_Phi_mse": {
            name: float(torch.mean((predictions[name].reshape(-1) - targets[name]) ** 2).detach().cpu().item())
            for name in targets
        },
    }


def install_baseline_raw_replacement(env: TorchHoloEnv, mean_xi: torch.Tensor) -> list[tuple[Any, Any]]:
    saved = []
    for net in env.nets:
        original = net.forward
        function = original.__func__

        def forward_with_mean(self, x, _function=function, _mean=mean_xi):
            x_route = x.clone()
            x_route[..., 1:3] = _mean
            return _function(self, x_route)

        net.forward = types.MethodType(forward_with_mean, net)
        saved.append((net, original))
    return saved


def install_candidate_routes(
    env: DualHotspotContextEnv,
    *,
    raw_mean: torch.Tensor | None = None,
    context_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    noise_tables: list[torch.Tensor] | None = None,
    states: torch.Tensor | None = None,
) -> list[tuple[Any, Any, Any]]:
    saved = []
    for net_index, net in enumerate(env.nets):
        original_forward = net.forward
        original_coefficients = net.context_coefficients
        forward_function = original_forward.__func__
        coefficients_function = original_coefficients.__func__

        def forward_with_routes(
            self, x, _forward=forward_function, _transform=context_transform, _net_index=net_index
        ):
            actual_xi = x[..., 1:3].detach()
            self._conditioning_probe_xi = _transform(actual_xi) if _transform is not None else actual_xi
            self._conditioning_probe_noise = None
            if noise_tables is not None and states is not None:
                ids, distance = nearest_state_indices(actual_xi, states)
                table = noise_tables[_net_index].to(actual_xi.device)
                selected = table[ids.reshape(-1)]
                known = (distance.reshape(-1) < 1e-4).to(actual_xi.dtype).reshape(-1, 1, 1, 1)
                self._conditioning_probe_noise = selected * known
            if raw_mean is None:
                return _forward(self, x)
            x_route = x.clone()
            x_route[..., 1:3] = raw_mean
            return _forward(self, x_route)

        def coefficients_with_routes(self, xi, _coefficients=coefficients_function):
            route_xi = getattr(self, "_conditioning_probe_xi", xi)
            coefficients = _coefficients(self, route_xi)
            noise = getattr(self, "_conditioning_probe_noise", None)
            return coefficients if noise is None else coefficients + noise

        net.forward = types.MethodType(forward_with_routes, net)
        net.context_coefficients = types.MethodType(coefficients_with_routes, net)
        saved.append((net, original_forward, original_coefficients))
    return saved


def restore_methods(saved: list[tuple[Any, ...]]) -> None:
    for row in saved:
        net = row[0]
        net.forward = row[1]
        if len(row) > 2:
            net.context_coefficients = row[2]
        for name in ("_conditioning_probe_xi", "_conditioning_probe_noise"):
            if hasattr(net, name):
                delattr(net, name)


def load_best(env: TorchHoloEnv, checkpoint_path: Path) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location=env.device, weights_only=False)
    env._restore_full_state(checkpoint["best_state"])
    return checkpoint


def context_noise_tables(
    env: DualHotspotContextEnv, states: torch.Tensor, *, draws: int, seed: int
) -> list[list[torch.Tensor]]:
    tables_by_draw: list[list[torch.Tensor]] = [[] for _ in range(draws)]
    generator = torch.Generator(device="cpu").manual_seed(seed)
    for net in env.nets:
        with torch.no_grad():
            coefficients = net.context_coefficients(states)
            spread = coefficients.std(dim=0, unbiased=False).cpu()
        for draw in range(draws):
            noise = torch.randn(
                (states.shape[0], *spread.shape), generator=generator, dtype=spread.dtype
            ) * spread.unsqueeze(0)
            tables_by_draw[draw].append(noise.to(env.device))
    return tables_by_draw


def ratios(base: dict[str, Any], changed: dict[str, Any]) -> dict[str, Any]:
    pde_base = max(base["unweighted_pde_mse"], 1e-12)
    pde_delta = changed["unweighted_pde_mse"] - base["unweighted_pde_mse"]
    aux_delta = {
        name: changed["A_Sigma_Phi_mse"][name] - base["A_Sigma_Phi_mse"][name]
        for name in base["A_Sigma_Phi_mse"]
    }
    state_delta = [
        float(new - old)
        for old, new in zip(base["residual_mse_by_state"], changed["residual_mse_by_state"])
    ]
    return {
        "pde_mse_ratio": float(changed["unweighted_pde_mse"] / pde_base),
        "pde_mse_absolute_damage": float(pde_delta),
        "A_Sigma_Phi_mse_absolute_damage": aux_delta,
        "pde_damage_by_state": state_delta,
    }


def context_statistics(env: DualHotspotContextEnv, states: torch.Tensor) -> dict[str, Any]:
    std_rows = []
    for net in env.nets:
        values = net.context_coefficients(states).detach()
        std_rows.append(values.std(dim=0, unbiased=False))
    std = torch.stack(std_rows)
    return {
        "mean_context_coefficient_std": float(std.mean().item()),
        "context_coefficient_std_by_net_mean": std.mean(dim=(1, 2, 3)).cpu().tolist(),
        "noise_draw_scale_by_net_mean": std.mean(dim=(1, 2, 3)).cpu().tolist(),
    }


def hotspot_usage(env: DualHotspotContextEnv, states: torch.Tensor) -> dict[str, float]:
    u_grid = torch.linspace(0.0, 1.0, 201, device=env.device).reshape(-1, 1)
    weaker_patch_ratios = []
    weaker_gate_ratios = []
    for net in env.nets:
        gates, _, r = net.gates(u_grid)
        coefficients = net.context_coefficients(states)
        gates_by_neuron = gates.permute(1, 2, 0).unsqueeze(0)
        r_by_neuron = r.permute(1, 2, 0).unsqueeze(0)
        patch = (
            coefficients[..., 0].unsqueeze(-1) * gates_by_neuron
            + coefficients[..., 1].unsqueeze(-1) * gates_by_neuron * r_by_neuron
        )
        patch_mass = patch.abs().mean(dim=(0, 3))
        patch_ratio = patch_mass.min(dim=1).values / patch_mass.max(dim=1).values.clamp_min(1e-12)
        gate_mass = gates.mean(dim=0)
        gate_ratio = gate_mass.min(dim=1).values / gate_mass.max(dim=1).values.clamp_min(1e-12)
        weaker_patch_ratios.extend(patch_ratio.detach().cpu().tolist())
        weaker_gate_ratios.extend(gate_ratio.detach().cpu().tolist())
    return {
        "fraction_neurons_both_patch_hotspots_used_10pct": float(np.mean(np.asarray(weaker_patch_ratios) >= 0.1)),
        "weaker_to_stronger_patch_mass_ratio_mean": float(np.mean(weaker_patch_ratios)),
        "weaker_to_stronger_gate_mass_ratio_mean": float(np.mean(weaker_gate_ratios)),
    }


def calibration_probe(
    candidate: DualHotspotContextEnv, *, noise_draws: int, seed: int
) -> dict[str, Any]:
    states = state_table(candidate)
    state_count = states.shape[0]
    native = measure(candidate)
    xi_mean = states.mean(dim=0)

    raw_patch = install_candidate_routes(candidate, raw_mean=xi_mean)
    try:
        raw_mean_result = measure(candidate)
    finally:
        restore_methods(raw_patch)

    mean_patch = install_candidate_routes(
        candidate, context_transform=lambda xi, _mean=xi_mean: _mean.expand_as(xi)
    )
    try:
        context_mean_result = measure(candidate)
    finally:
        restore_methods(mean_patch)

    # A random cyclic derangement provides a state-label permutation with no fixed points.
    offset = int(torch.randint(1, state_count, (), generator=torch.Generator().manual_seed(seed)).item())
    permutation = torch.roll(torch.arange(state_count), shifts=offset)

    def permute_known(xi: torch.Tensor) -> torch.Tensor:
        ids, distance = nearest_state_indices(xi, states)
        mapped = states[permutation.to(states.device)[ids.reshape(-1)]].reshape_as(xi)
        known = distance < 1e-4
        return torch.where(known.unsqueeze(-1), mapped, xi)

    permutation_patch = install_candidate_routes(candidate, context_transform=permute_known)
    try:
        context_permuted_result = measure(candidate)
    finally:
        restore_methods(permutation_patch)

    noise_tables = context_noise_tables(candidate, states, draws=noise_draws, seed=seed + 1)
    noise_results = []
    for draw, tables in enumerate(noise_tables):
        patch = install_candidate_routes(candidate, noise_tables=tables, states=states)
        try:
            noise_results.append(measure(candidate))
        finally:
            restore_methods(patch)

    base_loss = native["unweighted_pde_mse"]
    raw_damage = raw_mean_result["unweighted_pde_mse"] - base_loss
    context_damage = context_mean_result["unweighted_pde_mse"] - base_loss
    permutation_damage = context_permuted_result["unweighted_pde_mse"] - base_loss
    noise_damages = [row["unweighted_pde_mse"] - base_loss for row in noise_results]
    damage_sum = max(raw_damage + context_damage, 1e-12)
    return {
        "checkpoint_epochs": 100000,
        "state_mean": xi_mean.detach().cpu().tolist(),
        "state_std": states.std(dim=0, unbiased=False).detach().cpu().tolist(),
        "native": native,
        "raw_mean_replaced": raw_mean_result,
        "raw_route": ratios(native, raw_mean_result),
        "context_mean_replaced": context_mean_result,
        "context_route": ratios(native, context_mean_result),
        "context_damage_share_of_sum_raw_plus_context": float(context_damage / damage_sum),
        "context_permuted": context_permuted_result,
        "context_permutation": permutation.tolist(),
        "context_permutation_probe": ratios(native, context_permuted_result),
        "context_noise": {
            "draws": noise_draws,
            "pde_absolute_damage_each_draw": noise_damages,
            "pde_absolute_damage_mean": float(np.mean(noise_damages)),
            "pde_absolute_damage_std": float(np.std(noise_damages)),
            "mse_by_state_mean": np.mean(
                np.asarray([row["residual_mse_by_state"] for row in noise_results]), axis=0
            ).tolist(),
            "coefficient_spread": context_statistics(candidate, states),
        },
        "hotspot_usage": hotspot_usage(candidate, states),
        "context_permutation_to_noise_damage_ratio": float(
            permutation_damage / max(float(np.mean(noise_damages)), 1e-12)
        ),
        "hard_transforms": "unchanged; interventions are applied only within the field-network routes",
    }


def set_trainable_for_refit(env: DualHotspotContextEnv, kind: str) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    for net in env.nets:
        for parameter in net.parameters():
            parameter.requires_grad_(False)
        if kind == "R1":
            params = list(net.context_net.parameters()) + [net.context_map]
            for parameter in params:
                parameter.requires_grad_(True)
            groups.append({"params": params, "lr": 1e-4, "weight_decay": 0.0})
        else:
            dense, geometry, context = net.parameter_groups()
            noncontext = dense + geometry + [net.patch_bias]
            for parameter in noncontext:
                parameter.requires_grad_(True)
            groups.extend(
                (
                    {"params": dense, "lr": 1e-4, "weight_decay": 0.0},
                    {"params": geometry, "lr": 1e-5, "weight_decay": 0.0},
                    {"params": [net.patch_bias], "lr": 1e-4, "weight_decay": 0.0},
                )
            )
    for parameter in env.V.parameters():
        parameter.requires_grad_(kind == "R2")
    if kind == "R2":
        groups.append({"params": list(env.V.parameters()), "lr": 1e-4, "weight_decay": 0.0})
    return groups


def run_refit(
    *, kind: str, checkpoint_path: Path, epochs: int, output_dir: Path, device: torch.device
) -> dict[str, Any]:
    env = DualHotspotContextEnv(seed=17, cinns_path=str(RL_PINN_ROOT), device=device)
    load_best(env, checkpoint_path)
    states = state_table(env)
    xi_mean = states.mean(dim=0)
    route_patch = install_candidate_routes(
        env,
        raw_mean=xi_mean if kind == "R1" else None,
        context_transform=(lambda xi, _mean=xi_mean: _mean.expand_as(xi)) if kind == "R2" else None,
    )
    groups = set_trainable_for_refit(env, kind)
    optimizer = torch.optim.Adam(groups, lr=1e-4, foreach=False)
    env.optimizer = optimizer
    env.solver.optimizer = optimizer
    env.best_full_state = None
    env.best_full_loss = None
    curve = []
    completed = 0
    started = time.time()
    try:
        for milestone in sorted({min(1000, epochs), min(2500, epochs), epochs}):
            if milestone <= completed:
                continue
            env._fit_with_full_best_tracking(max_epochs=milestone - completed)
            completed = milestone
            current = measure(env)
            curve.append({"epoch": completed, "elapsed_sec": time.time() - started, **current})
            print(
                f"[{kind}] epoch={completed} pde_mse={current['unweighted_pde_mse']:.6g}",
                flush=True,
            )
    finally:
        restore_methods(route_patch)
        for net in env.nets:
            for parameter in net.parameters():
                parameter.requires_grad_(True)
        for parameter in env.V.parameters():
            parameter.requires_grad_(True)
    result = {"probe": kind, "epochs": epochs, "checkpoint": str(checkpoint_path), "curve": curve}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{kind.lower()}_recovery.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-checkpoint", type=Path, default=RUN_ROOT / "single/checkpoint_100000.pt")
    parser.add_argument("--candidate-checkpoint", type=Path, default=RUN_ROOT / "dual_context/checkpoint_100000.pt")
    parser.add_argument("--output", type=Path, default=RUN_ROOT / "probe_conditioning_seed17_calibrated.json")
    parser.add_argument("--noise-draws", type=int, default=5)
    parser.add_argument("--baseline-width", type=int, default=16)
    parser.add_argument("--candidate-context-scaling", choices=("minmax", "standardize"), default="minmax")
    parser.add_argument("--candidate-seed", type=int, default=17)
    parser.add_argument("--checkpoint-epochs", type=int, default=100000)
    parser.add_argument("--run-refits", action="store_true")
    parser.add_argument("--refit-epochs", type=int, default=5000)
    parser.add_argument("--refit-output-dir", type=Path, default=RUN_ROOT / "refit_probes")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = parser.parse_args()
    if args.noise_draws < 1:
        raise ValueError("--noise-draws must be positive")
    device = choose_device(args.device)
    if args.baseline_width == 16:
        baseline = TorchHoloEnv(
            cinns_path=str(RL_PINN_ROOT), device=device, localization_target="pinn", localization_kernel="gaussian"
        )
    else:
        baseline = MatchedSingleHotspotEnv(
            width=args.baseline_width, cinns_path=str(RL_PINN_ROOT), device=device
        )
    load_best(baseline, args.baseline_checkpoint)
    baseline_native = measure(baseline)
    baseline_mean = state_table(baseline).mean(dim=0)
    baseline_patch = install_baseline_raw_replacement(baseline, baseline_mean)
    try:
        baseline_mean_result = measure(baseline)
    finally:
        restore_methods(baseline_patch)

    candidate_type = (
        StandardizedDualHotspotEnv
        if args.candidate_context_scaling == "standardize"
        else DualHotspotContextEnv
    )
    candidate = candidate_type(seed=args.candidate_seed, cinns_path=str(RL_PINN_ROOT), device=device)
    load_best(candidate, args.candidate_checkpoint)
    candidate_results = calibration_probe(candidate, noise_draws=args.noise_draws, seed=1703)
    candidate_results["checkpoint_epochs"] = args.checkpoint_epochs
    result = {
        "project": "MTP/LPINNs",
        "seed": args.candidate_seed,
        "device": str(device),
        "baseline": {
            "checkpoint": str(args.baseline_checkpoint),
            "native": baseline_native,
            "raw_mean_replaced": baseline_mean_result,
            "raw_route": ratios(baseline_native, baseline_mean_result),
        },
        "candidate": {"checkpoint": str(args.candidate_checkpoint), **candidate_results},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))

    if args.run_refits:
        refits = {}
        for kind in ("R1", "R2"):
            refits[kind] = run_refit(
                kind=kind,
                checkpoint_path=args.candidate_checkpoint,
                epochs=args.refit_epochs,
                output_dir=args.refit_output_dir,
                device=device,
            )
        refit_path = args.refit_output_dir / "recovery_curves.json"
        refit_path.write_text(json.dumps(refits, indent=2, sort_keys=True) + "\n")
        print(f"Saved R1/R2 recovery curves to {refit_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
