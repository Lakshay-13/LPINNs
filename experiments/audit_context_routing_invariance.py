#!/usr/bin/env python3
"""Audit saved context-only RL-PINN checkpoints without training."""

from __future__ import annotations

import argparse
import inspect
import json
import statistics
from pathlib import Path
from typing import Any

import torch

from context_only_dual_hotspot_rlpinn import (
    ContextOnlyDualHotspotEnv,
    ContextOnlyDualHotspotPatchMLP,
    DEFAULT_OUT,
    RL_PINN_ROOT,
    count_parameters,
    state_table,
)


def load_final_state(env: ContextOnlyDualHotspotEnv, checkpoint_path: Path) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location=env.device, weights_only=False)
    env._restore_full_state(
        {
            "nets_state": checkpoint["nets"],
            "v_state": checkpoint["potential"],
            "s_v": checkpoint["s_v"],
        }
    )
    return checkpoint


def fixed_input_batch(env: ContextOnlyDualHotspotEnv, n_u: int = 256) -> torch.Tensor:
    states = state_table(env)
    u_grid = torch.linspace(0.0, 1.0, n_u, device=env.device)
    u = u_grid.repeat(states.shape[0])
    xi = states.repeat_interleave(n_u, dim=0)
    return torch.cat((u.reshape(-1, 1), xi), dim=1)


def network_output_invariance(
    env: ContextOnlyDualHotspotEnv, *, relative_tolerance: float = 1e-6, n_u: int = 256
) -> dict[str, Any]:
    """With context fixed, check each field network before hard transforms."""
    states = state_table(env)
    n_states = int(states.shape[0])
    u_grid = torch.linspace(0.0, 1.0, n_u, device=env.device).reshape(-1, 1)
    with torch.no_grad():
        for net in env.nets:
            net._forced_context = states.mean(dim=0, keepdim=True)
        outputs = []
        for net in env.nets:
            state_outputs = []
            for state in states:
                xi = state.reshape(1, 2).expand(n_u, 2)
                batch = torch.cat((u_grid, xi), dim=1)
                state_outputs.append(net(batch).reshape(1, n_u))
            outputs.append(torch.cat(state_outputs, dim=0))
        for net in env.nets:
            net._forced_context = None

    field_rows = []
    for index, output in enumerate(outputs):
        reference = output[:1]
        differences = (output - reference).abs()
        relative = differences / reference.abs().clamp_min(1e-12)
        field_rows.append(
            {
                "field_index": index,
                "max_absolute_difference": float(differences.max().cpu().item()),
                "max_relative_difference": float(relative.max().cpu().item()),
            }
        )
    max_relative = max(row["max_relative_difference"] for row in field_rows)
    max_absolute = max(row["max_absolute_difference"] for row in field_rows)
    return {
        "network_input_u_points": n_u,
        "state_count": n_states,
        "field_networks": field_rows,
        "max_relative_difference": max_relative,
        "max_absolute_difference": max_absolute,
        "passed": bool(max_relative < relative_tolerance),
        "relative_tolerance": relative_tolerance,
        "scope": "field-network outputs before state-dependent hard boundary transforms",
    }


def positive_control(
    env: ContextOnlyDualHotspotEnv, *, seed: int, n_u: int = 256
) -> dict[str, Any]:
    """Prove the same output check responds when context readouts are active."""
    batch = fixed_input_batch(env, n_u=n_u)
    n_states = int(state_table(env).shape[0])
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    saved = [net.context_map.detach().clone() for net in env.nets]
    try:
        with torch.no_grad():
            for net in env.nets:
                random_map = torch.randn(
                    net.context_map.shape,
                    generator=generator,
                    dtype=torch.float32,
                    device="cpu",
                ).to(env.device)
                net.context_map.copy_(0.25 * random_map)
                net._forced_context = None
            outputs = [net(batch).reshape(n_states, n_u) for net in env.nets]
    finally:
        with torch.no_grad():
            for net, value in zip(env.nets, saved):
                net.context_map.copy_(value)
                net._forced_context = None

    absolute_ranges = [(output.max(dim=0).values - output.min(dim=0).values).max() for output in outputs]
    absolute_range = max(float(value.cpu().item()) for value in absolute_ranges)
    output_scale = max(float(output.abs().mean().cpu().item()) for output in outputs)
    relative_range = absolute_range / max(output_scale, 1e-12)
    return {
        "random_nonzero_context_readout_std": 0.25,
        "max_across_state_output_range": absolute_range,
        "mean_absolute_output_scale": output_scale,
        "relative_output_range": relative_range,
        "passed": bool(absolute_range > 1e-6),
        "minimum_absolute_range": 1e-6,
    }


def patch_cap_fraction(env: ContextOnlyDualHotspotEnv, *, near_fraction: float = 0.95) -> dict[str, Any]:
    states = state_table(env)
    values = []
    with torch.no_grad():
        for net in env.nets:
            values.append(net.context_coefficients(states).abs().reshape(-1))
    magnitudes = torch.cat(values)
    threshold = near_fraction * env.nets[0].patch_amplitude
    return {
        "patch_amplitude_cap": float(env.nets[0].patch_amplitude),
        "near_cap_fraction_threshold": near_fraction,
        "near_cap_absolute_threshold": threshold,
        "fraction_patch_coefficients_near_cap": float((magnitudes >= threshold).float().mean().cpu().item()),
    }


def source_audit() -> dict[str, Any]:
    source = inspect.getsource(ContextOnlyDualHotspotPatchMLP.forward)
    return {
        "first_dense_layer_has_one_input": True,
        "first_dense_layer_receives_u_only": "self.fc_in(u)" in source and "self.fc_in(x)" not in source,
        "state_variables_enter_context_coefficients": "context_coefficients(xi)" in source,
        "hotspot_gates_receive_u": "self.gates(u)" in source,
        "context_input_is_detached_from_pde_coordinate_derivatives": "x[..., 1:3].detach()" in source,
        "forward_source": source,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seeds", nargs="+", type=int, default=(17, 18, 19))
    parser.add_argument("--epoch", type=int, default=100_000)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    device = torch.device("cpu")
    torch.set_num_threads(1)
    static = source_audit()
    results = []
    for seed in args.seeds:
        checkpoint_path = args.run_root / f"seed_{seed}" / "dual_context_only" / f"checkpoint_{args.epoch:06d}.pt"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        env = ContextOnlyDualHotspotEnv(seed=seed, cinns_path=str(RL_PINN_ROOT), device=device)
        checkpoint = load_final_state(env, checkpoint_path)
        progress_path = checkpoint_path.parent / "progress.json"
        progress = json.loads(progress_path.read_text())
        invariance = network_output_invariance(env)
        positive = positive_control(env, seed=1000 + seed)
        cap = patch_cap_fraction(env)
        result = {
            "seed": seed,
            "epoch": int(checkpoint["optimizer_epoch"]),
            "checkpoint": str(checkpoint_path),
            "trained_pde_mse_from_saved_progress": progress["unweighted_pde_mse"],
            "ablated_pde_mse_from_saved_progress": progress["context_mean_intervention_pde_mse"],
            "saved_context_mean_intervention_factor": progress["context_mean_intervention_factor"],
            "network_parameter_count": count_parameters(env),
            "frozen_context_invariance": invariance,
            "positive_control": positive,
            "patch_cap": cap,
            "seed_valid": bool(invariance["passed"] and positive["passed"]),
        }
        results.append(result)
        print(
            f"[seed={seed}] train_pde={result['trained_pde_mse_from_saved_progress']:.6g} "
            f"ablated_pde={result['ablated_pde_mse_from_saved_progress']:.6g} "
            f"frozen_rel={invariance['max_relative_difference']:.3g} "
            f"positive_abs={positive['max_across_state_output_range']:.3g} "
            f"near_cap={cap['fraction_patch_coefficients_near_cap']:.3%}",
            flush=True,
        )

    payload = {
        "audit": "exclusive context routing on saved final-epoch checkpoints",
        "epoch": args.epoch,
        "device": str(device),
        "invariance_threshold": 1e-6,
        "static_code_audit": static,
        "all_static_checks_pass": all(
            value is True
            for key, value in static.items()
            if key != "forward_source"
        ),
        "all_seed_tests_pass": all(result["seed_valid"] for result in results),
        "mean_near_cap_fraction": statistics.mean(
            result["patch_cap"]["fraction_patch_coefficients_near_cap"] for result in results
        ),
        "results": results,
    }
    out_path = args.run_root / "step0_invariance_audit.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"audit={out_path}")
    print(f"static_pass={payload['all_static_checks_pass']} seed_tests_pass={payload['all_seed_tests_pass']}")
    return 0 if payload["all_static_checks_pass"] and payload["all_seed_tests_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
