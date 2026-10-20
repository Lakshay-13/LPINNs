#!/usr/bin/env python3
"""Cap-5 dual-hotspot RL-PINN comparison with explicit context-floor controls.

This experiment follows the RL-PINN equations, hard transforms, global
potential, auxiliary-data objective, and optimizer schedule.  It changes only
the six bulk-field networks in the candidate arm and adds matched state-blind
controls to quantify how much improvement requires state-conditioned routing.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch

import sys

HERE = Path(__file__).resolve()
MTP_ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(MTP_ROOT / "rl-pinn"))

from audit_context_routing_invariance import (  # noqa: E402
    network_output_invariance,
    patch_cap_fraction,
    positive_control,
    source_audit,
)
from context_only_dual_hotspot_rlpinn import (  # noqa: E402
    BASE_LR,
    ContextOnlyDualHotspotEnv,
    ContextOnlyDualHotspotPatchMLP,
    RL_PINN_ROOT,
    TorchHoloEnv,
    both_hotspot_usage,
    choose_device,
    count_parameters,
    evaluate_final_state,
    fit_chunk,
    identifiable_potential_rmse,
    matched_width,
    parameter_breakdown,
    save_checkpoint,
    seed_everything,
    state_table,
    write_json,
)
from dual_hotspot_context_rlpinn_matched import MatchedSingleHotspotEnv  # noqa: E402


DEFAULT_OUT = HERE.parents[1] / "repro_runs" / "context_cap5_dual_hotspot_rlpinn_20261004"
SEEDS = (17, 18, 19)
BLIND_SEEDS = (17, 18)
ARMS = ("dual_context_cap5", "single_matched", "state_blind_cap5")
PATCH_AMPLITUDE = 5.0
STAGES = (20_000, 80_000, 100_000, 300_000)


def make_env(arm: str, seed: int, baseline_width: int, device: torch.device) -> TorchHoloEnv:
    if arm == "single_matched":
        return MatchedSingleHotspotEnv(width=baseline_width, cinns_path=str(RL_PINN_ROOT), device=device)
    if arm in {"dual_context_cap5", "state_blind_cap5"}:
        env = ContextOnlyDualHotspotEnv(
            seed=seed,
            cinns_path=str(RL_PINN_ROOT),
            device=device,
            patch_amplitude=PATCH_AMPLITUDE,
        )
        if arm == "state_blind_cap5":
            mean_context = state_table(env).mean(dim=0, keepdim=True)
            for net in env.nets:
                net._forced_context = mean_context
        return env
    raise ValueError(f"unknown arm: {arm}")


def breakdown_for_arm(env: TorchHoloEnv) -> dict[str, int]:
    if isinstance(env, ContextOnlyDualHotspotEnv):
        return parameter_breakdown(env)
    potential = sum(parameter.numel() for parameter in env.V.parameters())
    field = sum(parameter.numel() for net in env.nets for parameter in net.parameters())
    return {
        "field_networks_and_localization": field,
        "global_VPhi": potential,
        "total": field + potential,
    }


def log_fraction(floor: float, value: float, baseline: float) -> float | None:
    if not all(math.isfinite(item) and item > 0.0 for item in (floor, value, baseline)):
        return None
    denominator = math.log(floor / baseline)
    if abs(denominator) < 1e-12:
        return None
    return math.log(floor / value) / denominator


def routing_audit(env: ContextOnlyDualHotspotEnv, seed: int) -> dict[str, Any]:
    invariance = network_output_invariance(env)
    positive = positive_control(env, seed=10_000 + seed)
    return {"frozen_context_invariance": invariance, "positive_control": positive}


def evaluate_arm(
    env: TorchHoloEnv,
    *,
    arm: str,
    seed: int,
    epoch: int,
    started: float,
) -> dict[str, Any]:
    row = evaluate_final_state(env, epoch, started)
    if arm == "dual_context_cap5":
        assert isinstance(env, ContextOnlyDualHotspotEnv)
        row["routing_audit"] = routing_audit(env, seed)
        row["patch_cap"] = patch_cap_fraction(env)
        row["fraction_neurons_both_hotspots_used_10pct"] = both_hotspot_usage(env)
    elif arm == "state_blind_cap5":
        row["control"] = "context input forced to training-state mean for every forward"
        row["patch_cap"] = patch_cap_fraction(env)  # type: ignore[arg-type]
    return row


def make_config(device: torch.device, candidate_count: int, width: int, baseline_count: int) -> dict[str, Any]:
    return {
        "project": "MTP/LPINNs",
        "benchmark": "RL-PINN holographic Einstein-Klein-Gordon inverse system",
        "equations": "the original seven coupled first-order RL-PINN residual channels in u",
        "objective": "original unweighted PDE residual objective plus original decayed A/Sigma/Phi auxiliary-data loss",
        "boundary_conditions": "original RL-PINN hard transforms, unchanged",
        "potential": "shared global unconditioned VPhi, unchanged",
        "candidate": "two distinct Gaussian u-hotspots per first-layer neuron; separate state context MLP; bump+ramp local patches; patch amplitude cap 5.0",
        "state_blind_control": "same cap-5 candidate architecture with context forced to training-state mean on every forward; hard transforms remain state-dependent",
        "baseline": "single Gaussian hotspot with width selected to match candidate trainable parameter count within 3 percent",
        "device": str(device),
        "candidate_trainable_parameters": candidate_count,
        "matched_single_width": width,
        "matched_single_trainable_parameters": baseline_count,
        "parameter_match_relative_difference": abs(candidate_count - baseline_count) / candidate_count,
        "candidate_and_baseline_seeds": list(SEEDS),
        "state_blind_control_seeds": list(BLIND_SEEDS),
        "stages": list(STAGES),
        "stage_metrics": "fixed-grid mean of the seven residual MSEs over all 41 states x 256 u values; identifiable-potential RMSE over 512 fixed phi points",
        "context_efficacy": "L0=min state-blind PDE MSE across two controls; F=ln(L0/Lcandidate)/ln(L0/Lbaseline); A=Lcandidate_mean_context_ablation/L0",
        "lr": {"dense_and_context": BASE_LR, "hotspot_geometry": BASE_LR * 0.1},
        "routing_audit": "frozen-context field output invariance before hard transforms, relative tolerance 1e-6; random-readout positive control",
        "decision_gates": {
            "20k": "invalid if any frozen-context invariance fails; stop if median F < 0.2",
            "100k": "invalid if invariance fails; debug if any A < 0.1; stop if median F < 0.8; go if R <= 0.90 and Q <= 2; stop if R >= 1.10; otherwise extend only if candidate and baseline median E_V(100)/E_V(80) <= 0.95",
            "300k": "apply invariance, A, F, R, and Q gates; no further extension",
        },
        "source": str(HERE),
        "rl_pinn_checkout": str(RL_PINN_ROOT),
    }


def save_arm_progress(output_root: Path, result: dict[str, Any], row: dict[str, Any]) -> None:
    result["history"].append(row)
    result["latest"] = row
    result["status"] = "ok"
    result["elapsed_sec"] = row["elapsed_sec"]
    arm_dir = output_root / f"seed_{result['seed']}" / result["arm"]
    save_checkpoint(result["env"], arm_dir / f"checkpoint_{row['optimizer_epoch']:06d}.pt", row["optimizer_epoch"])
    result_without_env = {key: value for key, value in result.items() if key != "env"}
    write_json(arm_dir / "summary.json", result_without_env)
    write_json(
        output_root / f"seed_{result['seed']}" / result["arm"] / "progress.json",
        {"seed": result["seed"], "arm": result["arm"], **row},
    )


def run_stage(
    results: list[dict[str, Any]],
    *,
    epoch: int,
    output_root: Path,
    started_by_key: dict[tuple[int, str], float],
) -> list[dict[str, Any]]:
    prior = max((item["optimizer_epoch"] for result in results for item in result["history"]), default=50)
    delta = epoch - prior
    for result in results:
        env = result["env"]
        if delta > 0:
            fit_chunk(env, delta, BASE_LR)
        row = evaluate_arm(
            env,
            arm=result["arm"],
            seed=result["seed"],
            epoch=epoch,
            started=started_by_key[(result["seed"], result["arm"])],
        )
        save_arm_progress(output_root, result, row)
        print(
            f"[seed={result['seed']} {result['arm']}] epoch={epoch} "
            f"pde={row['unweighted_pde_mse']:.6g} E_V={row['potential_rmse_identifiable']:.6g} "
            f"elapsed={row['elapsed_sec'] / 3600:.2f}h",
            flush=True,
        )
    return compare_stage(results, epoch)


def compare_stage(results: list[dict[str, Any]], epoch: int) -> list[dict[str, Any]]:
    at_epoch: dict[tuple[int, str], dict[str, Any]] = {}
    for result in results:
        row = next((item for item in result["history"] if item["optimizer_epoch"] == epoch), None)
        if row is not None:
            at_epoch[(int(result["seed"]), result["arm"])] = row
    blind_rows = [at_epoch[(seed, "state_blind_cap5")] for seed in BLIND_SEEDS if (seed, "state_blind_cap5") in at_epoch]
    floor = min((row["unweighted_pde_mse"] for row in blind_rows), default=None)
    paired = []
    for seed in SEEDS:
        keys = [(seed, arm) for arm in ("dual_context_cap5", "single_matched")]
        if not all(key in at_epoch for key in keys) or floor is None:
            continue
        candidate = at_epoch[(seed, "dual_context_cap5")]
        baseline = at_epoch[(seed, "single_matched")]
        paired.append(
            {
                "seed": seed,
                "candidate_pde_mse": candidate["unweighted_pde_mse"],
                "baseline_pde_mse": baseline["unweighted_pde_mse"],
                "state_blind_floor_L0": floor,
                "state_blind_control_pde_mse_by_seed": {
                    str(control_seed): at_epoch[(control_seed, "state_blind_cap5")]["unweighted_pde_mse"]
                    for control_seed in BLIND_SEEDS
                },
                "context_ablation_pde_mse": candidate.get("context_mean_intervention_pde_mse"),
                "context_ablation_ratio_A": (
                    candidate["context_mean_intervention_pde_mse"] / floor
                    if candidate.get("context_mean_intervention_pde_mse") is not None and floor > 0
                    else None
                ),
                "context_efficacy_F": log_fraction(
                    floor,
                    candidate["unweighted_pde_mse"],
                    baseline["unweighted_pde_mse"],
                ),
                "pde_ratio_Q": candidate["unweighted_pde_mse"] / max(baseline["unweighted_pde_mse"], 1e-15),
                "candidate_E_V": candidate["potential_rmse_identifiable"],
                "baseline_E_V": baseline["potential_rmse_identifiable"],
                "potential_ratio_R": candidate["potential_rmse_identifiable"] / max(
                    baseline["potential_rmse_identifiable"], 1e-15
                ),
                "frozen_context_invariance_passed": candidate.get("routing_audit", {}).get(
                    "frozen_context_invariance", {}
                ).get("passed"),
                "positive_control_passed": candidate.get("routing_audit", {}).get("positive_control", {}).get(
                    "passed"
                ),
                "fraction_patch_coefficients_near_cap": candidate.get("patch_cap", {}).get(
                    "fraction_patch_coefficients_near_cap"
                ),
                "fraction_neurons_both_hotspots_used_10pct": candidate.get(
                    "fraction_neurons_both_hotspots_used_10pct"
                ),
            }
        )
    f_values = [row["context_efficacy_F"] for row in paired if row["context_efficacy_F"] is not None]
    return {
        "epoch": epoch,
        "state_blind_floor_L0": floor,
        "paired_seeds": paired,
        "median_context_efficacy_F": statistics.median(f_values) if f_values else None,
        "median_pde_ratio_Q": statistics.median(row["pde_ratio_Q"] for row in paired) if paired else None,
        "median_potential_ratio_R": statistics.median(row["potential_ratio_R"] for row in paired) if paired else None,
        "median_candidate_E_V_100_over_80": None,
        "median_baseline_E_V_100_over_80": None,
    }


def all_routing_checks_pass(stage: dict[str, Any]) -> bool:
    paired = stage["paired_seeds"]
    return len(paired) == len(SEEDS) and all(
        row["frozen_context_invariance_passed"] is True and row["positive_control_passed"] is True
        for row in paired
    )


def annotate_trend(at80: dict[str, Any], at100: dict[str, Any]) -> None:
    ratios_candidate = [
        row100["candidate_E_V"] / max(row80["candidate_E_V"], 1e-15)
        for row80, row100 in zip(at80["paired_seeds"], at100["paired_seeds"])
    ]
    ratios_baseline = [
        row100["baseline_E_V"] / max(row80["baseline_E_V"], 1e-15)
        for row80, row100 in zip(at80["paired_seeds"], at100["paired_seeds"])
    ]
    at100["candidate_E_V_ratios_100_over_80_by_seed"] = ratios_candidate
    at100["baseline_E_V_ratios_100_over_80_by_seed"] = ratios_baseline
    at100["median_candidate_E_V_100_over_80"] = statistics.median(ratios_candidate) if ratios_candidate else None
    at100["median_baseline_E_V_100_over_80"] = statistics.median(ratios_baseline) if ratios_baseline else None


def decision_at_100(at100: dict[str, Any]) -> str:
    if not all_routing_checks_pass(at100):
        return "INVALID_ROUTING_AUDIT_AT_100K"
    if any(row["context_ablation_ratio_A"] is None or row["context_ablation_ratio_A"] < 0.1 for row in at100["paired_seeds"]):
        return "DEBUG_STATE_BLIND_FLOOR_AT_100K"
    f = at100["median_context_efficacy_F"]
    if f is None:
        return "INVALID_CONTEXT_FLOOR_COMPARISON_AT_100K"
    if f < 0.8:
        return "STOP_AT_100K_WEAK_CONTEXT_EFFICACY"
    r = at100["median_potential_ratio_R"]
    q = at100["median_pde_ratio_Q"]
    if r is not None and q is not None and r <= 0.90 and q <= 2.0:
        return "GO_AT_100K"
    if r is not None and r >= 1.10:
        return "STOP_AT_100K_POTENTIAL_ERROR"
    trend_c = at100["median_candidate_E_V_100_over_80"]
    trend_b = at100["median_baseline_E_V_100_over_80"]
    if trend_c is not None and trend_b is not None and trend_c <= 0.95 and trend_b <= 0.95:
        return "EXTEND_TO_300K"
    return "STOP_AT_100K_NOT_IMPROVING"


def decision_at_300(at300: dict[str, Any]) -> str:
    if not all_routing_checks_pass(at300):
        return "INVALID_ROUTING_AUDIT_AT_300K"
    if any(row["context_ablation_ratio_A"] is None or row["context_ablation_ratio_A"] < 0.1 for row in at300["paired_seeds"]):
        return "DEBUG_STATE_BLIND_FLOOR_AT_300K"
    f = at300["median_context_efficacy_F"]
    if f is None or f < 0.8:
        return "STOP_AT_300K_WEAK_CONTEXT_EFFICACY"
    r = at300["median_potential_ratio_R"]
    q = at300["median_pde_ratio_Q"]
    if r is not None and q is not None and r <= 0.90 and q <= 2.0:
        return "GO_AT_300K"
    if r is not None and r >= 1.10:
        return "STOP_AT_300K_POTENTIAL_ERROR"
    return "STOP_AT_300K"


def finish(output_root: Path, config: dict[str, Any], results: list[dict[str, Any]], stages: list[dict[str, Any]], decision: str) -> None:
    clean_results = []
    for result in results:
        clean_results.append({key: value for key, value in result.items() if key != "env"})
    payload = {
        "config": config,
        "status": "ok" if all(row["status"] == "ok" for row in clean_results) else "failed",
        "decision": decision,
        "stage_comparisons": stages,
        "results": clean_results,
    }
    write_json(output_root / "summary.json", payload)
    write_json(output_root / "decision.json", {"decision": decision, "stage_comparisons": stages})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--stop-after", choices=("100k", "300k"), default="300k")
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
        seed=SEEDS[0], cinns_path=str(RL_PINN_ROOT), device=device, patch_amplitude=PATCH_AMPLITUDE
    )
    candidate_count = count_parameters(count_env)
    baseline_width, baseline_count = matched_width(candidate_count)
    if abs(candidate_count - baseline_count) / candidate_count > 0.03:
        raise ValueError("candidate and baseline parameter counts do not match within 3 percent")
    config = make_config(device, candidate_count, baseline_width, baseline_count)
    write_json(output_root / "config.json", config)
    static_checks = source_audit()
    config["static_source_audit"] = static_checks
    if not all(value is True for value in static_checks.values() if isinstance(value, bool)):
        raise RuntimeError(f"static context-routing source audit failed: {static_checks}")
    write_json(output_root / "config.json", config)
    print(json.dumps(config, indent=2), flush=True)

    results: list[dict[str, Any]] = []
    started_by_key: dict[tuple[int, str], float] = {}
    try:
        for seed in SEEDS:
            for arm in ("dual_context_cap5", "single_matched"):
                seed_everything(seed)
                started = time.time()
                env = make_env(arm, seed, baseline_width, device)
                if count_parameters(env) != (candidate_count if arm == "dual_context_cap5" else baseline_count):
                    raise RuntimeError(f"parameter-count mismatch in {arm}, seed={seed}")
                result = {
                    "seed": seed,
                    "arm": arm,
                    "status": "running",
                    "device": str(device),
                    "trainable_parameters": count_parameters(env),
                    "parameter_breakdown": breakdown_for_arm(env),
                    "requested_epochs": 300_000,
                    "history": [],
                    "env": env,
                }
                started_by_key[(seed, arm)] = started
                results.append(result)

        for seed in BLIND_SEEDS:
            seed_everything(seed)
            arm = "state_blind_cap5"
            started = time.time()
            env = make_env(arm, seed, baseline_width, device)
            result = {
                "seed": seed,
                "arm": arm,
                "status": "running",
                "device": str(device),
                "trainable_parameters": count_parameters(env),
                "parameter_breakdown": breakdown_for_arm(env),
                "requested_epochs": 300_000,
                "history": [],
                "env": env,
            }
            started_by_key[(seed, arm)] = started
            results.append(result)

        # Reproduce the repository's 50-epoch warm-up before all measured stages.
        for result in results:
            env = result["env"]
            env.reset()
            row = evaluate_arm(
                env,
                arm=result["arm"],
                seed=result["seed"],
                epoch=50,
                started=started_by_key[(result["seed"], result["arm"])],
            )
            save_arm_progress(output_root, result, row)
            print(f"[seed={result['seed']} {result['arm']}] epoch=50 pde={row['unweighted_pde_mse']:.6g}", flush=True)

        stages = []
        at20 = run_stage(results, epoch=20_000, output_root=output_root, started_by_key=started_by_key)
        stages.append(at20)
        if not all_routing_checks_pass(at20):
            decision = "INVALID_ROUTING_AUDIT_AT_20K"
            finish(output_root, config, results, stages, decision)
            print(f"Decision: {decision}", flush=True)
            return 0
        f20 = at20["median_context_efficacy_F"]
        if f20 is None:
            decision = "INVALID_CONTEXT_FLOOR_COMPARISON_AT_20K"
            finish(output_root, config, results, stages, decision)
            print(f"Decision: {decision}", flush=True)
            return 0
        if f20 < 0.2:
            decision = "STOP_AT_20K_WEAK_CONTEXT_EFFICACY"
            finish(output_root, config, results, stages, decision)
            print(f"Decision: {decision}; F={f20:.6g}", flush=True)
            return 0

        at80 = run_stage(results, epoch=80_000, output_root=output_root, started_by_key=started_by_key)
        stages.append(at80)
        at100 = run_stage(results, epoch=100_000, output_root=output_root, started_by_key=started_by_key)
        annotate_trend(at80, at100)
        stages.append(at100)
        decision = decision_at_100(at100)
        if decision == "EXTEND_TO_300K":
            if args.stop_after != "300k":
                decision = "EXTEND_RECOMMENDED_BUT_STOP_AFTER_100K_BY_FLAG"
            else:
                at300 = run_stage(results, epoch=300_000, output_root=output_root, started_by_key=started_by_key)
                stages.append(at300)
                decision = decision_at_300(at300)
        finish(output_root, config, results, stages, decision)
        print(f"Decision: {decision}; stage={stages[-1]['epoch']}", flush=True)
    except Exception as exc:
        clean_results = []
        for result in results:
            clean = {key: value for key, value in result.items() if key != "env"}
            if clean["status"] == "running":
                clean["status"] = "failed"
                clean["error"] = repr(exc)
                clean["traceback"] = traceback.format_exc()
            clean_results.append(clean)
        write_json(
            output_root / "summary.json",
            {"config": config, "status": "failed", "error": repr(exc), "traceback": traceback.format_exc(), "results": clean_results},
        )
        print(f"FAILED: {exc!r}", flush=True)
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
