#!/usr/bin/env python3
"""Run matched 10-seed follow-ups for three localization ideas."""

from __future__ import annotations

import argparse
import fcntl
import json
import signal
from pathlib import Path
from typing import Any

import localization_gate_ideas as ideas
import paired_gaussian_sigmoid_rlpinn as paired
import run_three_way_hotspot_campaign as campaign


LOCALISATION_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = LOCALISATION_ROOT / "repro_runs" / "localization_gate_ideas_10seed_3m_20261017"
HISTORICAL_HOTSPOT_ROOT = LOCALISATION_ROOT / "repro_runs" / "three_way_hotspot_shape_10seed_20261013"

campaign.METHODS = ideas.METHODS
campaign.EXPERIMENT_NAME = "matched 10-seed localization gate follow-up ideas"
campaign.CONFIG_OVERRIDES = {
    "design": {
        "overlap_allowed_k2": "bounded two-Gaussian gate; centers initialize with the previous 0.60-domain gap, then may approach or coincide",
        "inverse_gaussian_flanks": "bounded Gaussian envelope multiplied by one minus a narrower Gaussian, normalized to unit peak",
        "inverse_gaussian_control": "same learnable Gaussian envelope without the inverse-Gaussian notch",
        "nonlinear_fourier": "existing tanh-sigmoid hotspot gate with zero-initialized first/second harmonic features",
        "nonlinear_local_prominence": "existing tanh-sigmoid hotspot gate with local interior peak/trough prominence objective",
        "nonlinear_fourier_plus_prominence": "combined Fourier features and local prominence objective",
    },
    "targets": "all six field networks and the global potential network V",
    "seed_and_milestone_source": str(paired.DEFAULT_OUT),
    "historical_hotspot_controls_read_only": str(HISTORICAL_HOTSPOT_ROOT),
    "loss_history": {
        "cadence": "every optimizer epoch",
        "file_per_seed": "loss_history.bin",
        "format": "12-byte records: int32 optimizer_epoch, float32 train_loss, float32 valid_loss",
        "durability": "append and fsync after warmup, rate probe, and each 10k-or-milestone checkpoint chunk; truncate only records beyond the restored checkpoint on resume",
    },
}


def _historical_control_summary(seeds: list[int]) -> dict[str, Any]:
    config_path = HISTORICAL_HOTSPOT_ROOT / "config.json"
    summary_path = HISTORICAL_HOTSPOT_ROOT / "summary.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "completed" or config.get("seeds") != seeds:
        raise RuntimeError("The matched historical hotspot comparison is not complete for these exact seeds.")
    methods = (
        paired.BOUNDED_SINGLE_GAUSSIAN_METHOD,
        paired.BOUNDED_DOUBLE_GAUSSIAN_METHOD,
        paired.HOTSPOT_SHAPE_METHOD,
    )
    result: dict[str, Any] = {}
    for epoch in paired.MILESTONES:
        by_method = {}
        for method in methods:
            rows = []
            for seed in seeds:
                path = HISTORICAL_HOTSPOT_ROOT / method / f"seed_{seed}" / "summary.json"
                history = json.loads(path.read_text(encoding="utf-8")).get("history", [])
                row = next((item for item in history if int(item.get("optimizer_epoch", -1)) == epoch), None)
                if row is None:
                    raise RuntimeError(f"Missing historical control at {method}, seed={seed}, epoch={epoch}")
                rows.append({
                    "seed": seed,
                    "legacy_validation_current_unweighted_mse": row.get("legacy_validation_current_unweighted_mse"),
                    "legacy_validation_best_unweighted_mse": row.get("legacy_validation_best_unweighted_mse"),
                    "potential_current_rmse_100pt_0_to_1p8": row.get("potential_current_rmse_100pt_0_to_1p8"),
                    "potential_best_rmse_100pt_0_to_1p8": row.get("potential_best_rmse_100pt_0_to_1p8"),
                })
            by_method[method] = {"n": len(rows), "per_seed": rows}
        result[str(epoch)] = by_method
    return {"source": str(HISTORICAL_HOTSPOT_ROOT), "read_only": True, "stages": result}


_base_build_comparison = campaign.build_comparison


def build_comparison(root: Path, seeds: list[int]) -> dict[str, Any]:
    result = _base_build_comparison(root, seeds)
    result["additional_historical_controls_read_only"] = _historical_control_summary(seeds)
    result["loss_history_schema"] = {
        "path_per_seed": "<method>/seed_<seed>/loss_history.bin",
        "dtype": "[('optimizer_epoch','<i4'),('train_loss','<f4'),('valid_loss','<f4')]",
        "records_per_epoch": True,
    }
    return result


campaign.build_comparison = build_comparison


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--workers", type=int, default=campaign.MAX_WORKERS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= campaign.MAX_WORKERS:
        raise ValueError(f"workers must be between 1 and {campaign.MAX_WORKERS}")
    lock_dir = Path.home() / "Library" / "Application Support" / "MTP Localization Gate Ideas"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / "controller.lock").open("a+") as lock_handle:
        try:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another localization-gate-ideas controller is already active") from exc
        signal.signal(signal.SIGTERM, campaign.request_stop)
        signal.signal(signal.SIGINT, campaign.request_stop)
        return campaign.run_campaign(args.output_root.resolve(), args.workers, args.resume)


if __name__ == "__main__":
    raise SystemExit(main())
