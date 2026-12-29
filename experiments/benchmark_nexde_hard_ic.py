"""Short paired NeXDE throughput pilot for the five-equation 3D campaign.

Run with --workers 8 --steps 400 --warmup 20 --repeats 2 in the campaign
workspace. Requires the local complex_3d_gate_campaign module, both NeXDE
3D adapters, the NeXDE checkout with FourierGatedMLP, and the local reference
trajectories. Output snapshots are for the pilot only, without sampler state.
"""

import argparse
import json
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

import complex_3d_gate_campaign as campaign
import nexde_3d_campaign_adapter as other
import nexde_3d_fourier_adapter as fourier
from nexde_periodic_ic import PeriodicInitialMixin


METHODS = ("vanilla_pinn", "fourier_nonlinear_hotspot")


def _initialize(barrier):
    global _barrier
    _barrier = barrier


def _build(equation, method, seed, reference, hard, source, *, sampler=None):
    """Fresh matching initial parameters and independent RNG streams for each pair."""
    Fourier, Term, Trainer, field, left, right, _, version = fourier._nexde_modules(source)
    campaign.seed_worker(seed)
    mean, scale, dim = campaign._output_statistics(reference, equation)
    residual_scale = campaign._loss_scales(reference, equation)
    low = np.asarray([0, 0, 0, reference["times"][0]], dtype=np.float32)
    high = np.asarray([reference["extent"]] * 3 + [reference["times"][-1]], dtype=np.float32)
    base = campaign.GatePINN(equation, method, low, high, mean, scale, dim)
    params = other._model_parameters_from_torch(base, *other._torch_parameter_layout(base))
    options = dict(parameters=params, device="cpu", dtype="float32")
    if method == "vanilla_pinn":
        Model, Trainer, *_ = other._build_extensions(source)
        options.update(method=method, seed=seed)
    else:
        Model = Fourier
        options.update(context_width=campaign.CONTEXT_WIDTH, spatial_axes=(0, 1, 2),
                       spatial_bounds=((-1.0, 1.0),) * 3, harmonics=campaign.FOURIER_HARMONICS)
    if hard:
        class Constrained(PeriodicInitialMixin, Model):
            pass

        Model = Constrained
        initial = reference["fields"][0]
        c = initial.shape[-1]
        options.update(initial_grid=(initial - mean[:c]) / scale[:c])
    model = Model((4, campaign.HIDDEN_WIDTH, campaign.HIDDEN_WIDTH, dim), **options)
    pde_rng, ic_rng, bc_rng = [np.random.default_rng(seed ^ mask)
                               for mask in (0x31415926, 0x27182818, 0xC0FFEE)]
    if sampler is not None:
        sampler.update(pde=pde_rng, periodic=bc_rng, initial=ic_rng)
    job = dict(method=method, equation=equation, seed=seed)

    def sample():
        if not hard:
            batch = fourier._sample_batches(job, reference, pde_rng, ic_rng, bc_rng, low, high)
            return fourier._terms(Term, field, left, right, job, reference, batch, mean, scale,
                                  residual_scale, low, high)
        points = campaign._unit_random(pde_rng, campaign.DOMAIN_BATCH, low, high)
        pair = campaign._periodic_pairs(bc_rng, campaign.PERIODIC_BATCH_PER_FACE, low, high)
        fields = [field(i) for i in range(dim)]
        residuals = fourier._equation_residuals(equation, fields, mean, scale, reference["extent"],
                                                float(high[3] - low[3]))
        pde = tuple(r / (float(s) * math.sqrt(len(residuals)))
                    for r, s in zip(residuals, residual_scale, strict=True))
        periodic = tuple((left(f) - right(f)) / math.sqrt(dim) for f in fields)
        return (Term(fourier._normalized(points, low, high), pde, name="pde"),
                Term(fourier._normalized(np.concatenate(pair), low, high), periodic,
                     weight=10.0, name="periodic", paired=True))

    trainer = Trainer(model, sample(), lr=campaign.LEARNING_RATE, betas=(0.9, 0.999),
                      epsilon=1.0e-8, optimizer="adam", compile=False)
    return trainer, sample, version


def check_initial(model, reference, equation):
    """Compare every physical channel at all 32^3 original nodes, in physical units."""
    mean, scale, _ = campaign._output_statistics(reference, equation)
    initial = reference["fields"][0]
    n, c = initial.shape[0], initial.shape[-1]
    axis = np.arange(n, dtype=np.float32) * (2 / n) - 1
    xyz = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    coords = np.column_stack((xyz, -np.ones(len(xyz), dtype=np.float32)))
    values = np.concatenate([model.predict(coords[i:i+256])[:, :c] for i in range(0, len(coords), 256)])
    actual = values.reshape(initial.shape) * scale[:c] + mean[:c]
    np.testing.assert_allclose(actual, initial, atol=2e-6, rtol=2e-6)
    return float(np.max(np.abs(actual - initial)))


def _worker(out, equation, method, seed, hard, repeat, steps, warmup, source):
    try:
        reference = campaign._load_reference(equation, seed)
        trainer, sample, version = _build(equation, method, seed, reference, hard, source)
        model = trainer.model
        history = np.empty(warmup + steps, dtype=campaign.HISTORY_DTYPE)
        for i in range(len(history)):
            if i == warmup:
                model.backend.synchronize()
                _barrier.wait(timeout=120)
                start = time.perf_counter()
            if i:
                trainer.replace_terms(sample())
            metrics = trainer._measure_terms(trainer.terms)
            total = float(trainer.step())
            pde, bc = float(metrics[0]), float(metrics[-1])
            ic = 0.0 if hard else float(metrics[1])
            if not math.isfinite(total):
                raise FloatingPointError(f"Non-finite loss at {i+1} for {equation}/{method}/{seed}")
            history[i] = (i+1, total, pde, bc, ic, 0.0, 0.0)
        model.backend.synchronize()
        end = time.perf_counter()
        _barrier.wait(timeout=180)
        expected = history["pde_loss"] + 10*(history["periodic_loss"] + history["initial_loss"])
        np.testing.assert_allclose(history["total_loss"], expected, rtol=2e-5, atol=1e-6)
        if not all(np.isfinite(p).all() for p in model.host_parameters()):
            raise FloatingPointError("Non-finite model weights")
        max_error = check_initial(model, reference, equation) if hard else None
        tag = "hard" if hard else "soft"
        name = f"{equation}_{method}_{seed}_{tag}_{repeat}"
        path = out / (name + ".npz")
        # Save raw weights, Adam moments, history and reference provenance together.
        arrays = {f"{key}_{j}": a for key, values in
                  (("parameter", model.host_parameters()), ("m", trainer.m), ("v", trainer.v))
                  for j, a in enumerate(values)}
        with path.open("xb") as stream:
            np.savez(stream, history=history, reference=reference["path"], method=method,
                     equation=equation, seed=seed, constraint=tag, step=trainer.iteration, **arrays)
        return dict(equation=equation, method=method, seed=seed, constraint=tag, repeat=repeat,
                    start=start, end=end, steps=steps, warmup=warmup, version=version,
                    max_initial_error=max_error, path=path.name, rate=steps/(end-start))
    except BaseException:
        _barrier.abort()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument("--nexde-source", type=Path, default=campaign.DEFAULT_NEXDE_SOURCE)
    args = parser.parse_args()
    if not 1 <= args.steps <= 1000 or not 1 <= args.warmup <= 100:
        parser.error("Pilot accepts 1–1000 timed steps and 1–100 warmup steps")
    seeds = campaign.SEEDS[:args.workers]
    for equation in campaign.EQUATIONS:
        for seed in seeds:
            if not campaign.reference_path(equation, seed).is_file():
                raise FileNotFoundError(campaign.reference_path(equation, seed))
    out = campaign.PROJECT_ROOT / datetime.now().strftime("hard_ic_pilot_%Y%m%d_%H%M%S")
    out.mkdir(exist_ok=False)
    print(out, flush=True)
    context = mp.get_context("spawn")
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context, initializer=_initialize,
                             initargs=(context.Barrier(args.workers),)) as pool:
        for repeat in range(args.repeats):
            for i, equation in enumerate(campaign.EQUATIONS):
                for j, method in enumerate(METHODS):
                    first = bool((i + j + repeat) % 2)
                    for hard in (first, not first):
                        jobs = [pool.submit(_worker, out, equation, method, seed, hard, repeat,
                                            args.steps, args.warmup, args.nexde_source) for seed in seeds]
                        wave = [job.result() for job in jobs]
                        rows.extend(wave)
                        campaign.atomic_json(out / "timings.json", rows)
                        elapsed = max(w["end"] for w in wave) - min(w["start"] for w in wave)
                        print(repeat, equation, method, wave[0]["constraint"],
                              round(len(seeds)*args.steps/elapsed, 2), "combined steps/s", flush=True)
    for hard in ("soft", "hard"):
        seconds = sum(r["end"] - r["start"] for r in rows if r["constraint"] == hard)
        worker_seconds = seconds / (args.repeats * len(seeds) * args.steps)
        days = worker_seconds * 10 * 1e6 / (args.workers * 86400)
        print(hard, "100-job pooled extrapolation (days, training only)", round(days, 3))


if __name__ == "__main__":
    main()
