"""Cross-check the archived NeXDE checkpoints and diagnose KS references."""
from pathlib import Path
import json
import sys
import csv
import os

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np


def ks_check(field, dt, extent):
    """Compare centered temporal differences with two spectral RHS definitions."""
    n = field.shape[1]
    q = np.fft.fftfreq(n) * n
    modes = np.meshgrid(q, q, q, indexing="ij")
    k = [i * (2 * np.pi / extent) for i in modes]
    # Exponax 0.1.0 uses an inclusive cutoff of (2/3)*(n/2)-1 per axis.
    mask = np.maximum.reduce([np.abs(i) for i in modes]) <= n / 3 - 1
    k2 = sum(i**2 for i in k)
    k4 = sum(i**4 for i in k)
    axes = (1, 2, 3)
    u = field.astype(float)
    derivative = (u[2:] - u[:-2]) / (2 * dt)
    fft = np.fft.fftn(u[1:-1], axes=axes)
    def transform(hat):
        return np.fft.ifftn(hat, axes=axes).real

    grad = 0.5 * sum(transform(1j * axis * fft * mask)**2 for axis in k)
    mean = grad.mean(axes, keepdims=True)
    gen = transform(fft * (k2 - k4)) - grad + mean
    other = transform(fft * (k2 - k2**2)) - grad
    def rms(x):
        return np.mean(x**2)**.5

    return dict(time_rms=rms(derivative), generator_rms=rms(derivative-gen),
                training_form_rms=rms(derivative-other), mean_term=float(mean.mean()),
                mixed_derivatives_rms=rms(transform(fft * (k2**2-k4))),
                reference_mean_change=float(abs(u.mean(axes)[-1] - u.mean(axes)[0])))


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(root, out):
    runtime = root / "runtime"
    sys.path.insert(0, str(runtime))
    import run_nexde_hard_ic as runner
    import benchmark_nexde_hard_ic as pilot
    c = runner.c
    probes = []
    checks = []
    for f in sorted(root.glob("*/*/seed_*/summary.json")):
        doc = json.loads(f.read_text())
        eq, method, seed = doc["equation"], doc["method"], doc["seed"]
        ref = c._load_reference(eq, seed)
        if eq == "kuramoto_sivashinsky_3d" and method == "vanilla_pinn":
            probes.append(dict(seed=seed, **ks_check(ref["fields"][..., 0], float(ref["times"][1]), ref["extent"])))
        rngs = {}
        trainer, sample, version = pilot._build(eq, method, seed, ref, True, runtime, sampler=rngs)
        job = dict(equation=eq, method=method, seed=seed)
        identity = runner.identity(job, Path(ref["path"]), version)
        _, records = runner.restore(f.parent / "checkpoint_001000000.npz", trainer, rngs, identity)
        assert trainer.iteration == 1000000
        assert len(records) == 100 and records[-1] == doc["final_metrics"]
        initial = pilot.check_initial(trainer.model, ref, eq)
        result = runner.validate(trainer.model, ref, eq, trainer.iteration)
        delta = abs(result["rmse"] - doc["final_metrics"]["rmse"])
        assert delta < 1e-7 and abs(initial - doc["max_initial_error"]) < 1e-7
        # Held-out face pairs with matching tangential coordinates. Derivatives
        # are taken with respect to the same normalized input on each face.
        rng = np.random.default_rng(seed)
        errors, slopes = [], []
        for axis in range(3):
            x = rng.uniform(-1, 1, (64, 4)).astype("f4")
            pair = np.vstack((x, x))
            pair[:64, axis], pair[64:, axis] = -1., 1.
            pred = trainer.model.derivatives(pair, [(), (axis,)])
            for key, accum in (((), errors), ((axis,), slopes)):
                z = pred[key][:, :ref["fields"].shape[-1]].astype(float)
                accum.append((z[:64] - z[64:]) ** 2)
        # Never update weights. Use fresh, identical points for both methods.
        for idx, name in enumerate(("pde", "periodic", "initial")):
            rngs[name].bit_generator.state = np.random.default_rng(seed + 840023 + idx).bit_generator.state
        held = []
        for _ in range(32):
            trainer.replace_terms(sample())
            held.append(trainer._measure_terms(trainer.terms))
        pde, periodic = np.mean(held, axis=0, dtype=np.float64)
        minimum = [None, None]
        if eq == "compressible_ns_3d":
            axis = np.arange(0, 32, 4, dtype=np.float32) / 16 - 1
            points = np.stack(np.meshgrid(axis, axis, axis, 2 * ref["times"][1:] - 1,
                                          indexing="ij"), axis=-1).reshape(-1, 4)
            mean, scale, _ = c._output_statistics(ref, eq)
            pred = np.concatenate([trainer.model.predict(block) for block in np.split(points, 20)])
            minimum = (pred * scale + mean).min(axis=0)[:2]
        checks.append(dict(**job, max_t0_error=initial, replay_error=delta,
                           min_density=minimum[0], min_pressure=minimum[1],
                           unseen_pde=pde, unseen_periodic=periodic, unseen_objective=pde + 10*periodic,
                           value_face_rms=np.sqrt(np.mean(errors)), slope_face_rms=np.sqrt(np.mean(slopes))))
        if len(checks) % 10 == 0:
            print("reloaded", len(checks), "max delta", max(r["replay_error"] for r in checks), flush=True)
    assert len(checks) == 100
    save(out / "nexde_reload.csv", checks)
    save(out / "ks_diagnostic.csv", probes)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
