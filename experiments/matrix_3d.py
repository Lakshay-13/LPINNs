"""Hard-initial-condition benchmark on the local NeXDE runtime."""

import math
from pathlib import Path

import benchmark_nexde_hard_ic as pilot
import nexde
import numpy as np
from matrix_gates import FOURIER, NEW, AdaptiveMLP
from nexde import (
    FourierGatedMLP,
    Term,
    Trainer,
    field,
    left,
    linear,
    residual_values,
    right,
)
from nexde_periodic_ic import PeriodicInitialMixin

c, adapter, physics = pilot.campaign, pilot.other, pilot.fourier
KS = "kuramoto_sivashinsky_3d"
RAR = "rar_pinn"
GPINN = "gpinn"
METHODS = (*c.METHODS, *NEW)


class LoggedTrainer(Trainer):
    """Read loss components from NeXDE's own training groups on eager NumPy."""

    def _loss_and_gradient(self, parameters, weights=None, *, distributed=True):
        if self.compiled or self.model.coefficient_names or self._distributed_loss_gradient:
            raise RuntimeError("The campaign requires local eager NeXDE with no external coefficients")
        parts = {}
        contributions = []
        for group in self.groups:
            if len(group.terms) != 1:
                raise ValueError("Expected distinct derivative plans for each loss term")
            term = self.terms[group.terms[0].weight_index]
            loss, gradient = group.loss_and_gradient(parameters, None, weights)
            parts[term.name] = float(loss) / term.weight
            contributions.append((loss, gradient))
        extra = self.penalty(parameters)
        if extra is not None:
            parts["gate"] = float(extra[0])
            contributions.append(extra)
        self.parts = parts
        losses, gradients = zip(*contributions)
        return sum(losses), tuple(sum(blocks) for blocks in zip(*gradients, strict=True))

    def penalty(self, parameters):
        if self.model.method in ("double_gaussian_k2", "nonlinear_hotspot_shape"):
            return self.model.regularization_and_gradient(parameters, self.terms[0].points)
        return None


def build_model(job, ref):
    eq, method, seed = job["equation"], job["method"], job["seed"]
    if method not in METHODS:
        raise ValueError(method)
    c.seed_worker(seed)
    mean, scale, dim = c._output_statistics(ref, eq)
    low = np.array([0, 0, 0, ref["times"][0]], dtype=np.float32)
    high = np.array([ref["extent"]] * 3 + [ref["times"][-1]], dtype=np.float32)
    initial = ref["fields"][0]
    channels = initial.shape[-1]
    # Keep the original seeded backbone for every method. Only NeXDE trains it.
    base = c.GatePINN(eq, method, low, high, mean, scale, dim)
    params = adapter._model_parameters_from_torch(base, *adapter._torch_parameter_layout(base))
    options = {"parameters": params, "device": "cpu", "dtype": "float32", "seed": seed}
    if method in NEW:
        family = AdaptiveMLP
        options = {"backbone": params, "method": method, "seed": seed}
    elif method == FOURIER:
        family = FourierGatedMLP
        options.update(
            context_width=32,
            spatial_axes=(0, 1, 2),
            spatial_bounds=((-1.0, 1.0),) * 3,
            harmonics=c.FOURIER_HARMONICS,
        )
    else:
        family = adapter._build_extensions(Path(nexde.__file__).parents[1])[0]
        options.update(method=method)

    class Hard(PeriodicInitialMixin, family):
        pass

    model = Hard((4, 16, 16, dim), initial_grid=(initial - mean[:channels]) / scale[:channels], **options)
    model.method = method
    return model, low, high


def ks_residual(u, extent, duration, count, uniform):
    """APEBench KS has pure fourth derivatives and a centered gradient square.

    One time per cloud. Only uniform spatial points estimate the instantaneous
    mean, including for RAR. The mean is constant in spatial derivatives.
    """
    s = 2.0 / extent
    lap = sum(u.d(i, i) for i in range(3)) * s**2
    fourth = sum(u.d(i, i, i, i) for i in range(3)) * s**4
    energy = 0.5 * s**2 * sum(u.d(i) ** 2 for i in range(3))
    local = u.d(3) * (2.0 / duration) + lap + fourth + energy
    weights = np.zeros((count, count), dtype=np.float32)
    weights[:, -uniform:] = 1.0 / uniform
    return local - linear(energy, weights), local


class SpatialProblem:
    def __init__(self, job):
        self.job = job
        self.eq, self.method = job["equation"], job["method"]
        self.ref = c._load_reference(self.eq, job["seed"])
        model, self.low, self.high = build_model(job, self.ref)
        self.rngs = {
            key: np.random.default_rng(job["seed"] ^ code)
            for key, code in [("pde", 0x31415926), ("periodic", 0xC0FFEE), ("rar", 0xBEEFBEEF)]
        }
        self.anchors = None
        self.scale = c._loss_scales(self.ref, self.eq)
        self.mean, self.std, dim = c._output_statistics(self.ref, self.eq)
        self.fields = [field(i) for i in range(dim)]
        self.periodic = tuple((left(f) - right(f)) / math.sqrt(dim) for f in self.fields)
        self.fixed = self.expressions(c.DOMAIN_BATCH, c.DOMAIN_BATCH)
        self.refined = (
            self.expressions(c.DOMAIN_BATCH, c.DOMAIN_BATCH // 2) if self.eq == KS else self.fixed
        )
        self.trainer = LoggedTrainer(model, self.sample(), lr=c.LEARNING_RATE, compile=False)
        self.check()

    def expressions(self, count, uniform):
        extent, duration = float(self.high[0]), float(self.high[3] - self.low[3])
        if self.eq == KS:
            value = float(self.mean[0]) + float(self.std[0]) * self.fields[0]
            eq, local = ks_residual(value, extent, duration, count, uniform)
            pde, local = (eq / float(self.scale[0]),), (local / float(self.scale[0]),)
        else:
            raw = physics._equation_residuals(self.eq, self.fields, self.mean, self.std, extent, duration)
            pde = local = tuple(
                r / (float(s) * math.sqrt(len(raw))) for r, s in zip(raw, self.scale, strict=True)
            )
        grad = (
            tuple(r.d(i) * (2 / extent / math.sqrt(3)) for r in local for i in range(3))
            if self.method == GPINN
            else ()
        )
        return pde, grad

    def points(self, rng, n):
        p = c._unit_random(rng, n, self.low, self.high)
        if self.eq == KS:
            p[:, 3] = p[0, 3]
        return physics._normalized(p, self.low, self.high)

    def sample(self):
        points = self.points(self.rngs["pde"], c.DOMAIN_BATCH)
        pde, grad = self.fixed
        if self.anchors is not None:
            k = c.DOMAIN_BATCH // 2
            width = 3 if self.eq == KS else 4
            ids = self.rngs["rar"].integers(len(self.anchors), size=k)
            points[:k, :width] = self.anchors[ids, :width]
            pde, grad = self.refined
        pair = c._periodic_pairs(self.rngs["periodic"], c.PERIODIC_BATCH_PER_FACE, self.low, self.high)
        cloud = physics._normalized(np.concatenate(pair), self.low, self.high)
        terms = [
            Term(points, pde, name="pde"),
            Term(cloud, self.periodic, weight=10.0, name="periodic", paired=True),
        ]
        if grad:
            terms.append(Term(points, grad, name="grad"))
        return terms

    def step(self):
        trainer = self.trainer
        if trainer.iteration:
            trainer.replace_terms(self.sample())
        total = float(trainer.step())
        loss = trainer.parts
        gate, grad = loss.get("gate", 0.0), loss.get("grad", 0.0)
        if not np.isclose(total, loss["pde"] + 10 * loss["periodic"] + gate + grad, rtol=2e-5, atol=1e-7):
            raise ValueError(f"Objective discrepancy {total}, {loss}")
        if self.method == RAR and trainer.iteration % c.RAR_REFRESH_EVERY == 0:
            candidates = self.points(self.rngs["rar"], c.RAR_CANDIDATES)
            expr, _ = self.expressions(len(candidates), len(candidates))
            residual = residual_values(trainer.model, candidates, expr)
            scores = np.mean(np.square(residual), axis=0)
            self.anchors = candidates[np.argpartition(scores, -c.RAR_ANCHORS)[-c.RAR_ANCHORS :]].copy()
        return (trainer.iteration, total, loss["pde"], loss["periodic"], 0.0, gate, grad)

    def check(self):
        self.initial_error = pilot.check_initial(self.trainer.model, self.ref, self.eq)

    def validate(self):
        model = self.trainer.model
        metrics = physics._evaluate_nexde(model, self.ref, self.mean, self.std, self.low, self.high)
        metrics.update(optimizer_step=self.trainer.iteration, max_initial_error=self.initial_error)
        if self.eq == "compressible_ns_3d":
            axis = np.arange(8, dtype=np.float32) * 0.25 - 1
            x = np.stack(
                np.meshgrid(axis, axis, axis, np.linspace(-0.9, 1, 20, dtype=np.float32), indexing="ij"), -1
            )
            y = model.predict(x.reshape(-1, 4)) * self.std + self.mean
            for i, label in enumerate(("density", "pressure")):
                metrics[f"minimum_{label}"] = float(np.min(y[:, i]))
                metrics[f"nonpositive_{label}_fraction"] = float(np.mean(y[:, i] <= 0))
        return metrics
