"""HOLO as a coupled NeXDE model: six independent fields and shared V(phi)."""

import itertools
import math

import numpy as np
from matrix_3d import GPINN, METHODS, RAR, LoggedTrainer, c
from matrix_gates import FOURIER, Ops, Tape, gate_init, sigmoid
from nexde import FourierGatedMLP, Term, coordinate, field, residual_values
from nexde.jets import JetPlan, initial_jet

FILES = ("Curve_sofT_case3of5.csv", "Yago_A.csv", "Yago_Sigma.csv", "Yago_Phi.csv")
HISTORY = np.dtype(
    [
        ("optimizer_step", "<i4"),
        ("total_loss", "<f4"),
        ("pde_loss", "<f4"),
        ("weighted_yago_loss", "<f4"),
        ("gate_loss", "<f4"),
        ("gradient_residual_loss", "<f4"),
    ]
)


def grid(u, states):
    return np.column_stack([np.repeat(u, len(states)), np.tile(states, (len(u), 1))]).astype("f")


def data(folder):
    table = np.loadtxt(folder / FILES[0], delimiter=",", dtype="f")[45::7]
    states = np.column_stack([(table[:, 1] / np.pi) ** (1 / 3), -table[:, 0] * 4 * np.pi]).astype("f")
    if states.shape != (41, 2) or not np.isfinite(states).all():
        raise ValueError("Invalid HOLO states")
    y = [np.loadtxt(folder / file, delimiter=",", dtype="f") for file in FILES[1:]]
    for item in y:
        np.testing.assert_array_equal(y[0][:, 0], item[:, 0])
    aux = grid(y[0][:, 0], np.array([[0.8044, -10.0369]]))
    return states, aux, [item[:, 1].copy() for item in y]


def equations():
    vs, va, vp, s, a, phi, v, vf = [field(i) for i in range(8)]
    u = coordinate(0)
    return (
        vs - s.d(0),
        va - a.d(0),
        vp - phi.d(0),
        vs.d(0) + 2 / 3 * s * vp**2,
        u**2 * s * va.d(0) + 8 / 3 * v * s + va * (3 * u**2 * vs - 5 * s * u) + a * (8 * s - 6 * u * vs),
        u**2 * s * a * vp.d(0) - s * vf + vp * (-3 * u * a * s + u**2 * s * va + 3 * u**2 * a * vs),
        (u * vs - s) * (u**2 * s * va + 2 * a * u**2 * vs - 4 * u * a * s)
        - 2 / 3 * u * s**2 * (u**2 * a * vp**2 - 2 * v),
    )


def reference_potential(phi):
    q = 2 * phi
    return (6 * q**2 * (8 + 2 * q**2 - 0.3 * q**4) ** 2 - (96 + 8 * q**2 + q**4 - 0.1 * q**6) ** 2) / 3072


def field_conditions(x, keys):
    """BundleIVP and BundleDirichletBVP in the same field order as the data."""
    if keys not in (((),), ((), (0,)), ((), (0,), (0, 0))):
        raise ValueError(f"Unexpected field derivatives {keys}")
    u, s, a = x.T
    one, zero = np.ones_like(u), np.zeros_like(u)
    iv, right, b = np.exp(-u), np.exp(1 - u), np.exp(u * (1 - u))

    def stack(*cols):
        return np.stack(cols, axis=-1)

    add = [
        stack(zero, a, one, 1 - u + s * u, 1 - u, zero),
        stack(zero, zero, zero, s - 1, -one, zero),
        stack(*([zero] * 6)),
    ]
    lift = [
        stack(one, 1 - right, 1 - iv, 1 - b, 1 - b, 1 - iv),
        stack(zero, right, iv, (2 * u - 1) * b, (2 * u - 1) * b, iv),
        stack(zero, -right, -iv, (2 - (1 - 2 * u) ** 2) * b, (2 - (1 - 2 * u) ** 2) * b, -iv),
    ]
    return np.stack(add[: len(keys)]), np.stack(lift[: len(keys)])


class HoloModel(FourierGatedMLP):
    def __init__(self, method, seed):
        self.input_dimensions, self.output_dimensions = 3, 8
        self.activations, self._has_hidden = (), True
        self.feature_map = self.adaptive_activation = None
        self.method = method
        if method not in METHODS:
            raise ValueError(method)
        self.layers = [(3, 16, 16, 1)] * 6 + [(1, 16, 16, 16, 16, 1)]
        # Independent streams keep initial backbone weights identical across all arms.
        rng = np.random.default_rng(seed)
        extra_rng = np.random.default_rng(seed ^ 0xFADE)
        self.slots, self.blocks, params = [], [], []
        for widths in self.layers:
            start = len(params)
            for n, m in itertools.pairwise(widths):
                r = np.sqrt(6 / (m + n))
                params.extend((rng.uniform(-r, r, (n, m)), np.zeros(m)))
            self.blocks.append(list(range(start, len(params))))
        num_base = len(params)
        for i, widths in enumerate(self.layers):
            parts = gate_init(method, widths[0], 1, extra_rng, potential=i == 6)
            if method == "laaf_pinn":
                for j in range(len(widths) - 2):
                    parts[f"alpha{j}"] = np.zeros(16)
            self.slots.append({n: len(params) + j for j, n in enumerate(parts)})
            params.extend(parts.values())
        self._initialize(
            tuple(self.layers),
            "cpu",
            "float32",
            seed,
            params,
            {},
            (),
            extras=tuple(p.shape for p in params[num_base:]),
        )

    def _bind_jets(self, points, plan, kernel_platform, components):
        return HoloJets(self, points, plan)

    def gate(self, ops, x, i):
        u = ops.select(x, slice(0, 1), 1 / 1.8 if i == 6 else 1.0)
        return ops.gate(x, u, 1, self.method, self.slots[i], i == 6)

    def network(self, ops, x, i):
        slots, layers = self.slots[i], self.blocks[i]
        act = "silu" if i == 6 else "softplus"
        if self.method == "laaf_pinn":
            h = x
            for j in range(len(layers) // 2 - 1):
                h = ops.dense(h, layers[2 * j : 2 * j + 2])
                h = ops.activate(ops.mix(h, slots[f"alpha{j}"], exponential=True), act)
            return ops.dense(h, layers[-2:])
        if not slots:
            return ops.dense(x, layers, (act,) * (len(layers) // 2 - 1))
        h = ops.dense(x, layers[:2], (act,), False)
        h = ops.product(h, self.gate(ops, x, i))
        return ops.dense(h, layers[2:], (act,) * (len(layers) // 2 - 2))

    def potential(self, phi):
        t = Tape(self.parameters, False)
        o = Ops(t, JetPlan.from_derivatives([()], 1))
        x = t.node(np.asarray(phi, dtype="f").reshape(1, -1, 1))
        return t.values[self.network(o, x, 6)][0, :, 0]


class HoloJets:
    """Feed the learned field phi to V. The reverse pass reaches both networks."""

    def __init__(self, model, points, plan):
        self.model, self.plan = model, plan
        self.add, self.lift = field_conditions(points, plan.keys)
        self.inputs = initial_jet(points, plan, np)
        self.vplan = JetPlan.from_derivatives([(0,) * len(plan.keys)], 1)

    def forward(self, parameters, *, retain=True):
        t = Tape(parameters, retain)
        o = Ops(t, self.plan)
        x = t.node(self.inputs)
        nets = [self.model.network(o, x, i) for i in range(6)]

        def split(bar):
            for i, node in enumerate(nets):
                t.push(node, bar[..., i : i + 1])

        raw = t.node(np.concatenate([t.values[j] for j in nets], axis=2), split)
        lifted = o.product(raw, t.node(self.lift))
        fields = t.values[lifted] + self.add
        phi = fields[0, :, 5:6]
        vops = Ops(t, self.vplan)

        def phi_back(bar):
            grad = np.zeros_like(fields)
            grad[0, :, 5:6] = bar[0]
            t.push(lifted, grad)

        inp = t.node(initial_jet(phi, self.vplan, np), phi_back)
        potential = self.model.network(vops, inp, 6)
        v = t.values[potential][:, :, 0]
        out = np.zeros((*fields.shape[:2], 8), dtype=fields.dtype)
        out[:, :, :6] = fields
        out[0, :, 6:] = v[:2].T
        # Chain rule for both V(phi(u)) and its phi derivative.
        if len(self.plan.keys) > 1:
            out[1, :, 6:] = v[1:3].T * fields[1, :, 5:6]

        if len(self.plan.keys) > 2:
            out[2, :, 6:] = v[2:4].T * fields[1, :, 5:6] ** 2 + v[1:3].T * fields[2, :, 5:6]

        def backward(bar):
            dv = np.zeros_like(t.values[potential])
            df = bar[:, :, :6].copy()
            dv[:2, :, 0] = bar[0, :, 6:].T
            if len(self.plan.keys) > 1:
                dv[1:3, :, 0] += (bar[1, :, 6:] * fields[1, :, 5:6]).T
                df[1, :, 5] += (bar[1, :, 6:] * v[1:3].T).sum(axis=1)
            if len(self.plan.keys) > 2:
                b = bar[2, :, 6:]
                dv[2:4, :, 0] += (b * fields[1, :, 5:6] ** 2).T
                dv[1:3, :, 0] += (b * fields[2, :, 5:6]).T
                df[1, :, 5] += 2 * fields[1, :, 5] * (b * v[2:4].T).sum(axis=1)
                df[2, :, 5] += (b * v[1:3].T).sum(axis=1)
            t.push(potential, dv)
            t.push(lifted, df)

        return out, (t, t.node(out, backward)) if retain else None

    def pullback(self, adjoint, tape):
        t, y = tape
        return t.reverse(y, adjoint)


def profile_regularizer(model, parameters, cloud, states):
    """Differentiate the HOLO sparsity and shape terms on the original probes."""
    import torch

    t = Tape(parameters, True)
    probe = grid(np.linspace(0, 1, 65), np.median(states, axis=0, keepdims=True))
    penalty = 0.0
    bars = []
    for i in range(7):
        inp = np.linspace(0, 1.8, 101, dtype="f")[:, None] if i == 6 else np.concatenate((cloud, probe))
        ops = Ops(t, JetPlan.from_derivatives([()], inp.shape[1]))
        slot = model.gate(ops, t.node(inp[None]), i)
        vals = torch.tensor(t.values[slot][0], requires_grad=True)
        profile, sample = (vals, vals) if i == 6 else (vals[len(cloud) :], vals[: len(cloud)])
        relu = torch.relu
        delta = profile[1:] - profile[:-1]
        shape = (
            relu(0.5 - relu(delta).sum(0)).square().mean()
            + relu(0.5 - relu(-delta).sum(0)).square().mean()
            + relu(0.65 - profile.amax(0)).square().mean()
            + relu(profile.amin(0) - 0.2).square().mean()
        )
        budget = relu(sample.mean(0) - 0.5).square().mean() + relu(5 - sample.sum(1)).square().mean()
        loss = (100 * budget + 10 * shape + 0.5 * (delta[1:] - delta[:-1]).square().mean()) / 7
        penalty += float(loss.detach())
        bar = torch.autograd.grad(loss, vals)[0].numpy()[None]
        bars.append((slot, bar))

    def backward(_):
        for s, b in bars:
            t.push(s, b)

    return penalty, t.reverse(t.node(np.array(penalty), backward), 1.0)


class HoloTrainer(LoggedTrainer):
    def penalty(self, parameters):
        if self.model.method in ("nonlinear_hotspot_shape", FOURIER):
            return profile_regularizer(self.model, parameters, self.terms[0].points, self.states)
        if self.model.method == "double_gaussian_k2":
            grads = [np.zeros_like(p) for p in parameters]
            loss = 0.0
            for slots in self.model.slots:
                i, j = slots["center0"], slots["center1"]
                a, b = sigmoid(parameters[i]), sigmoid(parameters[j])
                delta = 0.90 * (a - b)
                err = np.maximum(0.3 - np.abs(delta), 0)
                loss += 10 / 7 * float(np.mean(err**2))
                d = (-20 / 7 / err.size) * np.sign(delta) * err * 0.90
                grads[i], grads[j] = d * a * (1 - a), -d * b * (1 - b)
            return loss, tuple(grads)
        return None


class HoloProblem:
    def __init__(self, job, folder):
        self.job = job
        self.states, self.aux, obs = data(folder)
        self.cloud = grid((1 + np.cos(np.arange(32) * np.pi / 31)) / 2, self.states)
        self.validation = grid(np.linspace(0, 1, 16), self.states)
        self.anchors = None
        self.rngs = {"rar": np.random.default_rng(job["seed"] ^ 0xBEEFBEEF)}
        self.raw = equations()
        self.pde = tuple(r / math.sqrt(7) for r in self.raw)
        self.grad = tuple(r.d(0) for r in self.pde) if job["method"] == GPINN else ()
        self.targets = tuple(field(i) - target for i, target in zip((4, 3, 5), obs, strict=True))
        model = HoloModel(job["method"], job["seed"])
        self.trainer = HoloTrainer(model, self.terms(), lr=1e-4, compile=False)
        self.trainer.states = self.states
        self.check()

    def terms(self):
        x = self.cloud if self.anchors is None else self.anchors
        terms = [Term(x, self.pde, name="pde"), Term(self.aux, self.targets, name="yago")]
        if self.grad:
            terms.append(Term(x, self.grad, name="grad"))
        return terms

    def step(self):
        t = self.trainer
        k = t.iteration
        if self.job["method"] == RAR and k and k % c.RAR_REFRESH_EVERY == 0:
            rng = self.rngs["rar"]
            points = grid(rng.random(64), self.states)
            scores = np.mean(np.square(residual_values(t.model, points, self.raw)), axis=0)
            n = len(self.cloud) // 2
            selected = np.argpartition(scores, -n)[-n:]
            self.anchors = np.concatenate(
                (self.cloud[rng.choice(len(self.cloud), n, replace=False)], points[selected])
            )
            t.replace_terms(self.terms())
        decay = float(np.float32(math.exp(-0.001 * (k + 1))))
        # The boundary data term decays independently of validation and restarts.
        for group in t.groups:
            for prep in group.terms:
                if t.terms[prep.weight_index].name == "yago":
                    prep.weight = decay
        total = float(t.step())
        parts = t.parts
        gate, grad = parts.get("gate", 0.0), parts.get("grad", 0.0)
        if not math.isclose(total, parts["pde"] + parts["yago"] + gate + grad, rel_tol=2e-5, abs_tol=1e-7):
            raise ValueError("Invalid HOLO loss decomposition")
        return (k + 1, total, parts["pde"], parts["yago"], gate, grad)

    def check(self):
        s, a = self.states.T
        y0, y1 = np.split(self.trainer.model.predict(grid([0.0, 1.0], self.states)), 2)
        error = np.column_stack(
            (y0[:, 2] - 1, y0[:, 3] - 1, y0[:, 4] - 1, y0[:, 5], y1[:, 1] - a, y1[:, 3] - s, y1[:, 4])
        )
        self.initial_error = float(np.abs(error).max())
        if not np.isfinite(error).all() or self.initial_error > 2e-6:
            raise ValueError("HOLO bundle condition violated")

    def validate(self):
        model = self.trainer.model
        error = np.square(np.array(residual_values(model, self.validation, self.raw), dtype="d")).mean()
        phi = np.linspace(0, 1.8, 100, dtype="f")
        estimate = model.potential(phi)
        target = reference_potential(phi.astype("d"))
        se = (target - estimate) ** 2
        return {
            "optimizer_step": self.trainer.iteration,
            "validation_residual_mse": float(error),
            "potential_rmse_1p8": float(np.sqrt(se.mean())),
            "potential_rmse_1p6": float(np.sqrt(se[phi <= 1.6].mean())),
            "max_condition_error": self.initial_error,
            "potential": estimate.tolist(),
        }
