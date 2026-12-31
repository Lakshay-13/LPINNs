"""Additional first-layer gates built from NeXDE's CPU jet primitives.

The small reverse graph connects NeXDE layer tapes at branches. A jet's first
plane is the value. The remaining planes are ordered coordinate partials.
"""

from collections import OrderedDict

import numpy as np
from nexde import FourierGatedMLP
from nexde._fourier_gated import FourierGatedJets
from nexde.jets import (
    JetPlan,
    _product_rules,
    forward,
    hidden,
    hidden_pullback,
    initial_jet,
    pullback,
)

COMBINED = "envelope_nonlinear"
LEARNED = "learned_frequency_fourier"
ADAPTIVE = "full_adaptive"
NEW = (COMBINED, LEARNED, ADAPTIVE)
SPECTRAL = (LEARNED, ADAPTIVE)
BASE_FREQ = np.array([0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0])
FREQ_LIMIT = 6.0
FOURIER = "fourier_nonlinear_hotspot"
CONTEXT = ("plain_nonlinear_sigmoid", "nonlinear_hotspot_shape", FOURIER, *NEW)
GAUSSIAN = ("plain_gaussian_k1", "double_gaussian_k2", "gaussian_envelope_control", COMBINED, ADAPTIVE)


def logit(x):
    return np.log(x / (1 - x))


def gate_init(method, inputs, axes, rng, *, potential=False):
    """Return a stable parameter layout independent of the backbone RNG."""
    p = OrderedDict()
    if method in CONTEXT:
        p["w"] = rng.uniform(-np.sqrt(6 / (inputs + 32)), np.sqrt(6 / (inputs + 32)), (inputs, 32))
        p["b"] = np.zeros(32)
        if method in SPECTRAL:
            # Independent learnable cycles per normalized axis, shared across the head.
            p["bands"] = np.tile(logit(BASE_FREQ / FREQ_LIMIT), (axes, 1))
            p["spectral"] = rng.normal(0, 0.05, (axes * 16, 32))
        elif method == FOURIER:
            p["spectral"] = np.zeros((axes * 4, 32))
        p["out"] = rng.normal(0, 0.01, (32, 16))
        p["bias"] = np.full(16, 2.0)
    if method in GAUSSIAN:
        pos = np.tile(((np.arange(16) + 0.5) / 16)[:, None], (1, axes))
        if method == "plain_gaussian_k1":
            p["mu"] = np.linspace(0, 1.0, 16)[:, None]
            p["sigma"] = np.full_like(pos, 0.35 / 1.8 if potential else 0.25)
        else:
            two = method in ("double_gaussian_k2", ADAPTIVE)
            for k in range(1 + int(two)):
                p[f"center{k}"] = logit(0.55 * pos + 0.45 * k if two else pos)
                width = 0.1 if method == "double_gaussian_k2" else 0.55 if two else 0.8
                lo, hi = span(method)
                p[f"width{k}"] = np.full_like(pos, logit((width - lo) / (hi - lo)))
    if method == ADAPTIVE:
        p["second"] = np.zeros(16)
        p["spatial"] = np.zeros(16)
        p["nonlinear"] = np.zeros(16)
    return p


def span(method):
    return {ADAPTIVE: (0.005, 1.0), "double_gaussian_k2": (0.005, 0.2)}.get(method, (0.3, 1.0))


class Tape:
    """Compose NeXDE forward and reverse rules, including mixed derivatives."""

    def __init__(self, parameters, retain):
        self.params = parameters
        self.values, self.ops, self.retain = [], [], retain

    def node(self, value, backward=None):
        slot = len(self.values)
        self.values.append(value)
        if self.retain and backward is not None:
            self.ops.append((slot, backward))
        return slot

    def push(self, slot, grad):
        self.bars[slot] = grad if self.bars[slot] is None else self.bars[slot] + grad

    def param(self, index, grad):
        self.gradients[index] += grad

    def reverse(self, output, bar):
        self.gradients = [np.zeros_like(v) for v in self.params]
        self.bars = [None] * len(self.values)
        self.push(output, bar)
        for slot, backward in reversed(self.ops):
            if self.bars[slot] is not None:
                backward(self.bars[slot])
        self.ops.clear()  # Release closures and their layer tapes on every training step.
        return tuple(self.gradients)


class Ops:
    def __init__(self, tape, plan):
        self.t = tape
        self.v = tape.values
        self.plan = plan.with_activation_rules(("sigmoid", "sin", "softplus", "silu"))
        self.xp = np
        self.rules, self.rev = _product_rules(plan.keys)

    def dense(self, x, slots, acts=(), readout=True):
        t = self.t
        values, saved = forward(
            tuple(t.params[i] for i in slots),
            self.v[x],
            self.plan,
            np,
            retain=t.retain,
            activations=acts,
            readout=readout,
        )

        def backward(bar):
            grad, dx = pullback(bar, saved, self.plan, np, input_adjoint=True)
            for i, g in zip(slots, grad, strict=True):
                t.param(i, g)
            t.push(x, dx)

        return t.node(values, backward)

    def activate(self, x, kind):
        t = self.t
        y, saved = hidden(self.v[x], self.plan, np, kind, retain=t.retain)
        return t.node(y, lambda bar: t.push(x, hidden_pullback(self.v[x], saved, bar, self.plan, np)))

    def add(self, x, y, scale=1.0):
        def backward(bar):
            self.t.push(x, bar)
            self.t.push(y, scale * bar)

        return self.t.node(self.v[x] + scale * self.v[y], backward)

    def product(self, x, y):
        a, b = self.v[x], self.v[y]
        out = FourierGatedJets._products(self, a, b, self.rules)

        def backward(bar):
            self.t.push(x, FourierGatedJets._product_pullback(self, bar, b, self.rev))
            self.t.push(y, FourierGatedJets._product_pullback(self, bar, a, self.rev))

        return self.t.node(out, backward)

    def mix(self, x, idx=None, *, floor=0.0, multiplier=0.8, exponential=False):
        # beta + alpha*(x-beta) on values, alpha*x on derivatives
        t = self.t
        a = (
            (np.exp(t.params[idx]) if exponential else sigmoid(t.params[idx]))
            if idx is not None
            else multiplier
        )
        shifted = self.v[x].copy()
        shifted[0] -= floor
        result = shifted * a
        result[0] += floor

        def backward(bar):
            t.push(x, a * bar)
            if idx is not None:
                t.param(idx, (bar * shifted).sum(axis=(0, 1)) * a * (1.0 if exponential else 1.0 - a))

        return t.node(result, backward)

    def select(self, x, columns, scale=1.0, offset=0.0):
        z = self.v[x][:, :, columns] * scale
        z[0] += offset

        def backward(bar):
            dx = np.zeros_like(self.v[x])
            dx[:, :, columns] = bar * scale
            self.t.push(x, dx)

        return self.t.node(z, backward)

    def frequencies(self, x, axes, slots):
        t = self.t
        learned = "bands" in slots
        p = sigmoid(t.params[slots["bands"]]) if learned else None
        freq = FREQ_LIMIT * p if learned else np.tile(np.array([1, 2], self.v[x].dtype), (axes, 1))
        inputs = self.v[x][..., :axes, None]
        phase = inputs * (2 * np.pi * freq)
        phase = np.repeat(phase, 2, axis=-1)
        phase[0, ..., 1::2] += np.pi / 2

        def backward(bar):
            d = bar.reshape(*inputs.shape[:-1], -1, 2).sum(axis=-1) * (2 * np.pi)
            dx = np.zeros_like(self.v[x])
            dx[..., :axes] = (d * freq).sum(axis=-1)
            t.push(x, dx)
            if learned:
                t.param(slots["bands"], (d * inputs).sum(axis=(0, 1)) * freq * (1 - p))

        wave = self.activate(t.node(phase.reshape(*inputs.shape[:2], -1), backward), "sin")
        w = slots["spectral"]

        def projection(bar):
            t.push(wave, bar @ t.params[w].T)
            t.param(w, self.v[wave].reshape(-1, t.params[w].shape[0]).T @ bar.reshape(-1, 32))

        return t.node(self.v[wave] @ t.params[w], projection)

    def gaussian(self, x, method, slots, axes, k, potential=False):
        t = self.t
        if method == "plain_gaussian_k1":
            ci, wi = slots["mu"], slots["sigma"]
            center, raw = t.params[ci], t.params[wi]
            lo, hi = (0.08 / 1.8, 1.0 / 1.8) if potential else (0.05, 0.75)
            sigma = np.clip(abs(raw), lo, hi)
            dc, ds = 1.0, np.sign(raw) * ((abs(raw) > lo) & (abs(raw) < hi))
        else:
            ci, wi = slots[f"center{k}"], slots[f"width{k}"]
            a, b = sigmoid(t.params[ci]), sigmoid(t.params[wi])
            lo, hi = span(method)
            center, sigma = 0.05 + 0.90 * a, (lo + (hi - lo) * b) / 2
            dc, ds = 0.90 * a * (1 - a), 0.5 * (hi - lo) * b * (1 - b)
        # Form the squared Euclidean norm in jet space, then exp(-norm/2).
        z = self.v[x][..., None, :axes] / sigma
        z[0] -= center / sigma

        def backward(bar):
            dz = bar.reshape(z.shape) / sigma
            t.param(ci, -dz[0].sum(axis=0) * dc)
            t.param(wi, -(dz * z).sum(axis=(0, 1)) * ds)
            dx = np.zeros_like(self.v[x])
            dx[..., :axes] = dz.sum(axis=2)
            t.push(x, dx)

        norm = t.node(z.reshape(*z.shape[:2], -1), backward)
        sq = self.product(norm, norm)
        arg = -0.5 * self.v[sq].reshape(z.shape).sum(axis=-1)
        argid = t.node(arg, lambda bar: t.push(sq, -0.5 * np.repeat(bar, axes, axis=-1)))
        return self.activate(argid, exp_rule(len(self.plan.keys[-1]) + 1))

    def gate(self, context, space, axes, method, slots, potential=False):
        if method in CONTEXT:
            h = self.dense(context, [slots["w"], slots["b"]])
            if "spectral" in slots:
                h = self.add(h, self.frequencies(space, axes, slots))
            y = self.dense(self.activate(h, "tanh"), [slots["out"], slots["bias"]])
            n = self.activate(y, "sigmoid")
            if method not in GAUSSIAN:
                return n
        e = self.gaussian(space, method, slots, axes, 0, potential)
        if method in ("double_gaussian_k2", ADAPTIVE):
            g = self.gaussian(space, method, slots, axes, 1, potential)
            if method == ADAPTIVE:
                g = self.mix(g, slots["second"])
            e = self.add(self.add(e, g), self.product(e, g), -1.0)
        if method == COMBINED:
            return self.product(e, self.mix(n, floor=1.0, multiplier=0.8))
        if method == ADAPTIVE:
            return self.product(
                self.mix(e, slots["spatial"], floor=1.0), self.mix(n, slots["nonlinear"], floor=1.0)
            )
        return e


def sigmoid(x):
    return 0.5 + 0.5 * np.tanh(0.5 * x)


def exp_rule(order):
    from nexde._activation import bind_activation

    return bind_activation("expr:exp(z)", order)


class AdaptiveJets:
    def __init__(self, model, points, plan):
        self.model, self.plan = model, plan
        self.inputs = initial_jet(points, plan, np) if points.ndim == 2 else points

    def forward(self, parameters, *, retain=True):
        t = Tape(parameters, retain)
        ops = Ops(t, self.plan)
        x = t.node(self.inputs)
        h = ops.dense(x, [0, 1], ("tanh",), False)
        u = ops.select(x, slice(0, 3), 0.5, 0.5)
        g = ops.gate(u, u, 3, self.model.method, self.model.slots)
        y = ops.dense(ops.product(h, g), [2, 3, 4, 5], ("tanh",))
        return t.values[y], (t, y) if retain else None

    def pullback(self, adjoint, tape):
        t, y = tape
        return t.reverse(y, adjoint)


class AdaptiveMLP(FourierGatedMLP):
    def __init__(self, widths, *, backbone, method, seed):
        self.widths = tuple(widths)
        self.input_dimensions, self.output_dimensions = widths[0], widths[-1]
        self.method = method
        self.feature_map = self.adaptive_activation = None
        self.activations, self._has_hidden = ("tanh", "tanh"), True
        extras = gate_init(method, 3, 3, np.random.default_rng(seed))
        self.slots = {name: i + len(backbone) for i, name in enumerate(extras)}
        self._initialize(
            (self.widths,),
            "cpu",
            "float32",
            seed,
            (*backbone, *extras.values()),
            {},
            (),
            extras=tuple(p.shape for p in extras.values()),
        )

    def _bind_jets(self, points, plan, kernel_platform, components):
        return AdaptiveJets(self, points, plan)

    def gate_profile(self, unit):
        t = Tape(self.parameters, False)
        ops = Ops(t, JetPlan.from_derivatives([()], 3))
        x = t.node(np.asarray(unit, dtype=np.float32)[None])
        return t.values[ops.gate(x, x, 3, self.method, self.slots)][0]
