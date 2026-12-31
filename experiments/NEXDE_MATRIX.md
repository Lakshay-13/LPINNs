# NeXDE localization comparison

The queue starts with Gray–Scott and then Cahn–Hilliard. Kuramoto–Sivashinsky
(KS), compressible Navier–Stokes and Navier–Stokes–Cahn–Hilliard follow.
Open slots take the next queued fit until all 3D workers finish. HOLO starts
last. The pool has eight single-thread CPU workers.

| Scope | Seeds per method | Methods | Steps per fit | Reused | New fits |
|---|---:|---:|---:|---:|---:|
| Four unchanged 3D equations | 10 | 13 | 1,000,000 | 80 | 440 |
| KS with corrected operator | 10 | 13 | 1,000,000 | 0 | 130 |
| HOLO | 3 | 13 | 3,000,000 | 0 | 39 |
| Total | | | | 80 | 609 |

The run adds 687 million optimizer steps. The 80 prior fits cover vanilla
and fixed Fourier at 1M under the same hard initial conditions. The runner
checks version, source digests, reference hashes, completion, checkpoints
and history sizes before reuse. The earlier KS fits use a different equation.
HOLO uses seeds 297250832, 585931296 and 318191465 across all 13 methods.

## Models and measurements

The controls are vanilla PINN, residual adaptive refinement (RAR), gPINN
and locally adaptive activation functions (LAAF). The original localization
arms are single Gaussian, double Gaussian, Gaussian envelope, plain nonlinear
sigmoid, nonlinear hotspot with a shape penalty and fixed Fourier hotspot.
Each localized model gates its 16 first-layer activations. Three variants
extend that set.

* **Envelope + nonlinear** multiplies a Gaussian envelope E by 0.2 + 0.8N,
  where N is a tanh context layer followed by a sigmoid output.
* **Learnable Fourier** adds a projected bank of sine and cosine features
  before the context tanh. Each gate network learns eight frequencies per
  spatial axis, shared across its 16 outputs. Frequencies start at 0.5,
  0.75, 1, 1.5, 2, 2.5, 3 and 4 cycles and stay between 0 and 6 cycles per
  normalized domain. Each neuron has its own readout.
* **Full adaptive** learns three sigmoid weights a, b and c per neuron.
  With G = 1 − (1 − G1)(1 − a G2), the gate is
  (1 − b + b G)(1 − c + c N), using the learnable Fourier N. Gaussian
  centers lie in [0.05, 0.95] with twice the standard deviation in
  [0.005, 1]. There is no separate global bypass experiment.

The [hard initial condition protocol](HARD_IC.md) applies to the five
3D problems. Training resamples 64 PDE points per step. Validation RMSE
includes the initial frame for comparability with the controls. Keep a
separate future-only score for analysis. Compressible runs also log checks
for nonpositive pressure and density on future samples. Positivity is
unconstrained. KS uses the sum of pure fourth derivatives and subtracts
the instantaneous mean of half the squared gradient norm. Each cloud
shares one time. The uniform points estimate that mean, even under RAR.
The finite sample estimate can introduce noise. For gPINN the spatial
derivative treats the instantaneous mean as spatially constant.

HOLO uses six 3–16–16–1 Softplus networks and a shared SiLU potential
network with four hidden layers of 16. Apply the selected localization to
all seven networks. The six fields retain the original bundle conditions.
The objective averages seven squared residuals on 32 Chebyshev nodes
across 41 states and includes the Yago data term weighted by exp(−0.001 step).
The HOLO shape penalty applies to the nonlinear hotspot and fixed Fourier
arms. The 3D fixed Fourier arm retains the unpenalized archived protocol.
The additional combined, learnable Fourier and adaptive arms have no
explicit shape penalty. HOLO validation reports residual MSE on 16 evenly
spaced nodes across the same states, plus potential RMSE on a 100-point
grid from 0 to 1.8 and its subset up to 1.6. These are different metrics.
Potential values are retained for plotting. This is a new NeXDE comparison
with its own initialization, separate from the historical HOLO runs.

NeXDE owns the residual evaluation, model updates and Adam state in all
arms. The project adapter composes NeXDE coordinate derivatives and their
reverse passes for the new gates and coupled HOLO networks. PyTorch is
used for matched 3D initialization and selected auxiliary gate penalties.
The eager CPU runner captures component losses while NeXDE computes the
gradient, avoiding a second forward evaluation for logging.

## Local run and recovery

The launch uses Python 3.11 and the NeXDE 0.15.1 source snapshot with the
local FourierGatedMLP extension described in HARD_IC.md. The library,
local adapters, data and previous fits are external prerequisites.
The live directory is `~/LPINN_PDEBench/nexde_13methods_20261231`.
The previous hard-IC directory is `~/LPINN_PDEBench/hard_ic_3d_5eq_2methods_1m_10seed_20261229`.
Keep both directories and the 50 original reference trajectories.

For a fresh directory, copy the previous runtime files listed in its
`source_sha256.json` into `runtime/`, preserving their relative paths.
Add `matrix_3d.py`, `matrix_gates.py`, `matrix_holo.py` and
`run_nexde_matrix.py` there. Copy the four CSV files named in
`matrix_holo.FILES` into `Data/`. Use one thread each for OMP, OpenBLAS,
MKL and Accelerate. From the repository root, with ROOT set to the new
directory, run the pilot and freeze the exact inputs before starting.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B "$ROOT/runtime/run_nexde_matrix.py" "$ROOT" --pilot
.venv/bin/python -B - "$ROOT" <<'PY'
import hashlib, json, sys
from pathlib import Path
root = Path(sys.argv[1])
files = [root / "checks/rates.jsonl", *root.glob("Data/*.csv"), *root.rglob("runtime/**/*")]
hashes = {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()
          for f in files if f.is_file() and "__pycache__" not in f.parts}
with (root / "source_sha256.json").open("x") as out:
    json.dump(hashes, out, indent=2, sort_keys=True)
PY
.venv/bin/python -B -u "$ROOT/runtime/run_nexde_matrix.py" "$ROOT"
```

The 234 pilot timings are short throughput estimates. They exclude startup,
validation, writes and downtime. The live run uses a macOS LaunchAgent
named `in.nextgenaischool.mtp.nexde-matrix`. Check `run_state.json`,
`runner.log`, `runner.stderr.log` and individual `progress.json` files.
A root-level `STOP_REQUESTED` marker requests checkpointing at the next
flush. Wait for the controller to exit before clearing the stop and paused
markers and restarting the same LaunchAgent. Investigate any failure
marker and per-fit error records before restarting.

Every optimizer step has a row in `loss_history.bin`. Use the matching
`history_3d` or `history_holo` dtype descriptor from `campaign_config.json`.
The histories require 18.768 GB before checkpoints. Every 10,000 steps
the runner validates and saves model weights, Adam moments, step, sampler
state, RAR anchors and validation history. Keep the last two rolling states
and milestones at 100k, 500k, 1M and, for HOLO, 3M. A restart validates
the latest checkpoint and removes any history tail beyond that state.
