# 3D NeXDE hard initial conditions

The hard-IC experiment pairs vanilla PINN and Fourier nonlinear hotspot on
five equations and ten matched seeds. Each of the 100 jobs starts from fresh
parameters for one million optimizer steps. The pool admits up to eight jobs
and fills slots as they finish.

## Inputs

Use the same local workspace as `benchmark_nexde_hard_ic.py`, with Python
3.11, NumPy, PyTorch, the local `complex_3d_gate_campaign.py`,
`nexde_3d_campaign_adapter.py` and `nexde_3d_fourier_adapter.py` modules, and
the NeXDE source tree with `FourierGatedMLP`. The campaign uses NeXDE 0.15.1
with the local extensions. These dependencies and datasets live separately
from the pilot in this repository.

The runner reads 50 local files under
`~/LPINN_PDEBench/reference_trajectories_3d/<equation>/seed_<seed>.npz`.
Each contains 21 snapshots on a 32³ grid. The ten compressible Navier–Stokes
extracts use every fourth spatial sample from the source PDEBench file.
Keep the extracts and reference manifest. The original HDF5 is only needed
to regenerate those extracts or select more trajectories.

## Execution

For a new campaign, run from the repository root with a fresh output path
and the directory containing the NeXDE package.

```sh
.venv/bin/python experiments/run_nexde_hard_ic.py \
  --nexde-source "$NEXDE_SOURCE" --output-root "$RUN" --workers 8
```

For the existing Mac campaign, the launch agent runs the frozen sources
under `$RUN/runtime`. Read `run_state.json`, `runner.log` and
`runner.stderr.log` for its status. To pause, create `$RUN/STOP_REQUESTED`
and wait for the controller to report `paused` and exit. To resume, remove
that flag and start the same agent with
`launchctl kickstart gui/$(id -u)/in.nextgenaischool.mtp.hard-ic-3d`.
Preserve the original configuration and reference checksums on resume.

## Interpretation and recovery

The prediction for observed fields is the periodic interpolant of the initial
grid plus `(1 - exp(-tau)) * network`, where normalized time runs from 0 to 1.
Unobserved NS–CH pressure stays free. The objective is normalized PDE MSE
plus ten times the periodic boundary MSE. The zero IC loss column is a
placeholder. Read `max_initial_error` for the measured initial-grid error.

Each job writes every step in `loss_history.bin` using the campaign's
`HISTORY_DTYPE` and flushes every 1,000 steps. Validation RMSE and relative
L2 are recorded in `validation_history.csv` every 10,000 steps. The two
latest checkpoints and the 100k, 500k and 1M milestones retain model
parameters, Adam moments, sampler states and validation records. The
controller checks the latest checkpoint digest and discards uncommitted
history past that step before resuming.

Run the local tests with
`.venv/bin/python -m pytest -q experiments/test_nexde_periodic_ic.py experiments/test_run_nexde_hard_ic.py`.
