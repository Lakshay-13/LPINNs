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

## Post-run comparison

Use the original trusted hard campaign snapshot and reference files at
their recorded paths. The audit expects the matching 500 soft fits and 100
hard fits, including the frozen NeXDE runtime. Use the campaign environment
with PyTorch, NumPy, pandas, matplotlib and SciPy. Run from the repository
root with normal Python assertions enabled.

```sh
SOFT="$HOME/LPINN_PDEBench/mtp_3d_gate_campaign_5eq_1m_10seed_20261114"
HARD="$HOME/LPINN_PDEBench/hard_ic_3d_5eq_2methods_1m_10seed_20261229"
OUT="repro_runs/$(basename "$HARD")/analysis"
.venv/bin/python experiments/audit_3d_ic.py "$SOFT" "$HARD" "$OUT"
.venv/bin/python experiments/check_3d_constraints.py "$HARD" "$OUT"
.venv/bin/python experiments/check_3d_gradients.py "$HARD" "$OUT"
.venv/bin/python experiments/plot_3d_ic.py "$OUT" "$HARD"
.venv/bin/python -m pytest -q experiments/test_audit_3d_ic.py
```

The saved validation RMSE uses all 21 times and an 8³ subset. The replay
also scores the 20 future times on all 32³ nodes and compares with two
untrained controls. Every sample SD is over ten trajectories. The hard
campaign has only two methods. The other eight lack hard-IC results.

Keep the archived KS fits for diagnostics. The reference stepper uses
pure fourth derivatives and centers the gradient-squared term, while the
trained PDE includes mixed fourth derivatives and leaves the mean intact.
Check physical positivity in compressible flow before interpreting ranks.
The soft generic NeXDE adapter also divided logged IC and periodic losses
by ten. The audit identifies affected history blocks without modifying
the stored data. Use the total objective for cross-checks.
