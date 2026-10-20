# Anti-Gravity instruction: short localization pilot

Create and start a persistent Anti-Gravity goal using the prompt below. The purpose is a quick, controlled screening run of the new localization equations on the existing holographic RL-PINN setup. This is a 1,000-update pilot, not a 100k or 3M campaign and not evidence for a final performance claim.

## Goal prompt

> Run a time-boxed localization pilot in this repository and monitor it for 30 minutes from launch.
>
> First inspect the repository README, the candidate equations in `experiments/localization_gate_ideas.py`, the related RL-PINN runners, and the existing matched-run configs. Confirm the precise meaning of one optimizer update, the holographic equation/model being used, the reference potential and validation data, and whether any existing campaign is active. Do not stop or overwrite an existing run.
>
> Test these six candidate gate equations exactly as currently defined in `localization_gate_ideas.py`: `overlap_allowed_k2_both`, `inverse_gaussian_flanks_both`, `gaussian_envelope_only_both` (control/ablation), `nonlinear_fourier_hotspot_both`, `nonlinear_local_prominence_both`, and `nonlinear_fourier_local_prominence_both`. Also include a fresh ungated baseline and the existing bounded K=1 and separated K=2 Gaussian gates as controls, if their implementations are available. Keep the existing equations and their parameter bounds/initialization unchanged during this pilot.
>
> For each gate method, compare three placement scenarios on the same holographic problem: (1) gates on field networks F1–F6 only, (2) gate on the potential network V only, and (3) gates on F1–F6 and V. A gate must multiply the corresponding first-hidden-layer activations pointwise, with a `[B,N]` gate matrix. Change only gate placement or gate equation between matched arms. If the current code cannot isolate these scenarios without altering the equations, make a dedicated pilot wrapper and document the change before launch.
>
> Run exactly 1,000 optimizer updates per arm. Use three matched seeds taken from the latest compatible campaign config; if that config is unavailable, choose three fixed seeds once and use the same seeds for every arm. Keep the PDE, data, collocation points, validation points, boundary treatment, optimizer, learning rate, batch schedule, and initialization of the ungated network weights matched. Record any unavoidable mismatch. Do not compare these 1,000-update results directly with historical 3M scores as if they had equal training budgets.
>
> Save a complete per-update training-loss history and validation-loss measurements at one fixed cadence plus the final update. Save the run config, seed, method, placement scenario, host/CPU/GPU/RAM details, software versions, worker/thread counts, elapsed time, updates per second, checkpoints, final and best validation metrics, and all errors. Report validation/PDE loss and potential RMSE over both `[0,1.6]` and `[0,1.8]`. Save per-neuron gate-versus-input plots for every gated network so the pilot can show whether each neuron has localized peaks and troughs; aggregate sparsity alone is not sufficient.
>
> Write all outputs to a new, timestamped directory under `repro_runs/antigravity_localization_pilot_<timestamp>/`. Never overwrite historical results or the existing 3M campaign. Use at most eight workers, and fewer if the test host cannot sustain that safely. Record throughput under the actual worker count; distinguish accuracy from speed under contention.
>
> Monitor the controller and workers at least once per minute for the full 30-minute window. Verify progress from live process state and saved histories/checkpoints, not from a launcher message alone. If a run fails, diagnose and retry/resume it from the last validated checkpoint, up to three attempts; preserve failed logs. Do not exceed 1,000 updates per arm. If all arms finish early, use the remaining window to validate history continuity, metrics, plots, and the final summary without extending training. At 30 minutes, stop any remaining work gracefully, preserve its state, and report exactly which arms completed or remain incomplete.
>
> Finish with a concise comparison table by method and placement scenario, matched-seed results, actual throughput and host details, failures/retries, and a clear statement that this short pilot is exploratory. Do not declare a winner if the differences are within seed noise or the runs are incomplete.

## Operating limits

- Maximum training budget: 1,000 optimizer updates per arm.
- Maximum observation window: 30 minutes from launch.
- Maximum concurrency: eight workers.
- Keep historical baselines, configs, and results read-only.
- Do not start or continue any 100k–3M campaign for this goal.
