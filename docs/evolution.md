# Time evolution: `evolve`

What `Simulation_Class.evolve` and the time loop of {py:class}`Evolution_Class <resources.Classes.Evolution_Class.Evolution_Class>`
do, step by step, and what they write to disk.

## Entry points and result

`Simulation_Class.evolve(save_every=None, start_step=0, diagnostics_every=3)` calls `initialize_simulation()` (this builds a **new**
`Propagator_Class` and `Evolution_Class`, runs the time-step check, which costs one Poisson solve) and then
`Evolution_Class.evolve(wave_functions, save_every, start_step, diagnostics_every)`. `save_every=None` becomes
`max(1, num_steps // 5)`. Inside `Evolution_Class.evolve` both `save_every` and `diagnostics_every` are clipped to at least 1.

Result of `Simulation_Class.evolve` (run):

| Item | Value after `evolve` |
|---|---|
| return value | the list of `Wave_function` objects (one per component), the same objects as `sim.wave_functions` |
| `sim.combined_psi` | the same list |
| `wf.psi` | CuPy array on the GPU, `complex128`, shape `(N,)*dim`, the state at `t = total_time` including the closing half kick |
| `sim.accessible_times` | list of saved times, starts with the integer `0`, then the floats of every snapshot, e.g. `[0, 0.004, 0.008, 0.01]` |
| `sim.wave_values` | per component, the list of snapshot file paths (same order as `accessible_times`) |
| `sim.snapshot_directory` | the run folder `<output_root>/simulation_<YYYYmmdd_HHMMSS_microseconds>` |
| `sim.current_step`, `sim.current_time` | `num_steps`, `total_time` |

These `sim.*` attributes are set only by `Simulation_Class.evolve` (and `resume`); `sim.evolution.evolve(...)` called directly does
not set them (it returns the wave functions and leaves the others on `sim.evolution.scribe`).

What stays on the GPU after the call: all `wf.psi`, the baryonic components (`positions`, `velocities`, gas fields), `sim.grids`,
`sim.k_space`, `sim.sponge_potential`, the propagators of `sim.evolution` (`kinetic_propagators`, `static_propagators`) and
`sim.evolution.static_potential_field`. Everything that was written is on disk; the CuPy memory pool is released at the end
(`free_all_blocks`), live arrays are untouched.

## One step

Notation: `h` time step, `t_n = n h`, `step` = zero-based loop index, a step advances $t_n \to t_{n+1}$.
$\psi$ is evolved by split-step Fourier: a **kick** multiplies $\psi$ by $\exp(-i\,h\,c\,V/\tilde\hbar)$ in real space, a **drift**
multiplies $\hat\psi$ by $\exp(-i\,h\,c\,\tilde\hbar k^2/2)$ in Fourier space (these come from `Propagator_Class`), $c$ being a coefficient of the scheme.
`total_density` is $\sum_i |\psi_i|^2$ plus the deposited density of all baryonic systems **except sinks** (`_compute_total_density`);
sinks act through an analytic potential (`_compute_sink_potential_analytic_kspace`).

### The loop (`Evolution_Class.evolve`), in call order

For `step` in `range(start_step, num_steps)`:

1. If `track_particle`: append the position of the single particle at time `step*h` to a buffer (see *Single-particle trajectory*).
2. `dim == 3`: append a row to `max_locations.txt` (buffered, see *Output files*) with the density maximum of `total_density` at `t_n`. The maximum
   (`_density_max_location`, one `argmax`) is found once per state, right after `total_density` is computed (before the loop, and at the end of every step), and reused.
3. `save_step = (step + 1) % save_every == 0`.
4. If `sim.sink_accretion`: `_perform_sink_accretion` (needs an existing sink system with `N > 0`, otherwise it returns): particles are
   absorbed (`accrete_from_baryons`), gas is accreted (`accrete_from_gas`, `dt = h`), with `sim.sink_accretion_uldm` also $\psi$
   (`accrete_from_uldm`; the energy taken is booked into `E_diss_uldm_total`), then `drain_reservoir(h)`. Afterwards `total_density` is recomputed.
5. If `sim.sink_merging`: `_perform_sink_merging` (`merge_close_sinks`; no density recomputation, sinks are not in the density).
6. `_check_and_form_sinks(step, wave_functions)`: does nothing unless sink formation is enabled and `step % check_interval == 0`.
   If a sink forms it is merged into the sink system (`SinkNBody.merge_or_create`, appended to `sim.baryonic_matter`), and `total_density` is recomputed.
   The merge of close sinks after a formation (`merge_close_sinks` with `merge_r_cells`, `bound_check=True`) runs only in a step in which a sink was formed, and
   only if `step % merge_interval == 0` and the system holds more than one sink; in all other steps merging is done only by the switch `sim.sink_merging` (step 5).
7. `_perform_evolution_step` (below): kick, drift, kick for $\psi$ and the baryons. With `save_max_vals` it then records the maximum of the
   density at step `step + 1` (one more `_compute_total_density`).
8. `total_density` is recomputed (state at `t_{n+1}`) and its density maximum is found. If `(step + 1) % diagnostics_every == 0`: `compute_total_energy` (energy record
   at time `(step + 1) * h`; with `save_max_vals` it also rewrites `max_values.csv`).
9. If `save_step`, in this order: radial density profile (`dim == 3`, centred on the maximum of step 8, i.e. of the state it is computed from) ->
   deposit all baryonic densities -> `Scribe.save_snapshots` -> `save_checkpoint` -> `Scribe.flush_trajectory_buffer` and
   `Scribe.flush_max_locations` -> rotation curves of all baryonic components.

After the loop: the row of the final state in `max_locations.txt` and the radial profile of the final state (same maximum), for a tracked particle its final
position, `Scribe.flush_trajectory_buffer`, `Scribe.flush_max_locations`, `Scribe.save_final_state`, a checkpoint of the final step
(if the last save step was not it), `_finalize_evolution` (`metadata.txt`, `energy.txt`, `max_values.csv` if enabled, `run_config.json` status `completed`).

`_perform_evolution_step` dispatches on the order (2, 4, 6; anything else raises `ValueError`), with `is_first = (step == 0)` (also
false after a restart) and `is_last = (step == num_steps - 1)`.

### Order 2 (`_evolve_order_2`)

Leapfrog in the form kick-drift-kick with the interior kicks merged. Coefficients: `{'full': 1.0}`.

1. $\psi$ **kick** (`_kick_all_wave_functions`) with `dt = h` times `0.5` if `is_first`, else `1.0`. The full kick is the closing half kick
   of the previous step plus the opening half kick of this one. It uses `total_density` of $t_n$: $\phi$ = Poisson solution
   (zero if `use_gravity=False`; the density of `add_external_density` replaces it if set), the analytic sink potential, and for every
   component $V = \phi + V_\mathrm{self\text{-}int} + V_\mathrm{sponge}$ (complex with sponge) times the precomputed static-potential
   propagator. With a sponge, `_book_sponge_energy` adds the removed energy to `sim.E_diss_sponge_total`.
   The step returns $(\phi_\mathrm{grav}, \phi_\mathrm{sink})$.
2. If there are baryons: the **same** $\phi$ is reused (`gravity_fields`); `_baryon_environment` adds `static_potential` to it
   (real part, evaluated once in `Evolution_Class.__init__`); `forces_total` = $-\nabla(\phi_\mathrm{env}+\phi_\mathrm{sink})$ by FFT;
   sinks get `forces_environment` (without the sink potential; the pull of the other sinks is added inside `SinkNBody`);
   `_set_gas_potential` hands gas its potential and a refresh callback. Then every system's `drift(dt=h, ...)` is called: **one full
   step of its own integrator** from $t_n$ to $t_{n+1}$ with the force frozen at $t_n$.
   - particles (`NBody.drift`): kick-drift with sub-steps, `n = max(ceil(h/dt_vel), ceil(h/dt_acc))` clipped to 1...50,
     `dt_vel = 0.25 dx / v_max`, `dt_acc = 0.2 sqrt(dx / a_max)`, force interpolated (trilinear/CIC) from the fixed grid at the current positions,
     periodic wrap. The `first_step`/`last_step` arguments are accepted and not used.
   - sinks (`SinkNBody.drift`): the same, after the grid force is Gaussian-smoothed if `smooth_force` (default `True`).
   - gas (`NBodyGas.drift`): gravity half kick, hydro in CFL sub-steps (`max_substeps`), gravity half kick with the potential refreshed from the new gas
     density (second order in time); gas always gets `forces_total`, also with `baryon_time_centered_force`.
3. $\psi$ **drift** by `h` (`_drift_all_wave_functions`).
4. Only if `is_last`: density recomputed and the closing half kick applied (`dt = h/2`).

**Consequence (run):** at every interior time the saved/checkpointed/diagnosed $\psi$ is the state right after the drift; the closing half
kick is pending and is applied together with the opening half kick of the next step. $|\psi|^2$ is identical to the one of a run that ends
there (difference 3e-17 relative), the phase differs (0.016 of the maximum for 5 steps at N = 16); a half kick applied by hand to the
snapshot reproduced the final state of a 5-step run exactly. At `t = total_time` the closing kick has been applied.
A restart from such a checkpoint continues with a full kick (`is_first` is false); `start_new_segment` starts with a half kick.

**`sim.baryon_time_centered_force = True`** (order 2 only, particles and sinks, not gas; `_time_centered_forces`): the forces are replaced by
$(F_{t_n} + F_{\text{predicted } t_{n+1}})/2$. The predicted end force comes from a trial drift: particles/sinks drift with the start
force, $\psi$ drifts (its density does not depend on the baryons, so this drift is the real one and step 3 is skipped), the gravity
fields are rebuilt from the new density, the particles are put back to their saved positions and velocities.
Costs one more Poisson solve and one more set of force FFTs per step (see *Cost*). Test: `tests/particle/test_particle_time_centered_force.py`.

### Orders 4 and 6 (`_evolve_order_4`, `_evolve_order_6`)

Composition of kicks and drifts with fixed coefficients (computed in `_calculate_coefficients_and_propagators`; values below by running that code).
No edge halving: every kick has its full coefficient, so consecutive steps do not merge their boundary kicks (no `is_first`/`is_last` handling,
no extra closing kick).

| Order | Sequence (K = kick, D = drift, subscript = coefficient, length = coefficient $\times h$) | Coefficients |
|---|---|---|
| 4 | K(v2) D(t2) K(v1) D(t1) K(v0) D(t1) K(v1) D(t2) K(v2) | v0 = 0.55293, v1 = -0.29919, v2 = 0.52272; t1 = 6/11, t2 = -1/22 |
| 6 | D(v1) K(t1) D(v2) K(t2) D(v3) K(t3) D(v4) K(t4) D(v4) K(t3) D(v3) K(t2) D(v2) K(t1) D(v1) | drifts v1..v4 = 0.39226, 0.51004, -0.47105, 0.06875; kicks t1..t4 = 0.78451, 0.23557, -1.17768, 1.31519 |

Both sets sum to 1 for kicks and for drifts (checked). Negative coefficients are negative-time sub-steps. (The key names are swapped between the
orders: in order 4 `v*` are kicks and `t*` drifts, in order 6 `v*` are drifts and `t*` kicks.)

At **every kick**: density recomputed, $\psi$ kicked with its coefficient, and (if there are baryons) the forces are rebuilt from the new fields
and every baryonic system's `drift(dt = h * coefficient, ...)` is called, i.e. a full integrator call of that duration at every kick, while $\psi$
drifts with different coefficients in between. A negative `dt` is fed to particles and sinks; gas raises `ValueError` for it, therefore
`Evolution_Class.evolve` raises `ValueError("Gas supports order_of_evolution=2 only ...")` before the loop when gas is present and the order is not 2 (run).
`baryon_time_centered_force` is read only by the order-2 step. Whether orders 4 and 6 are higher order for baryons is not claimed
(see `docs/simulation_class.md`, `order_of_evolution`). Pure-ULDM runs with orders 4 and 6 start and finish (run, N = 16, 10 steps).

## Schedules: `save_every`, `diagnostics_every`, `start_step`

| Parameter | Meaning | Where it acts |
|---|---|---|
| `save_every` | snapshot when `(step + 1) % save_every == 0`, so at times `save_every*h, 2*save_every*h, ...`; the initial state (`t = 0`) is always saved on a fresh run | snapshots, checkpoint, radial profile, rotation curves, trajectory flush |
| `diagnostics_every` | energy record when `(step + 1) % diagnostics_every == 0`, plus one record at `t = 0` on a fresh run; independent of snapshots | `energy.csv`, `max_values.csv` rewrite (if `save_max_vals`) |
| `start_step` | first loop index; `0` = new run (creates the folder, writes the initial state); `> 0` = restart (used by `resume`) | see *Restart* |

- A final snapshot at `t = total_time` is written by `save_final_state` only if `num_steps % save_every != 0`; otherwise the regular save step
  already wrote it. The final checkpoint is written in both cases (once).
- The final time has an energy record only if `num_steps % diagnostics_every == 0`.
- Rotation curves are written only at save steps (not for an extra final snapshot). The radial profile and the density maximum are also computed for the
  final state (if the final time is a save step the profile file of that time is rewritten).
- `max_values.csv`: one value per step `0 ... num_steps` (`step 0` before the loop on a fresh run, then `step + 1` after each step), the maximum of `total_density`
  (without sinks).
- Run: 10 steps, `save_every=4`, `diagnostics_every=3` gave `accessible_times = [0, 0.004, 0.008, 0.01]` and energy records at `t = 0, 0.003, 0.006, 0.009`.

### Single-particle trajectory (`track_particle`)

Set automatically when `sim.baryonic_matter` holds exactly one system and that system has an attribute `N == 1` (a one-particle `Baryons`
or a one-sink `SinkNBody`; run for both; a gas system has no such `N`); a line "Single particle detected: Trajectory tracking enabled." is printed.
At the start of every step the position `positions[0]` at time `step*h` is appended to a buffer, and the position after the last step (`t = total_time`)
is appended after the loop; the buffer is written to `particle_trajectory.csv` at every save step and after the loop. The file therefore has one row for every
time $0, h, \ldots, t_\mathrm{total}$. Run (test): 10 steps, `save_every=4` gave 11 rows, `t = 0 ... 0.01`.

## Restart (`start_step > 0`)

`Evolution_Class.evolve` with `start_step > 0` (reached through `Simulation_Class.resume`): no new folder, no initial snapshot, no initial energy
record, no initial max-location row, no initial radial profile and no initial `max_values` entry. It requires `simulation.snapshot_directory`;
the paths of `energy.csv`, `particle_trajectory.csv`, `max_locations.txt`, `rotational_velocity.dat`, `max_values.csv` are set to that folder; the Scribe state
(`accessible_times`, `wave_values`, `energy_log`, max values) is restored from the checkpoint. `total_density` is recomputed from the restored $\psi$ and baryons,
and the first step uses a full kick. `run_config.json` gets a new `lifecycle` entry with `mode: "resume"`. The sums `E_diss_sponge_total` and
`SinkNBody.E_diss_uldm_total` come back with the checkpoint (`docs/simulation_class.md`).

The text files (`energy.csv`, `max_locations.txt`, `rotational_velocity.dat`, `particle_trajectory.csv`) are opened in append mode and never truncated on a restart;
in the folder of the original run (default) the rows of the steps after the checkpoint are appended again (rows after the last checkpoint that the first
run had already written are then present twice). In a new `output_directory` `Scribe.write_missing_headers` writes the header of `energy.csv`, `max_locations.txt`,
`rotational_velocity.dat` and `particle_trajectory.csv` at the start of the restart if the file does not exist yet (the same header constants as in `Scribe.setup_directories`).
`energy.txt` and `metadata.txt` are rewritten at the end from the restored Scribe state, so they list each time once (run: `accessible_times` `[0, 0.005, 0.01]` after a resume
from step 5 of a 10-step run).

## Output files

All in the run folder `sim.snapshot_directory`. Times are formatted `f"{t:.6f}"` in file names (the initial state is `..._at_time_0.npy`).
Units are the simulation units (default kpc, Gyr, Msun; densities Msun/kpc^3).

| File | Written | Content |
|---|---|---|
| `wf_<i>_snapshot_at_time_<t>.npy` | `t = 0`, every save step, final time (if not a save step) | $\psi_i$, `complex128`, `(N,)*dim` (`np.save`) |
| `total_density_snapshot_at_time_<t>.npy` | same times | $\sum\lvert\psi_i\rvert^2$ + particles + gas + **sinks** (deposited), float64 |
| `baryons_snapshot_at_time_<t>.npy` | every save step and the final time, only with baryons; **not** at `t = 0` | summed deposited density of all baryonic systems including gas and sinks |
| `energy.csv` | header at start; one line per energy record | see below |
| `energy.txt` | once, at the end (`_finalize_evolution`) | the same records from the in-memory log, pandas CSV (`%.15e`), columns `time,K_total,W,E_total,K_flow,U_quantum,K_baryons,W_self,W_static`, then the ratio $W/\lvert E\rvert$ (the `W_over_E` of `energy.csv`, here under the header $W/\lvert E\rvert$), then `E_diss,E_tot_cons`; no `U_iso` |
| `max_values.csv` | only `save_max_vals=True`: rewritten at every energy record and at the end | first two lines `,N<N>` and `,s=<spin>` (`s=None` for spin 0, run), then `step,max_density`; step 0 is the initial state |
| `max_locations.txt` | one row for every time $0, h, \ldots, t_\mathrm{total}$, i.e. `num_steps + 1` rows (`dim == 3`); the rows are buffered and written at save steps and after the loop | header `# time, ix, iy, iz, x, y, z`; position of the maximum of `total_density` (without sinks), indices and coordinates `%.9e`; the coordinates are taken from host copies of the grid axes |
| `density_profiles/density_data_at_time_<t>.csv` | `t = 0`, every save step, final state (`dim == 3`) | header `radius,density`; spherical average of `total_density` (without sinks) around the maximum cell, periodic minimum-image distances, 250 geometric bins from 0.003 to $0.95 L/2$ plus the bin from 0, only bins with cells are written. The centre is the maximum of the same `total_density` the profile is computed from |
| `rotational_velocity.dat` | every save step, for every non-sink baryonic component | header `time,component,R,vphi_mean,vphi_std,weight`; 40 radial bins per component, `%.15e`, empty bins have `nan` and weight 0; details `docs/rotation_curves.md` |
| `rotation_frames.csv` | every save step, per component | header `time,component,center_x,center_y,center_z,bulk_vx,bulk_vy,bulk_vz,axis_x,axis_y,axis_z,rmax,zmax,mass_fraction,enclosed_mass_fraction,axis_coherence,status,length_unit,velocity_unit,mass_unit,time_unit` |
| `particle_trajectory.csv` | header at start; buffered, flushed at save steps and after the loop | `time,x,y,z` of the single tracked particle (see above); empty (header only) otherwise |
| `metadata.txt` | once, at the end | lines `Total steps`, `Time step`, `Total time`, `Method order`, `Number of wave functions`, `Accessible times:` and the comma-separated list |
| `run_config.json` | at the start (`status: "running"`), at the end (`"completed"`) | see below |
| `checkpoints/step_<NNNNNNNN>/`, `checkpoints/latest.json` | every save step and the final step | `docs/simulation_class.md` (*Checkpoints*); the checkpoint refers to the $\psi$ snapshot of the same step instead of copying it |
| `static_potential.npy` | first checkpoint, only with `static_potential` | the evaluated field |

There is no separate gas snapshot file; the gas density is part of `baryons_snapshot_...` and `total_density_snapshot_...`.

### `energy.csv` columns

`time,K_total,W,U_iso,E_total,K_flow,U_quantum,K_baryons,W_self,W_static,W_over_E,E_diss,E_tot_cons`, all `%.15e`, time = `(step + 1) * h` (`0` for the initial record).
Definitions are in *Energy diagnostics*. `W_over_E = W / |E_total|` (`nan` if `E_total == 0`).

### `run_config.json`

Keys: `schema_version` (1), `simulation` (the constructor arguments, class-level switches, `static_potential` as a dotted name or null), `random_seeds`
(`wave_vectors`), `git` (`commit`, `dirty`, from `git rev-parse` / `git status` at the start and at the end; null if git fails), `components` (type, name, count of every baryonic system),
`wave_functions` (packet type, means, momenta, deviations, omega, multiplicity, desired mass), `lifecycle`.
`lifecycle` is a list with one entry per `run_id` (one per `Simulation_Class` object): `run_id`, `started_at`, `mode` (`new`, `resume`, ...), `status`
(`running` while the loop runs, `completed` at the end; stays `running` if the run was killed), `source_checkpoint`, `source_step`, `source_time`,
`parameter_changes`, `schedule` (`start_step`, `save_every`, `diagnostics_every`), `current_step`, `current_time`, `completed_at`.
The file is replaced atomically. A `resume` into the same folder appends a second entry (run).

## Energy diagnostics (`Diagnostics.compute_energy`)

Evaluated on the state the loop holds at the record (for interior steps: after the drift, closing half kick pending, see above).

| Column | Definition |
|---|---|
| `K_flow`, `U_quantum` | per $\psi$ component: $K_\psi = \tfrac12\tilde\hbar^2\int\lvert\nabla\psi\rvert^2dV$ split into the quantum-pressure part $U_q = \tfrac12\tilde\hbar^2\int\lvert\nabla\sqrt\rho\rvert^2dV$ and $K_\mathrm{flow} = K_\psi - U_q$; summed over components (gradients by FFT) |
| `K_baryons` | $\sum$ `kinetic_energy()` of every baryonic system that has it: particles $\tfrac12 m v^2$, sinks, gas $\tfrac12\int\rho v^2dV$ |
| `K_total` | `K_flow + U_quantum + K_baryons` |
| `W_self` | $\tfrac12\int\rho_w\phi_w\,dV + W_{ss} + \tfrac12\int(\rho_w\phi_s + \rho_s\phi_w)dV$, with $\rho_w$ = `total_density` (psi + particles + gas, not sinks), $\phi_w$ its Poisson potential (0 if `use_gravity=False`), $\rho_s$ and $\phi_s$ the deposited density and the analytic potential of all sinks, $W_{ss}$ the sink-sink term (grid integral $\tfrac12\int\rho_s\phi_s dV$, or the analytic pair sum `SinkNBody.potential_energy_analytic` when a sink has `smooth_force`, the default; then $\rho_s$ is the Gaussian-smoothed deposit) |
| `W_static` | $\int(\rho_w+\rho_s)\,\mathrm{Re}\,\phi_\mathrm{static}\,dV$ (no factor 1/2); 0 without `static_potential` (the function is called at every record) |
| `W` | `W_self + W_static` |
| `U_iso` | $\sum$ `gas.internal_energy()` over gas systems: $\int\max(E-\tfrac12\rho v^2,\ \rho e_\mathrm{floor})dV$; 0 without gas |
| `E_total` | `K_total + W + U_iso` (computed in `Scribe.log_energy_detailed`) |
| `E_diss` | cumulative energy removed from the logged quantities: `sim.E_diss_sponge_total` (sponge, booked at every kick by `_book_sponge_energy`) + for every sink system `E_diss_kin_total` + `E_diss_formation_total` + `E_diss_merge_total` + `E_diss_uldm_total` |
| `E_tot_cons` | `E_total + E_diss`; the quantity that is conserved up to the integrator error when everything that dissipates is booked |

Not in any column: a term for the self-interaction potential (`self_int`), and `NBodyGas.E_guard_injected` (the energy added by the internal-energy floor guard).
Units: energy = mass x (length/time)^2 in the simulation units (Msun kpc^2/Gyr^2 by default).

## Cost

Measured by counting calls of `cp.fft.fftn` / `cp.fft.ifftn` around each method (run, N = 16, one wave function, 3D). `Poisson` = one `fftn` + one `ifftn`.

| Operation | `fftn` | `ifftn` |
|---|---|---|
| $\psi$ kick (Poisson solve, shared by all components) | 1 | 1 |
| $\psi$ drift, per wave function | 1 | 1 |
| force grids $-\nabla\Phi$ (`compute_force_grids_from_potential`, 3D) | 1 | 3 |
| energy record, one wave function (K: 2 `fftn` + 6 `ifftn` per component; W: one Poisson) | 3 | 7 |
| energy record, extra per wave function | 2 | 6 |
| sponge, extra per kick (`_book_sponge_energy`, no sinks) | 3 | 1 |
| analytic sink potential, extra per kick and per record | 0 | 1 |

Whole steps (run, one wave function):

| Configuration | `fftn` / `ifftn` per interior step |
|---|---|
| order 2, ULDM only | 2 / 2 |
| order 2, particles | 3 / 5 |
| order 2, particles, `baryon_time_centered_force` | 5 / 9 |
| order 2, one sink system (`smooth_force`) with `sink_accretion` | 7 / 12 |
| order 2, sponge, no baryons | 5 / 3 |
| order 4, ULDM only | 9 / 9 |
| order 6, ULDM only | 15 / 15 |

The last step of an order-2 run has one more kick (+1 / +1; with sinks +1 / +2). Orders 4 and 6 with baryons add the force grids (and the
Poisson solve already counted) at each of their 5 or 7 kicks (by reading, not counted). An energy record adds 3 / 7 (one wave function), 5 / 10 with a sink system.

Optional versus always executed (code reading):

- optional: energy records (`diagnostics_every`), snapshots and checkpoints and radial profile and rotation curves (`save_every`), `save_max_vals`,
  `use_sponge`, `baryon_time_centered_force`, `static_potential`, sink switches.
- every step regardless of options: one `_compute_total_density`, one density-maximum search for `dim == 3` (`argmax` with a host read; the row for
  `max_locations.txt` is built on the host and written at save steps), and the progress bar. The sink propagator is applied only when a sink system exists,
  and zero self-interaction and sponge grids are not added to the kick potential when `self_int` and the sponge are off.

Wall time per step, `Evolution_Class.evolve` only (run 2026-11-23: N = 32, 40 steps, one soliton, order 2, no baryons, RTX 3070 notebook, best of six runs; the values scatter by about 1 to 2 ms between
sessions and `save_every=1` also depends on the disk; small grids are dominated by launch and host-sync latency, do not extrapolate):

| Setting | ms / step |
|---|---|
| `diagnostics_every=1000, save_every=1000` (baseline; one record at `t = 0`) | 15.8 |
| `diagnostics_every=3` (default) | 20.1 |
| `diagnostics_every=1` | 28.7 |
| `save_every=10` | 19.6 |
| `save_every=1` (snapshot, profile, checkpoint every step) | 58.5 |
| `use_sponge=True` | 20.4 |
| `save_max_vals=True` | 15.8 |

## Initialization and repeated calls

`Simulation_Class.evolve` calls `initialize_simulation()` only when it is needed: when no evolution exists yet, or when the previous
run on this object has finished (or an initialization was interrupted by an error). `initialize_simulation()` followed by `evolve()`
therefore initializes once: the `Propagator_Class` and `Evolution_Class` (with its `Scribe` and `Diagnostics`) built by the first call are the
ones the run uses, the time-step check and the sink thresholds are not repeated, and anything changed on `sim.evolution` or
`sim.evolution.scribe` in between (for example `scribe.output_root`) takes effect. The wave functions are collected only once.
`sim.evolution` stays available after the run. Test: `tests/other/test_single_initialization.py`.

The objects built by `initialize_simulation()` read some attributes of the simulation only when they are built: `use_gravity`,
`order_of_evolution`, `h`, `static_potential`, `sink_formation`, and the baryonic components added later are not passed on to an
`Evolution_Class` that already exists. Change them before `initialize_simulation()`, or call it again (it rebuilds everything). `use_sponge`
and `sponge_V0` are the exception: the propagator reads `sim.sponge_potential` live, and assigning either attribute rebuilds it.

Calling `sim.evolve()` again after a finished run builds a new `Evolution_Class` (with a new `Scribe`, tracker and caches; the old one remembers
its last checkpoint step and would skip the final checkpoint). Run, N = 16, 6 steps, sponge on: the wave functions and baryons hold the final state, so the
new run continues from it, counts time from 0, writes a **new** run folder and opens with a half kick, as `start_new_segment` does with unchanged physics.
`E_total` and `E_tot_cons` of its first record equal the last record of the previous run, `sim.E_diss_sponge_total` and the sink `E_diss_*_total`
carry on, and `sim.accessible_times` lists only the new run.

## `use_gravity=False` and sinks

`use_gravity=False` removes the Poisson potential of the density. The analytic sink potential does not depend on it and stays active (run:
`max|phi_grav| = 0`, `max|phi_sink|` unchanged), so $\psi$ and baryons still feel the sinks and `W` still contains the sink terms.

## Using the pieces directly

After `sim.initialize_simulation()` the objects of the loop can be used without `evolve`; no output folder is created by any of the calls
below except where noted. `wf.psi` must be a CuPy array (`evolve` converts it at its start).

| Call | Use | Notes |
|---|---|---|
| `sim.evolution.diagnostics.compute_energy(wave_functions, total_density, t)` | energy components as a dict (`K_total`, `W`, `U_iso`, `K_flow`, `U_quantum`, `K_baryons`, `W_self`, `W_static`, `E_diss`) | no file access; `E_total = K_total + W + U_iso`; run: equals the last row of `energy.csv` |
| `sim.evolution.diagnostics.compute_radial_profile(total_density, ix, iy, iz)` | `(bin_centers, rho_avg)` around a cell | no file access |
| `sim.evolution.diagnostics.compute_rotation_curves(...)` | generator of rotation-curve data of the baryonic components | no file access |
| `sim.propagator.compute_gravity_potential(density)` | Poisson potential of any density grid | honours `use_gravity` and `add_external_density` |
| `sim.propagator.compute_force_grids_from_potential(phi)` | $(F_x, F_y, F_z) = -\nabla\phi$ by FFT | |
| `sim.evolution._compute_total_density(wave_functions)` | $\sum\lvert\psi_i\rvert^2$ plus non-sink baryons | private name |
| `sim.evolution._kick_all_wave_functions(wave_functions, density, is_first, is_last)` | one $\psi$ kick of order 2 (`h`, or `h/2` if either flag is true); changes `psi` in place, returns $(\phi_\mathrm{grav}, \phi_\mathrm{sink})$ | private name; books the sponge energy if a sponge is on |
| `sim.evolution._drift_all_wave_functions(wave_functions)` | one $\psi$ drift of length `h` | private name |
| `sim.evolution.compute_total_energy(...)`, `sim.evolution.scribe.*` | as in the loop | **write into the run folder**, which exists only after `Scribe.setup_directories` |

The kick and drift calls can reproduce the order-2 evolution of pure ULDM without `evolve` (run, N = 16, 5 steps: bitwise identical to `evolve`):

```python
ev = sim.evolution
for step in range(sim.num_steps):
    rho = ev._compute_total_density(sim.wave_functions)
    ev._kick_all_wave_functions(sim.wave_functions, rho, step == 0, False)
    ev._drift_all_wave_functions(sim.wave_functions)
rho = ev._compute_total_density(sim.wave_functions)
ev._kick_all_wave_functions(sim.wave_functions, rho, False, True)       # closing half kick
```

Baryons are not advanced by these calls (that part of the step is inside `_evolve_order_2`); the names starting with an underscore are not a
stable interface.
