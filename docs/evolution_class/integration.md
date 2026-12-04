(ev-one-step)=
# Integration scheme

Notation: `h` time step, `t_n = n h`, `step` the zero-based loop index; a step advances $t_n \to t_{n+1}$. ψ is evolved by split-step Fourier:
a **kick** multiplies $\psi$ by $\exp(-i\,h\,\alpha\,V/\tilde\hbar)$ in real space, a **drift** multiplies $\hat\psi$ by
$\exp(-i\,h\,\alpha\,\tilde\hbar k^2/2)$ in Fourier space (`Propagator_Class`), with $\tilde\hbar=\hbar/m_s$ and $\alpha$ a coefficient of the scheme (not the speed of light $c$ of the units).
`total_density` is $\sum_i \lvert\psi_i\rvert^2$ plus the deposited density of all baryonic systems **except sinks**
(`_compute_total_density`); sinks act through an analytic potential (`_compute_sink_potential_analytic_kspace`).

(ev-loop)=
## The loop, in call order

For `step` in `range(start_step, num_steps)`:

1. If `track_particle`: append the position of the single particle at time `step*h` to a buffer (see [Single-particle trajectory](ev-trajectory)).
2. `dim == 3`: add a row to the `max_locations.txt` buffer: the density maximum of `total_density` at $t_n$. The maximum (`_density_max_location`,
   one `argmax`) is found once per state, right after `total_density` is computed (before the loop and at the end of every step), and reused
   for the next row and for the radial profile.
3. `save_step = (step + 1) % save_every == 0`.
4. If `sim.sink_accretion`: `_perform_sink_accretion` (needs a sink system with `N > 0`, otherwise it returns): particles are absorbed
   (`accrete_from_baryons`), gas is accreted (`accrete_from_gas`, `dt = h`), with `sim.sink_accretion_uldm` also ψ (`accrete_from_uldm`;
   the energy taken is booked into `E_diss_uldm_total`), then `drain_reservoir(h)`. `total_density` is recomputed afterwards.
5. If `sim.sink_merging`: `_perform_sink_merging` (`merge_close_sinks`; no density recomputation, sinks are not in the density).
6. `_check_and_form_sinks(step, wave_functions)`: does nothing unless sink formation is enabled and `step % check_interval == 0`. A new sink is
   merged into the sink system (`SinkNBody.merge_or_create`, appended to `sim.baryonic_matter`) and `total_density` is recomputed.
   The merge of close sinks after a formation (`merge_close_sinks` with `merge_r_cells`, `bound_check=True`) runs only in a step in which a sink was
   formed, and only if `step % merge_interval == 0` and the system holds more than one sink; otherwise merging is done only by `sim.sink_merging` (step 5).
7. `_perform_evolution_step` (below): kick, drift, kick for ψ and the baryons. With `save_max_vals` it then records the maximum of the density
   at step `step + 1`.
8. `total_density` is recomputed (state at $t_{n+1}$) and its maximum found. If `(step + 1) % diagnostics_every == 0`: energy record at time
   `(step + 1) * h` (with `save_max_vals` it also rewrites `max_values.csv`).
9. If `save_step`, in this order: radial density profile (`dim == 3`, centred on the maximum of step 8) → deposit all baryonic densities →
   `Scribe.save_snapshots` → `save_checkpoint` → flush the trajectory and `max_locations.txt` buffers → rotation curves of all baryonic components.

After the loop: the row of the final state in `max_locations.txt` and the radial profile of the final state, the final position of a tracked
particle, both buffers flushed, `Scribe.save_final_state`, a checkpoint of the final step (if the last save step was not it), and
`_finalize_evolution` (`metadata.txt`, `energy.txt`, `max_values.csv` if enabled, `run_config.json` status `completed`).

`_perform_evolution_step` dispatches on the order (2, 4, 6; anything else raises `ValueError`) with `is_first = (step == 0)` (false after a
restart) and `is_last = (step == num_steps - 1)`.

(ev-order2)=
## Order 2

Leapfrog kick–drift–kick with the interior kicks merged; coefficient `{'full': 1.0}`.

1. **ψ kick** (`_kick_all_wave_functions`) with `dt = h`, times `0.5` if `is_first`, else `1.0`: the full kick is the closing half kick of the
   previous step plus the opening half kick of this one. It uses `total_density` at $t_n$: $\phi$ is the Poisson solution (zero if
   `use_gravity=False`; the density of `add_external_density` replaces it), the analytic sink potential is added (zero if `use_gravity=False`), and for every component
   $V = \phi + V_\mathrm{self\text{-}int} + V_\mathrm{sponge}$ (complex with a sponge) times the precomputed static-potential propagator. With a
   sponge, `_book_sponge_energy` adds the removed energy to `sim.E_diss_sponge_total`. It returns $(\phi_\mathrm{grav}, \phi_\mathrm{sink})$.
2. **Baryons** (if any): the same $\phi$ is reused; `_baryon_environment` adds the real part of `static_potential`; `forces_total` =
   $-\nabla(\phi_\mathrm{env}+\phi_\mathrm{sink})$ by FFT; sinks get `forces_environment` (without the sink potential; the pull of other
   sinks is added inside `SinkNBody`); `_set_gas_potential` hands gas its potential and a refresh callback. Then every system's
   `drift(dt=h, ...)` is called: **one full step of its own integrator** from $t_n$ to $t_{n+1}$ with the force frozen at $t_n$.
   - particles (`NBody.drift`): kick–drift with sub-steps, `n = max(ceil(h/dt_vel), ceil(h/dt_acc))` clipped to 1…50, `dt_vel = 0.25 dx / v_max`,
     `dt_acc = 0.2 sqrt(dx / a_max)`; the force is interpolated (trilinear/CIC) from the fixed grid at the current positions; periodic wrap.
     `first_step` / `last_step` are accepted and not used.
   - sinks (`SinkNBody.drift`): the same, after the grid force is Gaussian-smoothed if `smooth_force` (default `True`).
   - gas (`NBodyGas.drift`): gravity half kick, hydro in CFL sub-steps (`max_substeps`), gravity half kick with the potential refreshed from the
     new gas density (second order in time). Gas always gets `forces_total`, also with the time-centred force.
3. **ψ drift** by `h` (`_drift_all_wave_functions`).
4. Only if `is_last`: density recomputed and the closing half kick applied (`dt = h/2`).

```{warning}
**State at interior times.** At every interior time the saved, checkpointed and diagnosed ψ is the state right after the drift; the
closing half kick is still pending and is applied together with the opening half kick of the next step. For a real potential $\lvert\psi\rvert^2$ equals that of a
run that ends there (relative difference 3e-17, measured without a sponge); with a sponge the kick is complex and also changes the modulus, so this
equality does not hold. The phase differs (0.016 of the maximum after 5 steps at N = 16); a half kick applied by hand to
the snapshot reproduced the final state of a 5-step run exactly. At `t = total_time` the closing kick has been applied. A restart from
a checkpoint continues with a full kick; `start_new_segment` starts with a half kick.
```

(ev-time-centred)=
## Time-centred force

`sim.baryon_time_centered_force` (default `True`; order 2 only; particles and sinks, not gas; `False` keeps the force frozen at the start
of the step). The force is replaced by
$(F_{t_n} + F_{\text{predicted } t_{n+1}})/2$. The predicted end force comes from a trial drift: particles and sinks drift with the start force,
ψ drifts (its density does not depend on the baryons, so this is the real ψ drift and step 3 is skipped), the gravity fields are rebuilt from the
new density, and the particles are put back to their saved positions and velocities. It costs one more Poisson solve and one more set of force
FFTs per step ([Cost](ev-cost)). With `use_gravity=False` the predictor is skipped (the fields are fixed in time, so the end force equals the start force and the result is the same).

(ev-order46)=
## Orders 4 and 6

Fixed compositions of kicks and drifts. There is no edge halving: every kick has its full coefficient, so boundary kicks of consecutive steps
are not merged, and `is_first` / `is_last` are not used.

| Order | Sequence (K = kick, D = drift; length = coefficient × `h`) | Coefficients |
|---|---|---|
| 4 | K(v2) D(t2) K(v1) D(t1) K(v0) D(t1) K(v1) D(t2) K(v2) | v0 = 0.55293, v1 = −0.29919, v2 = 0.52272; t1 = 6/11, t2 = −1/22 |
| 6 | D(v1) K(t1) D(v2) K(t2) D(v3) K(t3) D(v4) K(t4) D(v4) K(t3) D(v3) K(t2) D(v2) K(t1) D(v1) | drifts v1…v4 = 0.39226, 0.51004, −0.47105, 0.06875; kicks t1…t4 = 0.78451, 0.23557, −1.17768, 1.31519 |

Kicks and drifts each sum to 1 (checked). Negative coefficients are negative-time sub-steps. The names are swapped between the orders: in order 4
`v*` are kicks and `t*` drifts, in order 6 `v*` are drifts and `t*` kicks.

At **every kick** the density is recomputed, ψ is kicked with its coefficient and, if there are baryons, the forces are rebuilt and every
baryonic system's `drift(dt = h * coefficient, ...)` is called: a full integrator call of that duration at every kick, while ψ drifts with
different coefficients in between. A negative `dt` is passed to particles and sinks. The time-centred force is read only by the order-2 step.

```{warning}
Gas raises `ValueError` for a negative `dt`, therefore `Evolution_Class.evolve` raises `ValueError` before the loop when gas is present and
the order is not 2. The accuracy of orders 4 and 6 for baryons is not claimed (see `order_of_evolution` in
[Simulation class](../simulation_class/configuration.md)); pure ULDM runs start and finish.
```
