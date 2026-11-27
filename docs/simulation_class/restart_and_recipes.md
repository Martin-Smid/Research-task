(sim-restart)=
# Restart and continuation

Both tools start from a checkpoint (or, for `start_new_segment`, a simulation that has just finished in the same script).

| | `resume()` | `start_new_segment()` |
|---|---|---|
| Use when | the run crashed / was killed, or you extend from an intermediate step | the run finished; go on, possibly with changed physics |
| Starting state | any checkpoint except the final step | the **final** state (a loaded checkpoint with `current_step < num_steps` is refused) |
| Output | the same run folder (or `output_directory`) | a new run folder under `output_root` |
| Time argument | `until`: **absolute** end time | `total_time`: **new duration**, counted from the old end |
| Can change | end time, `save_every`, `diagnostics_every` | `h`, `order_of_evolution`, `use_gravity`, `static_potential`, `use_sponge`, `sponge_V0`, `save_max_vals`, `self_int`, `a_s`, `sink_formation` |
| Starts integration | yes (calls `evolve()` itself) | no; call `evolve()` afterwards |

Examples: `examples/resume_aborted_simulation.py`, `examples/start_new_segment.py`, `examples/add_sink_after_relaxation.py`,
`examples/dwarf_sandbox.py`; runnable versions in [Recipes](sim-recipes).

(sim-checkpoints)=
## Checkpoints

Written at every save step and at the final step into `<run>/checkpoints/step_XXXXXXXX/`; `checkpoints/latest.json` points to the newest.

A checkpoint contains:

- the constructor arguments (`simulation_config`, including `output_root` and `class_switches`);
- the wave functions as `complex128` (older checkpoints stay `complex64`, `CONTINUATION.md` issue 7). ψ is **not copied**: the manifest
  names the `wf_<i>_snapshot_at_time_<t>.npy` of the same step, relative to the run folder. Older checkpoints, and those without a
  matching snapshot, hold `wave_<i>.npy` instead;
- `Baryons`, `NBodyGas`, `SinkNBody` (other types raise `TypeError`), rebuilt from an explicit list of attributes. Attributes outside
  those lists are not restored; whether that matters for any gas or sink setting is not verified;
- the external density, the `Scribe` state;
- energy counters `E_diss_sponge_total` and `E_diss_uldm_total` (absent in older checkpoints = 0), so `E_tot_cons` continues after
  `resume`;
- the evaluated static potential, written **once per run** as `<run>/static_potential.npy` at the first checkpoint (the function is not
  called again), referenced by `static_potential_run_file`. The older layout (file inside the checkpoint folder, key
  `static_potential_file`) still loads.

```{warning}
**Keep and copy the whole run folder together**: checkpoints reference files outside their own subfolder.
Not in the checkpoint: `baryonic_model`.
```

(sim-from-checkpoint)=
## `Simulation_Class.from_checkpoint(path, static_potential=None, output_directory=None)`

Rebuilds a simulation from a checkpoint.

- `path`: the run folder, its `checkpoints/` folder, one `step_*` folder, `manifest.json` or `latest.json`. Run folder and
  `checkpoints/` mean the newest checkpoint.
- `static_potential`: optional; the stored field is used. A function passed here takes precedence. Checkpoints written before the field
  was stored contain only the flag and raise `ValueError` unless you pass the function.
- `output_directory`: where output from now on goes (default: the original run folder; created if needed). Earlier snapshots are not
  copied. `output_root` is restored independently.
- Class-level switches are restored (class defaults for older checkpoints), including the process-wide `SinkNBody` attributes
  (see the side-effect warning in [Additional switches](sim-switches)).

The returned object has `is_restart = True`, `current_step` and `current_time` from the manifest, and `snapshot_directory` set.

(sim-resume)=
## `resume(until=None, save_every=None, diagnostics_every=None)`

Continues a simulation loaded with `from_checkpoint()` and returns the final wave-function list. Raises `ValueError` if the simulation was
not created by `from_checkpoint`.

```python
sim = Simulation_Class.from_checkpoint("resources/data/simulation_...")
sim.resume(save_every=50)       # to the original end time
# or: sim.resume(until=2.0)     # to a later absolute time
```

- `until` must be an integer multiple of `h` and later than the checkpoint.
- `save_every` and `diagnostics_every` default to the original values.
- A **final-step** checkpoint cannot be extended: the integrator has already applied its closing half-step → `ValueError`.
  Use `start_new_segment()` or resume from an earlier checkpoint.

```{warning}
Resuming an earlier checkpoint of a finished run **writes into the original run folder**. Nothing is deleted and the existing
snapshots are bitwise unchanged, but the re-run interval is **appended again** to `energy.csv` and `max_locations.txt` (duplicate time
rows), a new checkpoint for an existing step gets a random suffix (`step_XXXXXXXX_<hex>`), `checkpoints/latest.json` points to it and
`run_config.json` gets a new lifecycle entry. Pass `output_directory=` to `from_checkpoint` to keep the original files untouched.
(Observed when resuming from step 5 of a 10-step run.)
```

(sim-start-new-segment)=
## `start_new_segment(total_time, **changes)`

Uses the final state of a finished run as the initial condition of a new run in a new folder. Returns the same simulation, modified in
place. With unchanged physics it is equivalent to one uninterrupted run up to rounding (the endpoint half-kicks compose).

- `total_time` is the **new duration** and must be an integer multiple of `h` (the new `h` if given), else `ValueError`.
- Only the parameters in the table above can be changed; `dim`, `N`, `boundaries` or units raise `ValueError` (they would need remapping).
- Works on a simulation that has just finished `evolve()` in the same script; the source is then `sim.snapshot_directory`.
- Resets step and time to zero, `propagator`, `evolution`, `snapshot_directory`, `accessible_times`; the sponge is rebuilt. Wave
  functions, baryonic components and class-level switches are kept.
- Changes are recorded in `sim._run_parameter_changes` and written to `run_config.json`.
- Components may be added before the next `evolve()` ("relax first, then switch on baryons" is the standard recipe here).

(sim-recipes)=
## Recipes

Complete minimal runs (N = 32, a few steps; each ran on 2026-11-23 on a GPU in under a minute). Run from the repository root and
delete the `simulation_*` folders you create.

### Recipe 1: pure ULDM

```python
from resources.Classes.Simulation_Class import Simulation_Class
from resources.Classes.Wave_vector_class import Wave_vector_class

sim = Simulation_Class(dim=3, boundaries=[(-10.0, 10.0)] * 3, N=32,
                       total_time=0.02, h=0.001)
sim.add_wave_vector(Wave_vector_class(
    simulation=sim, packet_type="resources/solitons/GroundState(1).dat",
    means=[0, 0, 0], st_deviations=[0.5] * 3, momenta=[0, 0, 0],
    mass=1, omega=1, spin=0, desired_soliton_mass=5.0e7, random_seed=42))
sim.evolve(save_every=10)
print(sim.snapshot_directory, sim.accessible_times)   # ... [0, 0.01, 0.02]
```

### Recipe 2: relax, then add a sink

```python
from resources.Classes.Nbody_classes.Sink_N_Body import SinkNBody
# `sim` from Recipe 1 after evolve(), or
# sim = Simulation_Class.from_checkpoint(<run folder of a finished run>)

sim.start_new_segment(total_time=0.01, h=0.001)        # NEW duration; returns sim
sim.add_baryons(SinkNBody(
    simulation=sim, N_sinks=1, initial_masses=[1.0e7],  # Msun
    initial_positions=[[0.0, 0.0, 0.0]],                # kpc
    initial_velocities=[[0.0, 0.0, 0.0]]))
sim.sink_accretion = True                               # optional
sim.evolve(save_every=5)                                # new folder; times [0, 0.005, 0.01]
```

### Recipe 3: restart and continuation

```python
from resources.Classes.Simulation_Class import Simulation_Class

run = sim.snapshot_directory          # Recipe 1 run: save_every=10, 20 steps

# extend from an intermediate step (same folder):
sim = Simulation_Class.from_checkpoint(run + "/checkpoints/step_00000010")
sim.resume(until=0.03, save_every=10) # times [0, 0.01, 0.02, 0.03]

# the run is finished, go on (new folder, new duration):
sim = Simulation_Class.from_checkpoint(run)   # newest checkpoint
sim.start_new_segment(total_time=0.01)        # keeps h
sim.evolve(save_every=10)
```

After `resume(until=0.03)` the newest checkpoint of `run` is the step-30 one, so `from_checkpoint(run)` loads that one.
