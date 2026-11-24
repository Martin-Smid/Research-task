# Simulation class

`Simulation_Class` (`resources/Classes/Simulation_Class.py`) configures the computational domain, the grid, physical units, time
integration and the enabled physics. It owns every other component: ULDM wave functions, baryonic particles, gas, sinks, the propagator
and the evolution engine (which in turn owns output and diagnostics).

See also: [User guide](user_guide.md) (workflow), [API reference](api.md) (autodoc), [Sink formation](sink_formation.md).

**Verified against:** branch `working_with_chat`, 2026-11-24. Status markers used below:


| Marker | Meaning |
|---|---|
| **[run]** | confirmed by a short run (N = 16–48, at most a few hundred steps) |
| **[test: `name`]** | covered by the named test in `tests/` |
| **[unverified]** | only read in the code, or a claim carried over without re-running |
| *Code:* … | where the behaviour lives in the source, by function name |

None of the runs are evidence of convergence at production resolution.

## Quick start

Run from the repository root; CuPy and a CUDA GPU are required. On Windows, call
`examples/_runtime.py:configure_cuda_on_windows()` before CuPy is imported.

```python
from resources.Classes.Simulation_Class import Simulation_Class
from resources.Classes.Wave_vector_class import Wave_vector_class
from resources.Classes.Nbody_classes.Baryonic_N_body import Baryons

# 1) box, grid, time. Grids are allocated on the GPU now; nothing is evolved yet.
sim = Simulation_Class(
    dim=3,
    boundaries=[(-10.0, 10.0)] * 3,   # must be a list, not a tuple
    N=32,
    total_time=0.02,
    h=0.001,
)

# 2) ULDM: a soliton profile from a file, rescaled to the requested mass [Msun]
sim.add_wave_vector(Wave_vector_class(
    simulation=sim,
    packet_type="resources/solitons/GroundState(1).dat",
    means=[0, 0, 0], st_deviations=[0.5] * 3,
    momenta=[0, 0, 0], mass=1, omega=1, spin=0,
    desired_soliton_mass=5.0e7, random_seed=42,
))

# 3) baryons: N-body particles. Must be created with THIS simulation.
sim.add_baryons(Baryons(
    simulation=sim, N_particles=2000, total_mass=1.0e6,
    init_profile="hernquist", scale_radius=1.0,
))

# 4) run
final_waves = sim.evolve(save_every=10)  # list of Wave_function objects (here 1)
print(sim.snapshot_directory)           # output folder
print(sim.accessible_times)             # [0, 0.01, 0.02]
```

Default units are kpc, Gyr, Msun. The grid is small and meant to demonstrate the API, not to be a converged model. Omit
`add_baryons()` for a pure ULDM run. More complete runs: [Recipes](#recipes).

## Simulation lifecycle

1. **Construct.** Spatial and Fourier grids, units and the (optional) sponge are created immediately, on the GPU.
2. **Attach components.** Wave vectors, baryonic systems, optional external density. Set the [additional switches](#additional-switches)
   and add gas **now**: automatic sink thresholds are resolved during initialization.
3. **`evolve()`.** Calls `initialize_simulation()` (collect wave functions, build propagator and evolution engine, check the time step,
   resolve sink thresholds), integrates and writes output.
4. **Inspect** the returned wave functions and the output folder. Continue with `resume()` (interrupted run) or `start_new_segment()`
   (finished run); see [Restart and continuation](#restart-and-continuation).

`evolve()` calls `initialize_simulation()` only when it is needed: when no evolution exists yet or the previous run on this object has
finished. After an explicit `initialize_simulation()`, `evolve()` uses the objects that call built, so changes you made on `sim.evolution`
(for example `scribe.output_root`) take effect. A second `evolve()` builds a new propagator, evolution engine and run folder; see
[`initialize_simulation()`](#initialize_simulation). **[run, 2026-11-24]**

## Configuration

### Constructor

```python
Simulation_Class(
    dim, boundaries, N, total_time, h,
    order_of_evolution=2, m_s=2.5e-22,
    sponge_V0=0.6, use_sponge=False, use_gravity=True,
    static_potential=None, baryonic_model=None, save_max_vals=False,
    sink_formation=None,
    sim_units={"dUnits": "kpc", "tUnits": "Gyr",
               "mUnits": "Msun", "eUnits": "eV"},
    use_units=True, self_int=False, a_s=-10e-80,
    output_root="resources/data",
)
```

Missing or wrongly typed arguments raise `MissingArgumentError` or `TypeMismatchError` (`resources/Errors/Errors.py`).
*Code:* `parameter_check`, the decorator of `__init__`.

#### Domain and integration

| Parameter | Type | Default | Description |
|---|---|---|---|
| `dim` | `int` | required | Number of spatial dimensions. Python `int` only (`np.int64` is rejected). |
| `boundaries` | `list` of `dim` pairs | required | One `(min, max)` per axis, numbers, `min < max`, in length units. Must be a `list`. |
| `N` | `int` | required | Grid points per axis. Python `int` only. |
| `total_time` | `int` or `float` | required | Requested duration, in time units. |
| `h` | `int` or `float` | required | Integration step, in time units. |
| `order_of_evolution` | `int` | `2` | 2, 4 or 6 (otherwise `ValueError`). **Use 2 with any baryons.** |
| `sim_units` | `dict` | see signature | [Units](#units). |
| `use_units` | `bool` | `True` | Physical (`True`) or dimensionless (`False`) constants. |
| `save_max_vals` | `bool` | `False` | Record the maximum total density; see [Output](#simulation-state-and-output). |
| `output_root` | `str` | `"resources/data"` | Parent folder of the `simulation_<timestamp>` run folders (created if missing). |

**Grid.** Per axis `np.linspace(min, max, N, endpoint=False)`: periodic, `N` points, the upper endpoint excluded, `dx = (max - min) / N`.
A malformed `boundaries` entry (wrong length, non-numeric, `min >= max`) raises `BoundaryFormatError`.
*Code:* `unpack_boundaries`; the list/tuple check is in `parameter_check`.

**Steps.** If `total_time / h` is an integer within `1e-10`, `num_steps = round(total_time / h)` (`0.3 / 0.1` gives 3). Otherwise
`num_steps = int(total_time / h)`, the run ends **before** `total_time`, and a `UserWarning` is issued. Always choose `total_time` as
an integer multiple of `h` (see also the `current_time` note in [`evolve()`](sim-evolve)). For choosing `h` see
[Time-step restriction](#time-step-restriction).

**Order of evolution.** With `NBodyGas`, `Evolution_Class.evolve` raises `ValueError` unless the order is 2. For particles and sinks,
orders 4 and 6 are **not** a higher-order scheme: the particle drift is called with the kick coefficients of the higher-order ULDM scheme
(`CONTINUATION.md`, archive, issue 2). Pure ULDM with orders 4 and 6 starts and finishes **[run, N = 32, 10 steps]**; no test or
benchmark covers it, so its accuracy is **[unverified]**.

**`output_root`.** Read by the `Scribe` when the evolution engine is built, so set it in the constructor. Stored in checkpoints
(`simulation_config["output_root"]`): `from_checkpoint` restores it, `start_new_segment` keeps it, `resume` ignores it (it continues in the
original run folder). Checkpoints older than this parameter load with the default. The default folder is git-ignored and grows quickly;
output is never deleted automatically. **[test: `tests/other/test_output_root.py`]**

#### Units

`sim_units` is a dict with four keys; each value is the **name of an astropy unit**. Supply all four.

| Key | Quantity | Default |
|---|---|---|
| `dUnits` | length | `"kpc"` |
| `tUnits` | time | `"Gyr"` |
| `mUnits` | mass | `"Msun"` |
| `eUnits` | unit of the particle mass `m_s` (energy/c²) | `"eV"` |

The class derives `mass_s` (`m_s` in `mUnits`), `c`, `G`, `h_bar` and `h_bar_tilde = h_bar / mass_s`. With the defaults, density is in
Msun/kpc³ and potential (per unit mass) in kpc²/Gyr². *Code:* `setup_units`.

All constants pass through `astropy.units` / `astropy.constants`, so other unit names should work, but **only the default set has been
tested**, and the rest of the code base and these docs assume kpc / Msun / Gyr.

**`use_units=False`** sets `h_bar = h_bar_tilde = G = c = mass_s = 1` (end of `setup_units`; the propagator repeats it) and switches off
the soliton mass rescaling of file profiles (`Wave_function.__init__`). Intended for dimensionless tests (Sod shock tube, harmonic
oscillator) **[test: `tests/gas/test_gas_sod_shock_tube.py`]**; other setups probably work but are **[unverified]**.

#### Physics

| Parameter | Type | Default | Description |
|---|---|---|---|
| `use_gravity` | `bool` | `True` | Self-consistent gravitational potential (Poisson solver). |
| `static_potential` | callable `f(sim)` or `None` | `None` | Extra time-independent potential per unit mass; [details](#static-potential). |
| `m_s` | number | `2.5e-22` | ULDM particle mass in `eUnits`/c². NumPy scalars accepted, stored as `float`. |
| `use_sponge` | `bool` | `False` | Absorbing layer at the box edge; [details](#sponge-boundary). |
| `sponge_V0` | number | `0.6` | Sponge strength, stored as `float`. |
| `self_int` | `bool` | `False` | **Experimental** self-interaction (attribute `sim.use_self_int`). |
| `a_s` | number | `-10e-80` | Scattering length in **cm** (the literal default is −10⁻⁷⁹ cm), stored as `float`. |
| `sink_formation` | `dict` or `None` | `None` | Automatic sink formation; [details](#sink-formation-and-accretion). |
| `baryonic_model` | `str` or `None` | `None` | Legacy shortcut; [details](#legacy-baryonic_model). |

**`use_gravity=False`** makes the gravitational potential identically zero (*Code:* `Propagator_Class.compute_gravity_potential`): ULDM
evolves freely and baryons feel no self-consistent field. The static potential stays active. The separate analytic sink potential is
still computed; its behaviour without gravity is **[unverified]**.

### Additional switches

Plain attributes, not constructor arguments. Set them on the instance **before** `evolve()`. They are stored in checkpoints and
`run_config.json` (`simulation_config["class_switches"]`) and restored by `from_checkpoint`; a checkpoint without the key gives the class
defaults. **[test: `tests/other/test_checkpoint_switches.py`]**

| Attribute | Default | Effect |
|---|---|---|
| `sim.sink_accretion` | `False` | Sinks accrete gas and particles (Bondi; `SinkNBody.bondi_local`) before every step. |
| `sim.sink_accretion_uldm` | `False` | Together with `sink_accretion`: sinks also absorb ψ; see [ULDM accretion](#sink-formation-and-accretion). |
| `sim.sink_merging` | `False` | Merge gravitationally bound sinks closer than the merge radius, every step. |
| `sim.sink_merge_radius` | `None` | Merge radius in length units; `None` = capture radius. |
| `sim.baryon_time_centered_force` | `False` | Particles and sinks feel the force averaged over the step (order 2 only). |
| `sim.strict_time_step` | `True` | `True`: a step above the stability limit raises `ValueError`; `False`: warning only. |

**Time-centred force.** Second order in `h` for a time-varying source, at the cost of an extra drift, density deposit and Poisson solve,
about **1.7×** per step. With the switch off the force is frozen at the start of the step.
**[test: `tests/particle/test_particle_time_centered_force.py`]**

**Process-wide side effect.** Checkpoint loading also restores `SinkNBody.bondi_local` and `SinkNBody.uldm_cross_section_scale`. These
are **class** attributes, so loading a checkpoint changes them for every simulation in the Python process.

## Physical models

### Static potential

A callable that receives **the simulation** and returns a **CuPy** array of shape `(N,) * dim`, the potential **per unit mass** (same
quantity as the gravitational φ, kpc²/Gyr² in default units):

```python
omega = 1.0  # inverse time units

def harmonic(sim):
    return 0.5 * omega**2 * sum(g**2 for g in sim.grids)   # sim.grids are CuPy arrays

sim = Simulation_Class(..., static_potential=harmonic)
```

What the code does with it:

- **ψ:** multiplied by `exp(-i h V / h_bar_tilde)` in the kick. The static propagators are built once when the evolution engine is
  created. *Code:* `Propagator_Class.compute_static_potential_propagator`, `Evolution_Class._calculate_coefficients_and_propagators`.
- **Particles, sinks and gas** feel its **real part**: it is evaluated once (`Evolution_Class.static_potential_field`) and added to the
  environment potential from which all baryon forces are computed (`Evolution_Class._baryon_environment` and the gas potential refresh),
  also with `use_gravity=False`. ψ gets it only through the static propagator, so it is not counted twice.
  **[test: `tests/other/test_static_potential_baryons.py`]**: a particle, a sink and gas oscillate in a periodic harmonic well, `K + W`
  including `W_static` is conserved to a few per cent (limited by the cell-smoothed `W_static` of a CIC-deposited particle).
- It is **called again** by `check_time_step_restriction` and in **every energy record** (`Diagnostics._compute_potential_energy`, term
  `W_static`). Keep it cheap, deterministic, time independent and free of side effects.
- The evaluated field is stored once per run as `<run folder>/static_potential.npy`; see [Checkpoints](#checkpoints).

**Sign.** V is added to φ (φ < 0 for attraction), so an **attractive potential is negative**, e.g. a point mass V = −GM/r. Example:
`gravity_potential(simulation, mass_multiplier=1, center=None)` in `resources/Functions/Schrodinger_eq_functions.py` (regularised at
r = 0 by the cell size; mass hard-coded to 10⁶ Msun × `mass_multiplier`; centre defaults to the origin; set the arguments with
`functools.partial` or a lambda). Not tested for a long time (author's note) **[unverified]**.

### Sponge boundary

An imaginary potential near the box edge that absorbs outgoing waves which would otherwise re-enter through the periodic boundary. It
does not change the periodic boundary condition itself. Spherical around the box centre, using the **largest** box half-length, so in a
non-cubic box the faces are not covered equally. Stored as `complex64`. It acts on **ψ only**; baryons do not feel it.
Profile and energy accounting: [Sponge profile and energy accounting](#sponge-profile-and-energy-accounting).

`use_sponge` and `sponge_V0` are properties: assigning them on an existing object rebuilds `sim.sponge_potential`, which the propagator
reads live (`start_new_segment(use_sponge=...)` works too). **Experimental** (see `docs/user_guide.md`): it removes mass and energy from
the field. *Code:* `Simulation_Class._build_sponge_potential`, `Propagator_Class.compute_total_potential`.

### Self-interaction

`self_int=True` adds the ULDM self-interaction with scattering length `a_s` in cm (converted to `dUnits` in
`Propagator_Class.compute_self_interaction_potential`). **Experimental:** the potential `pref*(psi^2 + 2 rho psi)`
(`Propagator_Class.get_self_int_potential`) is not physically understood yet (`CONTINUATION.md`, archive, issue 3). Leave it off for
production runs. **[test: `tests/other/test_self_int_default.py`]** (off by default)

### Sink formation and accretion

`sink_formation` is `None` (no automatic formation) or a configuration dict. One criterion is applied to particles, gas and ULDM together:
a sink forms in a cell that stays above a density threshold, and it consumes the particles and gas around it. Full reference:
**[Sink formation](sink_formation.md)**. Most used keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `"both"` | `"baryons"`, `"gas"` or `"both"`: what counts in the density and is consumed |
| `density_threshold` | `None` | Density [Msun/kpc³] above which a sink forms; overrides automatic values |
| `include_uldm` | `True` | Add the ULDM density to the compared density |
| `federrath_checks` | `False` | Require a converging, bound region |
| `dynamic_threshold` | `False` | Recompute the Truelove threshold at every check |
| `consecutive_steps` | `1` | Threshold must hold for this many checks |
| `check_interval` | `10` | Check every this many steps |
| `gas_r_acc_cells` | `2` | Accretion radius in cells |

```python
sim.enable_sink_particle_formation(
    source="baryons", density_threshold=1e5,
    consecutive_steps=5, check_interval=10,
)
```

- **Validation.** Unknown keys raise `ValueError` with the closest valid key, in the constructor, `enable_sink_particle_formation` and
  `start_new_segment`. Valid keys: the parameters of `Evolution_Class.enable_sink_particle_formation` plus `baryon_sigma_floor`,
  `baryon_NJ`, `gas_NJ`, `gas_cs_floor`, `gas_cs_truelove`, `gas_mode`, `merge_r_cells`, `merge_interval`.
  *Code:* `Simulation_Class._validate_sink_config`. **[test: `tests/other/test_sink_config_validation.py`]**
- **Automatic thresholds** are resolved in `initialize_simulation` from the gas sound speed or the particle velocity dispersion, so add
  those components **before** `evolve()`. For particle thresholds from velocity dispersion without an explicit threshold,
  `baryon_sigma_floor` is required. If no threshold can be resolved and `dynamic_threshold` is off, initialization prints a boxed warning
  "sinks will never form" with the reason.
- The dict is copied to `sim._sink_cfg` and the resolved thresholds are **written into it**, so a resolved value stays explicit after
  `from_checkpoint` and `start_new_segment` (it is not recomputed).

**Accretion** is configured separately by the [switches](#additional-switches). With `sink_accretion` **and** `sink_accretion_uldm`,
sinks absorb ψ at the rate 16π(GM/c²)²cρ (arXiv:2309.02482; *Code:* `SinkNBody.accrete_from_uldm`).
`SinkNBody.uldm_cross_section_scale` multiplies this rate: 1 is physical (negligible for a 10⁸ Msun soliton); any other value changes
the physics. The energy taken from ψ is booked into `E_diss` (`sink.E_diss_uldm_total`). Example: `examples/uldm_accretion_bh.py`.

### Legacy `baryonic_model`

If a string is given, `__init__` adds `Baryons(self, N_particles=5000, total_mass=53090, init_profile=baryonic_model)`. Prefer an explicit
`sim.add_baryons(Baryons(...))`. The shortcut itself is not restored by `from_checkpoint`; its particles are.

## Public API

### `add_wave_vector(wave_vector)`

Adds a ULDM field. Returns `None`. Accepts:

- a `Wave_vector_class` instance (the normal case), or
- a `list` of `Wave_function` objects, appended to `sim.wave_functions` **as they are**, without summation or type validation.

A single `Wave_function` outside a list is not accepted. Any error while adding is re-raised as `ValueError`.

A spin-s vector has 2s+1 components, each propagated as a separate wave function. **Vectors of the same spin are summed component by
component** (coherent superposition, `psi +=` in place on the first vector, whose component objects stay shared with the
`Wave_vector_class` you passed); vectors of different spin stay separate.

| Added before initialization | Wave functions in the run |
|---|---:|
| spin 0 | 1 |
| spin 0 + spin 0 | 1 (summed) |
| spin 0 + spin 1 | 4 |
| 3 × spin 1 | 3 (summed) |

**[run, 2026-11-23]**: `len(sim.wave_functions)` after `initialize_simulation()`; no test checks it.

- Overlapping vectors interfere, so the total mass is **not** the sum of the masses, and the relative phase matters. Each vector gets a
  random polarization coefficient and phase unless `random_seed`, `polarization_coefficients` or `polarization_phases` are given.
- Wave functions are collected into `sim.wave_functions` only in `initialize_simulation()`; add everything that should be combined before.
- `desired_soliton_mass` rescaling happens only if `packet_type` is an existing file **and** `use_units=True`.
- The `mass` argument of the wave function is ignored; the particle mass is `m_s` of the simulation.

### `add_baryons(system)`

Accepts `Baryons`, `NBodyGas`, `SinkNBody`, or a list of them; returns `None`. Other types raise `TypeError`. The object must have been
**created with this simulation** (it keeps references to its grid, units and propagators), otherwise `ValueError`. Components are
appended, not copied.

### `add_external_density(rho)`

Replaces the density that sources gravity by a fixed array (sets `sim.external_density` and `sim.overwrite_density = True`). Every Poisson
solve (`Propagator_Class.solve_poisson`) then uses `rho` **instead of** the density of wave functions and baryons. Returns `None`.

Nothing is validated; the array must be:

- a **CuPy** array (the solver calls `cp.mean` and `cp.fft.fftn`),
- of shape `(N,) * dim`,
- real, in mass/volume units (potential −4πG ρ_k / k²); the mean is subtracted, so a constant offset has no effect,
- fixed in time. It is saved in checkpoints and restored by `from_checkpoint`.

### `initialize_simulation()`

Collects pending wave vectors into `sim.wave_functions` (skipped when `is_restart`), creates `sim.propagator` and `sim.evolution` (which
owns the `Scribe` and `Diagnostics`), runs the [time-step check](#time-step-restriction) with the initial gravitational potential and, if
`sink_formation` is set, resolves thresholds and enables formation. Returns `None`.

You do not need to call it; `evolve()` does. It exists so you can modify the created objects before the run. `sim.evolve()` then reuses
them instead of building new ones **[run, 2026-11-24]**:

```python
sim.initialize_simulation()
sim.evolution.scribe.output_root = "my_runs"          # must come before the run starts
sim.evolve(save_every=50)                              # keeps sim.evolution; sets combined_psi, snapshot_directory, ...
```

Calling `sim.evolution.evolve(sim.wave_functions, save_every=50)` directly (the pattern of `tests/spin/spin_gravity_comparison.py`) also
works, but then `combined_psi`, `snapshot_directory`, `accessible_times`, `current_step` and `current_time` are **not** set on the
simulation. A `Scribe.output_root` override is not stored in checkpoints; for the output location alone, pass `output_root=` to the
constructor.

(sim-evolve)=
### `evolve(save_every=None, start_step=0, diagnostics_every=3)`

Runs `initialize_simulation()` and `Evolution_Class.evolve`, stores `combined_psi`, `wave_values`, `snapshot_directory`,
`accessible_times`, `current_step = num_steps` and `current_time = total_time` on the simulation, and returns the list of final
`Wave_function` objects.

| Parameter | Meaning |
|---|---|
| `save_every` | Snapshot + checkpoint when `(step + 1) % save_every == 0`. `None` → `max(1, num_steps // 5)` (≈ 5 snapshots); `1` saves every step. |
| `start_step` | Internal, used by `resume()`. Do not set it. |
| `diagnostics_every` | Energy record every this many steps, independent of snapshots. |

A fresh run also saves the initial state at t = 0 and writes a checkpoint of the final step even if it is not a regular save step.

> **Known issue:** `current_time` is set to `total_time`, not `num_steps * h`. If `total_time` is not a multiple of `h` (the
> `UserWarning` case), it reports a later time than the run actually reached.

Calling `sim.evolve()` a second time on the same object builds a new propagator, evolution engine and run folder **[run, 2026-11-24]**
and starts again at step 0 from the current wave functions; its numerical meaning is **[unverified]**. Use `start_new_segment()` to
continue a finished run.

### `get_wave_function_at_time(time)`

Returns the saved wave function (sum of all components) at a saved time, by delegation to `Evolution_Class.get_wave_function_at_time`.
Raises `ValueError` before the evolution engine exists. **[unverified]** beyond reading the delegation.

### `enable_sink_particle_formation(**cfg)`

Merges `cfg` into the stored sink configuration, validates keys, resolves automatic thresholds and applies the configuration at once if
the evolution engine exists. Returns `None`. See [Sink formation and accretion](#sink-formation-and-accretion).

## Simulation state and output

| Attribute | Meaning |
|---|---|
| `grids` | List of `dim` **CuPy** coordinate arrays, shape `(N,) * dim`, `indexing="ij"`. Use `cp.asnumpy` for NumPy code. |
| `dx` | List of per-axis spacings. |
| `dV` | Cell volume. |
| `wave_vectors` | Pending wave components grouped by spin (before initialization). |
| `wave_functions` | `Wave_function` objects used for evolution (filled by `initialize_simulation`). |
| `baryonic_matter` | Attached `Baryons`, `NBodyGas`, `SinkNBody` (including sinks formed during the run). |
| `propagator` | `Propagator_Class` (FFT propagators, Poisson solver); `None` before initialization. |
| `evolution` | `Evolution_Class` (time loop); `None` before initialization. Owns `scribe` (output) and `diagnostics` (energies). |
| `combined_psi` | Final wave-function **list** returned by `evolve()`. |
| `snapshot_directory` | Run output folder. |
| `accessible_times` | Saved snapshot times. |
| `wave_values` | Wave output metadata from the `Scribe`. |
| `current_step`, `current_time` | Endpoint after `evolve()` (see the known issue above). |

**Output files.** Run folders are `<output_root>/simulation_<timestamp>`, created when the evolution starts (`Scribe.setup_directories`).
Energies go to `energy.csv`. With `save_max_vals=True`, the maximum total density is recorded every step and `max_values.csv` is rewritten
with every energy record and at the end (`Evolution_Class.compute_total_energy`, `_finalize_evolution`). `max_locations.txt` (position of
the density maximum, `dim == 3` only) is written regardless of the flag.

## Restart and continuation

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
`examples/dwarf_sandbox.py`; runnable versions in [Recipes](#recipes). Both paths are exercised by the reference benchmarks
(`chats_playground.py`, `check_endpoint_segments`, restart comparison). **[test: `tests/other/test_output_root.py`]** (output folders)

### Checkpoints

Written at every save step and at the final step into `<run>/checkpoints/step_XXXXXXXX/`; `checkpoints/latest.json` points to the newest.
*Code:* `save_checkpoint` / `load_checkpoint` in `checkpointing.py`.

A checkpoint contains:

- the constructor arguments (`simulation_config`, including `output_root` and `class_switches`);
- the wave functions as `complex128` (older checkpoints stay `complex64`, `CONTINUATION.md` issue 7). ψ is **not copied**: the manifest
  names the `wf_<i>_snapshot_at_time_<t>.npy` of the same step, relative to the run folder. Older checkpoints, and those without a
  matching snapshot, hold `wave_<i>.npy` instead;
- `Baryons`, `NBodyGas`, `SinkNBody` (other types raise `TypeError`), rebuilt from the attributes listed in `_save_component` /
  `_restore_component`. Attributes outside those lists are not restored; whether that matters for any gas or sink setting is
  **[unverified]**;
- the external density, the `Scribe` state;
- energy counters `E_diss_sponge_total` and `E_diss_uldm_total` (absent in older checkpoints = 0), so `E_tot_cons` continues after
  `resume`;
- the evaluated static potential, written **once per run** as `<run>/static_potential.npy` at the first checkpoint from
  `Evolution_Class.static_potential_field` (the function is not called again), referenced by `static_potential_run_file`. The older
  layout (file inside the checkpoint folder, key `static_potential_file`) still loads.

**Keep and copy the whole run folder together**: checkpoints reference files outside their own subfolder.
Not in the checkpoint: `baryonic_model`. **[test: `tests/other/test_checkpoint_extras.py`]**

### `Simulation_Class.from_checkpoint(path, static_potential=None, output_directory=None)`

Rebuilds a simulation from a checkpoint.

- `path`: the run folder, its `checkpoints/` folder, one `step_*` folder, `manifest.json` or `latest.json`. Run folder and
  `checkpoints/` mean the newest checkpoint (`_resolve_manifest`).
- `static_potential`: optional; the stored field is used. A function passed here takes precedence. Checkpoints written before the field
  was stored contain only the flag and raise `ValueError` unless you pass the function.
- `output_directory`: where output from now on goes (default: the original run folder; created if needed). Earlier snapshots are not
  copied. `output_root` is restored independently.
- Class-level switches are restored (class defaults for older checkpoints), including the process-wide `SinkNBody` attributes.

The returned object has `is_restart = True`, `current_step` and `current_time` from the manifest, and `snapshot_directory` set.

### `resume(until=None, save_every=None, diagnostics_every=None)`

Continues a simulation loaded with `from_checkpoint()` and returns the final wave-function list. Raises `ValueError` if the simulation was
not created by `from_checkpoint`.

```python
sim = Simulation_Class.from_checkpoint("resources/data/simulation_...")
sim.resume(save_every=50)       # to the original end time
# or: sim.resume(until=2.0)     # to a later absolute time
```

- `until` must be an integer multiple of `h` and later than the checkpoint.
- `save_every` and `diagnostics_every` default to the original values.
- A **final-step** checkpoint cannot be extended: the integrator has already applied its closing half-step → `ValueError` **[run]**.
  Use `start_new_segment()` or resume from an earlier checkpoint.

> **Caution:** resuming an earlier checkpoint of a finished run **writes into the original run folder**. **[run, 2026-11-24]** (resume from
> step 5 of a 10-step run): nothing is deleted and the existing snapshots are bitwise unchanged, but the re-run interval is **appended again**
> to `energy.csv` and `max_locations.txt` (duplicate time rows), a new checkpoint for an existing step gets a random suffix
> (`step_XXXXXXXX_<hex>`), `checkpoints/latest.json` points to it and `run_config.json` gets a new lifecycle entry. Pass
> `output_directory=` to `from_checkpoint` to keep the original files untouched.

### `start_new_segment(total_time, **changes)`

Uses the final state of a finished run as the initial condition of a new run in a new folder. Returns the same simulation, modified in
place. With unchanged physics it is equivalent to one uninterrupted run up to rounding (the endpoint half-kicks compose).

- `total_time` is the **new duration** and must be an integer multiple of `h` (the new `h` if given), else `ValueError` **[run]**.
- Only the parameters in the table above can be changed; `dim`, `N`, `boundaries` or units raise `ValueError` (they would need remapping).
- Works on a simulation that has just finished `evolve()` in the same script; the source is then `sim.snapshot_directory` **[run]**.
- Resets step and time to zero, `propagator`, `evolution`, `snapshot_directory`, `accessible_times`; the sponge is rebuilt. Wave
  functions, baryonic components and class-level switches are kept.
- Changes are recorded in `sim._run_parameter_changes` and written to `run_config.json`.
- Components may be added before the next `evolve()` ("relax first, then switch on baryons" is the standard recipe here).

## Recipes

Complete minimal runs (N = 32, a few steps; each ran on 2026-11-23 on a GPU in under a minute **[run]**). Run from the repository root and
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

## Numerical considerations

### Grid memory

The coordinate grids alone take `dim · N^dim · 8` bytes of GPU memory (float64), allocated in the **constructor**. Fourier grids, wave
functions, propagators, the `complex64` sponge and temporaries come on top. Example: `dim = 3`, `N = 256` → 0.4 GB for the coordinates
alone.

### Time-step restriction

For runs with wave functions, initialization checks

$$
h_{\max}=\frac12\min\left(
\frac{4\,\Delta x_{\min}^2}{3\pi\tilde{\hbar}},\;
\frac{2\pi\tilde{\hbar}}{\max|V|}
\right),
\qquad \tilde\hbar=\hbar/m_s,
$$

where V = φ_gravity + V_static, with a floor of `1e-10` when neither is present. *Code:* `check_time_step_restriction`.

- φ_gravity is the potential of the **initial state** (ψ and baryons), solved when the evolution engine is built, so the check runs after
  the propagator and evolution exist. The analytic sink potential is left out (its softened peak would dominate).
- With `use_gravity=False`, or when called directly before `initialize_simulation()`, only the static potential enters.
- `h > h_max` raises `ValueError` (`strict_time_step = True`) or prints a warning (`False`).
  **[test: `tests/other/test_time_step_gravity.py`, `tests/other/test_time_step_strict.py`]**
- **Skipped** (one line printed) when there are no wave functions: gas has its own CFL substeps, particle steps are not checked.
- It is an **initial-state** criterion. It does not see the potential grow during collapse and is not adaptive time stepping. See
  *Choosing the time step* in `docs/user_guide.md`.

### Sponge profile and energy accounting

Profile (Phys. Rev. D 94, 043513, 2016; `sponge_V0 = 0.6` is the value from that paper):

$$
V_s(r)=-\frac{iV_0}{2}\left[2+\tanh\!\left(\frac{r-r_s}{\delta}\right)-\tanh\!\left(\frac{r_s}{\delta}\right)\right]\Theta(r-r_p),
$$

with r_N the largest box half-length, r_p = 7r_N/8, r_s = (r_N + r_p)/2, δ = r_N − r_p, r the distance from the box centre; the code
uses a strict `r > rp` mask.

The kick multiplies ψ by `exp(dt · Im(V_s) / h_bar_tilde)`. After every kick `Evolution_Class._book_sponge_energy` adds
`E(ψ / factor) − E(ψ)` to `sim.E_diss_sponge_total` (K by one FFT pair, W from the density change with one Poisson solve; with sinks
present the full energy is evaluated twice). ψ itself is unchanged: bitwise equal to a run without the bookkeeping (checked).

`energy.csv` reports

```
E_tot_cons = K_total + W + U_iso + E_diss
```

where `E_diss` sums energy dissipated by sinks (kinetic, formation, merging, absorbed from ψ) and the sponge. It is a bookkeeping
diagnostic, not a guarantee of exact conservation.

| Run (kicked soliton leaving through the sponge) | Worst deviation of `E_tot_cons` |
|---|---|
| sponge, with bookkeeping | 1.9 × 10⁻⁴ |
| sponge, without bookkeeping | 1.3 × 10⁻³ |
| same run without sponge | 0.8 × 10⁻⁴ |

The deviation converges with `h`. Cost: about **1.5×** per step with the sponge on (N = 48, no sinks).
**[test: `tests/other/test_sponge_energy.py`]**

## Validation status

| Feature | Evidence |
|---|---|
| Initial time-step restriction | `tests/other/test_time_step_gravity.py`, `tests/other/test_time_step_strict.py` |
| Static potential for baryons | `tests/other/test_static_potential_baryons.py` |
| Checkpoint switches and extra fields | `tests/other/test_checkpoint_switches.py`, `tests/other/test_checkpoint_extras.py` |
| Output folders, resume and new segment | `tests/other/test_output_root.py`; reference benchmarks in `chats_playground.py` |
| Sponge energy bookkeeping | `tests/other/test_sponge_energy.py` |
| Time-centred particle forces | `tests/particle/test_particle_time_centered_force.py` |
| Sink configuration keys | `tests/other/test_sink_config_validation.py` |
| Dimensionless gas | `tests/gas/test_gas_sod_shock_tube.py` |
| Self-interaction off by default | `tests/other/test_self_int_default.py` |
| Same-spin summation counts, recipes | short runs, 2026-11-23 (no test) |

**Unverified:**

- Accuracy (not just "it runs") of `order_of_evolution` 4 and 6 for pure ULDM.
- `use_units=False` beyond Sod and the harmonic oscillator; units other than kpc / Msun / Gyr / eV.
- The sink potential with `use_gravity=False`; the physical formulation of self-interaction.
- `get_wave_function_at_time` (only the delegation was read).
- Whether attributes of `NBodyGas`, `SinkNBody`, `Baryons` outside the checkpoint lists fall back to harmless defaults after
  `from_checkpoint`.
- Numerical behaviour of calling `sim.evolve()` twice on the same, non-restarted object.
- The correlation ΔE/ΔM ≈ 140 (kpc/Gyr)² for sponge-absorbed mass (author's measurement, not re-run).
- The numbers quoted in `docs/sink_formation.md` (Boss & Bodenheimer sink counts, cost per sink).
- The claim in `KOIOS.md` that `evolve()` with `save_max_vals=True` ends in `input()`: no `input(` call exists under `resources/` now,
  so it looks stale.
