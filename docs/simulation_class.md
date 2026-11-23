# Simulation class

`Simulation_Class` (`resources/Classes/Simulation_Class.py`) handles the box, the grid, the time stepping, the units and the
physics switches. It owns every other component (wave functions, baryons, propagator, evolution, output).
This page is a reference for LLM agents: every statement was checked against the code unless it is marked *unverified*
(collected in the last section).

**Verified against:** branch `working_with_chat` on 2026-11-23, after commit `b3f3ca5`: the changes that follow it (checkpoint refers to the psi
snapshot; input handling, CuPy grids, sponge energy, static potential for baryons, stored switches, time-step check, sink config validation)
were read in the code and are described below. Items marked "run" were confirmed by a short run
(N = 16 to 48, at most a few hundred steps; the tests named in the text).
Code is referred to by function name; a line number is given only where the name is not enough.
Sink formation is documented in `docs/sink_formation.md`. Other pages: `docs/user_guide.md` (workflow), `docs/api.md` (autodoc).

## Gotchas

- `N` and `dim` must be `int` (`np.int64` is rejected); `boundaries` must be a `list` (not a tuple) of `(min, max)` pairs of `int`/`float`.
- The grid is periodic and has `N` points per axis **without** the right end point.
- `static_potential` must return a **CuPy** array of shape `(N,)*dim`, is called with the simulation (`f(sim)`) and must not depend on time
  (the field is built once when the evolution is created, but the function is also called by the time-step check, by every energy record and
  by every checkpoint, which stores the evaluated field).
- `add_wave_vector` **adds** wave vectors of the same spin component by component (`psi +=`, in place on the first object);
  they do not become separate fields. `2s+1` components per spin.
- The `mass` argument of the wave function is ignored (the particle mass comes from `m_s`).
- A `Baryons`/`NBodyGas`/`SinkNBody` object must be created with **this** simulation (`add_baryons` raises `ValueError` otherwise).
- `sim.evolve()` calls `initialize_simulation()` itself, and the automatic gas thresholds are resolved there, so add gas **before** `evolve`.
- `start_new_segment` does not call `evolve` (call it afterwards).

## Minimal example

```python
from resources.Classes.Simulation_Class import Simulation_Class
from resources.Classes.Wave_vector_class import Wave_vector_class

sim = Simulation_Class(dim=3, boundaries=[(-10.0, 10.0)] * 3, N=32, total_time=0.02, h=0.001, use_sponge=False)
sim.add_wave_vector(Wave_vector_class(
    simulation=sim, packet_type="resources/solitons/GroundState(1).dat",
    means=[0, 0, 0], st_deviations=[0.5] * 3, momenta=[0, 0, 0],
    mass=1, omega=1, spin=0, desired_soliton_mass=5.0e7))
final_psi = sim.evolve(save_every=10)        # list of Wave_function objects (here 1)
print(sim.snapshot_directory)                # output folder
print(sim.accessible_times)                  # [0, 0.01, 0.02]
```

`evolve` needs a CUDA GPU (CuPy). On Windows, `examples/_runtime.py:configure_cuda_on_windows()` adds the CUDA path before CuPy is
imported. More runs: *Recipes* below.

## Constructor

Signature (positional order): `Simulation_Class(dim, boundaries, N, total_time, h, order_of_evolution=2, m_s=2.5e-22,
sponge_V0=0.6, use_sponge=False, use_gravity=True, static_potential=None, baryonic_model=None, save_max_vals=False,
sink_formation=None, sim_units={...}, use_units=True, self_int=False, a_s=-10e-80, output_root="resources/data")`.

### Simulation properties

| Property | Code name | Expected type | Default |
|---|---|---|---|
| dimension | `dim` | `int` | **required** |
| box size | `boundaries` | `list` of `dim` pairs `(min, max)` | **required** |
| resolution | `N` | `int` | **required** |
| final time | `total_time` | `int` or `float` | **required** |
| time step size | `h` | `int` or `float` | **required** |
| order of evolution | `order_of_evolution` | `int`, one of 2, 4, 6 | `2` |
| units of the simulation | `sim_units` | `dict` (see below) | `{"dUnits": "kpc", "tUnits": "Gyr", "mUnits": "Msun", "eUnits": "eV"}` |
| use physical units | `use_units` | `bool` | `True` |
| save maximal values on the grid | `save_max_vals` | `bool` | `False` |
| folder of the output folders | `output_root` | `str` | `"resources/data"` |

Notes:

- `boundaries`: one `(min, max)` per dimension, numbers only, `min < max`, length equal to `dim` (`unpack_boundaries`, raises
  `BoundaryFormatError`). The grid is `np.linspace(min, max, N, endpoint=False)` per axis, so `dx = (max - min) / N` (stored in the list
  `sim.dx`; `sim.dV` is the cell volume) and the box is periodic. `sim.grids` is a list of `dim` **CuPy** arrays of shape `(N,)*dim`
  (meshgrid, `indexing="ij"`; they take `dim * N^dim * 8` bytes of GPU memory); use `cp.asnumpy` where NumPy is needed. The tuple/list check of `boundaries` itself is done by
  `parameter_check`.
- `total_time`, `h`: `num_steps = round(total_time / h)` if `total_time / h` is an integer within 1e-10 (`0.3 / 0.1` gives 3); otherwise
  `int(total_time / h)` (the run ends earlier than `total_time`) and a `UserWarning` is issued. The wave functions take `num_steps` from the simulation.
- Wrong arguments: `parameter_check` (decorator of `__init__`) raises `MissingArgumentError` or `TypeMismatchError`
  (`resources/Errors/Errors.py`) for a missing or wrongly typed argument; the run no longer exits silently.
- `order_of_evolution`: 2, 4 or 6 (otherwise `ValueError`). **Use 2 for anything with baryons.** With `NBodyGas`, `Evolution_Class.evolve`
  raises `ValueError` unless the order is 2. For particles and sinks, orders 4 and 6 are not a higher-order scheme (the particle drift is
  called with the kick coefficients of the higher-order scheme; `CONTINUATION.md`, archive, issue 2). Pure ULDM runs with orders 4 and 6 start and
  finish (run, N = 32, 10 steps); no test in `tests/` or in the benchmarks covers them, so their accuracy is *unverified*.
- Stability limit on `h` (`check_time_step_restriction`, called from `initialize_simulation`):
  `h_max = 0.5 * min( 4/(3 pi) * dx_min^2 / h_bar_tilde , 2 pi h_bar_tilde / max|V| )`, where `V = phi_gravity + static_potential` (a floor of
  `1e-10` when there is neither). The gravity potential is that of the **initial state** (psi and baryons; the analytic sink potential is left out, its softened peak would dominate), solved
  when the evolution is built, so the check runs after the propagator and the evolution exist. It does not see the potential grow during a
  collapse. A larger `h` raises `ValueError` (default `sim.strict_time_step = True`, run, `tests/other/test_time_step_gravity.py`); with
  `strict_time_step = False` it prints a warning and goes on. Called directly before `initialize_simulation` it uses the static potential only.
  The check protects the propagation of psi: **without any wave function (baryons only) it is skipped** and one line is printed (gas has its
  own CFL substeps, particles are not checked). With `use_gravity=False` the gravity term is left out.
  See *Choosing the time step* in `docs/user_guide.md`.
- `save_max_vals=True`: the maximum of the total density per step is recorded and `max_values.csv` is rewritten with every energy
  record (`Evolution_Class.compute_total_energy`, every `diagnostics_every` steps) and at the end (`Evolution_Class._finalize_evolution`).
  `max_locations.txt` (position of the density maximum, `dim == 3` only) is written regardless of this flag.
- `output_root`: the parent folder of the `simulation_<timestamp>` run folders (created if missing). The `Scribe` reads it when
  the evolution is built, so set it in the constructor (or before `initialize_simulation()`). It is stored in checkpoints
  (`simulation_config`, key `output_root`): `from_checkpoint` restores it and `start_new_segment` keeps it, so a new segment is
  written next to the old runs. `resume` does not use it: it continues in the original run folder (or `output_directory`).
  Checkpoints written before this parameter existed load with the default. Test: `tests/other/test_output_root.py`.
  The default is `resources/data` (git-ignored, very large). The output is never deleted automatically: remove the `simulation_*` folders
  of finished or test runs yourself.

### `sim_units`

A dictionary with four keys; each value is the **name of an astropy unit** (`setup_units`):

| Key | Meaning | Default |
|---|---|---|
| `dUnits` | length | `"kpc"` |
| `tUnits` | time | `"Gyr"` |
| `mUnits` | mass | `"Msun"` |
| `eUnits` | unit in which the particle mass `m_s` is given | `"eV"` |

From them the class derives `mass_s` (`m_s` converted to `mUnits`), `c`, `G`, `h_bar` and `h_bar_tilde = h_bar / mass_s`
(`setup_units`). `m_s` (default `2.5e-22`) is the particle mass in `eUnits`/c^2.
The rest of the code and these docs assume kpc / Msun / Gyr. Other units should work with any names that astropy accepts,
because all constants are converted through `astropy.units` / `astropy.constants`, but **only the default set has been tested**.

### `use_units`

`use_units=False` sets `h_bar = h_bar_tilde = G = c = mass_s = 1` (end of `setup_units`; the propagator repeats it) and switches off the
soliton mass rescaling of file profiles (`Wave_function.__init__`). Used for dimensionless tests, e.g. the Sod shock tube
(`tests/gas/test_gas_sod_shock_tube.py`). Intended for debugging and dimensionless runs (Sod, harmonic oscillator); it probably works for
the other setups too, but this is not guaranteed.

## Physical properties

| Property | Code name | Expected type | Default |
|---|---|---|---|
| gravity (Poisson solver) | `use_gravity` | `bool` | `True` |
| additional static potential | `static_potential` | callable `f(sim) -> CuPy array` | `None` |
| particle mass | `m_s` | `int` or `float` (also NumPy numbers; stored as `float`), in `eUnits`/c^2 | `2.5e-22` |
| absorbing boundary (sponge) | `use_sponge` | `bool` | `False` |
| sponge strength | `sponge_V0` | `int` or `float` (stored as `float`) | `0.6` |
| self-interaction | `self_int` (attribute `sim.use_self_int`) | `bool` | `False` |
| scattering length | `a_s` | `int` or `float` (stored as `float`), in cm | `-10e-80` |
| sink formation | `sink_formation` | `dict` or `None` | `None` |
| legacy baryon profile | `baryonic_model` | `str` or `None` | `None` |

### `use_gravity`

If `False`, the gravitational potential is identically zero (`Propagator_Class.compute_gravity_potential`): ULDM evolves freely
and baryons feel no field of the box (the sink potential is separate and is still computed, unverified for `use_gravity=False`).

### `static_potential`

A function that takes **the simulation object** and returns the potential on the grid (CuPy array of shape `(N,)*dim`):

```python
def harmonic(sim):
    x, y, z = [cp.asarray(g) for g in sim.grids]
    return 0.5 * omega**2 * (x**2 + y**2 + z**2)

sim = Simulation_Class(..., static_potential=harmonic)
```

What the code does with it:

- **psi**: multiplied by `exp(-i h V / h_bar_tilde)` in the kick (`Propagator_Class.compute_static_potential_propagator`), so $V$ is a
  potential **per unit mass**, the same quantity as the gravitational potential $\phi$ (kpc^2/Gyr^2 in code units).
  The propagators are built once, in `Evolution_Class._calculate_coefficients_and_propagators`, so the potential is time independent for psi.
- **Particles, sinks and gas feel it too.** The real part of the potential is evaluated once (`Evolution_Class.static_potential_field`) and
  added to the environment potential that all baryon forces are made from (`Evolution_Class._baryon_environment`, also in the gas
  potential refresh), with `use_gravity=False` as well. psi gets it only through the static propagators, so it is not counted twice.
  Test: `tests/other/test_static_potential_baryons.py` (particle, sink and gas oscillate in a periodic harmonic well, `K + W` with
  `W_static` is conserved to a few per cent, limited by the cell-smoothed `W_static` of a CIC-deposited particle).
  Before this change a test particle in such a well stayed at rest.
- It is also called by `check_time_step_restriction` and in **every energy record** (`Diagnostics._compute_potential_energy`, term
  `W_static`, which includes the baryon and sink density). It should therefore be cheap and side-effect free.
- It is stored once per run as the evaluated field `<run folder>/static_potential.npy`: `from_checkpoint(path)` restores it as a function that returns
  this field, so no function has to be passed (a `static_potential=f` that is passed takes precedence). A checkpoint written before this
  change has only the flag and still raises `ValueError` without `static_potential=f`.
  `start_new_segment(..., static_potential=f)` can change it (the static propagators and the field are rebuilt when the new `Evolution_Class` is made).

Sign: the code adds $V$ to the gravitational $\phi$ (and $\phi < 0$ for attraction), so an **attractive potential is negative**,
e.g. a point mass $V = -GM/r$. A working example is `gravity_potential(simulation, mass_multiplier=1, center=None)` in
`resources/Functions/Schrodinger_eq_functions.py` (point mass, $V = -GM/r$, regularised at $r=0$ by the cell size; the mass is
hard-coded to $10^6$ Msun and the centre defaults to the origin; use `functools.partial` or a lambda to set `mass_multiplier` / `center`).
Not tested for a long time (author's note).

### `use_sponge`, `sponge_V0`

Imaginary absorbing potential near the box edge, to remove waves that would otherwise re-enter through the periodic boundary
(`Simulation_Class._build_sponge_potential`; reference given in the code: Phys. Rev. D 94, 043513 (2016)):
$V_s = -\tfrac{i}{2} V_0 [2 + \tanh((r - r_s)/\delta) - \tanh(r_s/\delta)]\,\Theta(r - r_p)$. Spherical around the box centre; with $r_N$ the
largest half-length of the box: $r_p = \tfrac78 r_N$, $r_s = (r_N + r_p)/2$, $\delta = r_N - r_p$. Stored as `complex64`. It is added to the
dynamic potential of psi (`Propagator_Class.compute_total_potential`), baryons do not feel it. Experimental (`docs/user_guide.md`).
`sponge_V0 = 0.6` is the value from that paper. `use_sponge` and `sponge_V0` are properties: assigning on an existing object rebuilds
`sim.sponge_potential`, which the propagator reads live (`start_new_segment(use_sponge=...)` works too).
The energy that the sponge removes is booked, see *Energy bookkeeping and the sponge*.

### `self_int`, `a_s`

Self-interaction of the ULDM field, with scattering length `a_s` given in **cm** (converted to `dUnits` in
`Propagator_Class.compute_self_interaction_potential`; the default is literally `-10e-80`, i.e. $-10^{-79}$ cm). **Experimental**: the
potential `pref*(psi^2 + 2 rho psi)` (`Propagator_Class.get_self_int_potential`) is not understood yet, see known issue 3 in
`CONTINUATION.md` (archive). Off by default (`tests/other/test_self_int_default.py`); switch it on only if you want it.

### `sink_formation`

`None` (no sink formation) or a dictionary with the configuration of automatic sink creation. One criterion for particles, gas and ULDM
together; a sink is a cell that stays above a density threshold and consumes the particles and gas around it. Full key table, thresholds
and behaviour: **`docs/sink_formation.md`**. The most used keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `"both"` | `"baryons"`, `"gas"` or `"both"`: what counts in the density and is consumed |
| `density_threshold` | `None` | density [Msun/kpc^3] above which a sink forms; overrides the automatic values |
| `include_uldm` | `True` | add the ULDM density to the compared density |
| `federrath_checks` | `False` | require a converging, bound region |
| `dynamic_threshold` | `False` | recompute the Truelove threshold at every check |
| `consecutive_steps`, `check_interval` | `1`, `10` | threshold must hold for this many checks; check every this many steps |
| `gas_r_acc_cells` | `2` | accretion radius in cells |

Unknown keys raise `ValueError` with the closest valid key (`Simulation_Class._validate_sink_config`: the parameters of
`Evolution_Class.enable_sink_particle_formation` plus `baryon_sigma_floor`, `baryon_NJ`, `gas_NJ`, `gas_cs_floor`, `gas_cs_truelove`, `gas_mode`,
`merge_r_cells`, `merge_interval`), in the constructor, `enable_sink_particle_formation` and `start_new_segment`. If no density threshold is
given or can be resolved (and `dynamic_threshold` is off), `initialize_simulation` prints a boxed warning "sinks will never form" with the reason.
Test: `tests/other/test_sink_config_validation.py`.

The dict is copied (`sim._sink_cfg`) and, in `initialize_simulation`, the automatic thresholds are written into it. It can be set or
changed later with `Simulation_Class.enable_sink_particle_formation(**cfg)` (merges into the stored dict, applies at once if the evolution
exists) or `start_new_segment(sink_formation=...)`.

### Class-level switches (set on the instance before `evolve`; not constructor arguments, stored in checkpoints)

The values (with `SinkNBody.bondi_local` and `SinkNBody.uldm_cross_section_scale`) are written to the checkpoint manifest and `run_config.json`
(`checkpointing.simulation_config`, key `class_switches`) and restored by `from_checkpoint`; a checkpoint without the key gives the class defaults.
The `SinkNBody` attributes are class attributes, so loading sets them for the whole process. Test: `tests/other/test_checkpoint_switches.py`.

| Switch | Default | Meaning |
|---|---|---|
| `sim.sink_accretion` | `False` | sinks eat gas and particles (Bondi; `SinkNBody.bondi_local`) before every step |
| `sim.sink_accretion_uldm` | `False` | together with `sink_accretion`: sinks also absorb $\psi$ (`SinkNBody.accrete_from_uldm`, rate $16\pi (GM/c^2)^2 c\rho$, arXiv:2309.02482). `sink.uldm_cross_section_scale` multiplies the rate (1 = physical, which is negligible for a $10^8\,M_\odot$ soliton). The energy taken from $\psi$ is booked into `E_diss` (`sink.E_diss_uldm_total`). Example: `examples/uldm_accretion_bh.py` |
| `sim.sink_merging`, `sim.sink_merge_radius` | `False`, `None` | merge bound sinks closer than the radius [kpc] at every step (`None` = capture radius) |
| `sim.baryon_time_centered_force` | `False` | particles and sinks feel the force averaged over the step (order 2 only): second order in $h$, ~1.7x dearer per step (`tests/particle/test_particle_time_centered_force.py`) |
| `sim.strict_time_step` | `True` | a step above the stability limit raises `ValueError` (`tests/other/test_time_step_strict.py`) |

**Energy bookkeeping and the sponge.** `E_tot_cons` (column of `energy.csv`) is `K_total + W + U_iso + E_diss`; `E_diss` sums the
energy dissipated by sinks (kinetic, formation, merging, absorbed from psi) and, with `use_sponge=True`, the energy removed by the sponge
(`sim.E_diss_sponge_total`). The sponge is the factor `exp(dt Im(V_s) / h_bar_tilde)` in the kick; after every kick
`Evolution_Class._book_sponge_energy` adds `E(psi / factor) - E(psi)` (K by one FFT pair, W from the density change with one Poisson solve;
with sinks present it evaluates the full energy twice). psi is not changed (bitwise equal to a run without the bookkeeping, checked); the
cost is about 1.5x per step with the sponge on (N = 48, no sinks). The sum is stored in checkpoints (`E_diss_sponge_total` in the manifest,
absent = 0) and continues after `resume`. Test: `tests/other/test_sponge_energy.py` (a kicked soliton leaves through the sponge: the worst
deviation of `E_tot_cons` is 1.9e-4 with the bookkeeping, 1.3e-3 without it, 0.8e-4 for the same run without the sponge; it converges with `h`).

Example of a sandbox with everything Gaussian (ULDM + stars + gas, sink formation on, `include_uldm=False`): `examples/dwarf_sandbox.py`.

### `baryonic_model`

Legacy shortcut: if a string is given, `Baryons(self, N_particles=5000, total_mass=53090, init_profile=baryonic_model)` is
added automatically (in `__init__`). Prefer `sim.add_baryons(Baryons(...))` with explicit numbers. Not restored by `from_checkpoint`
(the particles themselves are).

## Objects owned by the simulation

| Attribute | Class | Created by |
|---|---|---|
| `sim.wave_functions` | list of `Wave_function`, the components of the added {py:class}`Wave_vector_class <resources.Classes.Wave_vector_class.Wave_vector_class>` | `add_wave_vector`, filled by `initialize_simulation` |
| `sim.baryonic_matter` | list of {py:class}`Baryons <resources.Classes.Nbody_classes.Baryonic_N_body.Baryons>`, {py:class}`NBodyGas <resources.Classes.Nbody_classes.NBodyGas.NBodyGas>`, {py:class}`SinkNBody <resources.Classes.Nbody_classes.Sink_N_Body.SinkNBody>` | `add_baryons` (and sink formation) |
| `sim.propagator` | {py:class}`Propagator_Class <resources.Classes.Propagator_Class.Propagator_Class>`: FFT propagators, Poisson solver | `initialize_simulation` |
| `sim.evolution` | {py:class}`Evolution_Class <resources.Classes.Evolution_Class.Evolution_Class>`: the time loop | `initialize_simulation` |

The simulation owns the evolution, which in turn owns the {py:class}`Scribe <resources.Classes.Scribe_Class.Scribe>` (all
output) and the {py:class}`Diagnostics <resources.Classes.Diagnostics_Class.Diagnostics>` (energies). They are reached as
`sim.evolution.scribe` and `sim.evolution.diagnostics` (`Evolution_Class.__init__`).
`sim.propagator` and `sim.evolution` are `None` until `initialize_simulation()` has run. After `evolve` the simulation also holds
`combined_psi`, `snapshot_directory`, `accessible_times`, `wave_values`, `current_step`, `current_time`.

## Methods

### `add_wave_vector(wave_vector)`

Adds a ULDM field. Accepts

- a `Wave_vector_class` instance (the normal case), or
- a `list` of `Wave_function` objects; they are appended to `sim.wave_functions` as they are, **without** summing. A single `Wave_function`
  outside a list is not accepted (raises `ValueError`).

A spin-$s$ wave vector has $2s+1$ components, each a separate wave function propagated on its own. You can add as many wave vectors as you
like; vectors of the **same spin are summed component by component** (the first object is modified in place, and its component objects
are shared with the `Wave_vector_class` you passed), vectors of different spin stay separate. The sum is a coherent superposition of
amplitudes, so the mass of the sum is not the sum of the masses where the fields overlap, and the relative phase of two vectors matters:
each vector gets a random polarization coefficient and phase unless `random_seed`, `polarization_coefficients` or `polarization_phases`
are given (`Wave_vector_class`). The wave functions are collected in
`initialize_simulation` (not before). Any error while adding is re-raised as `ValueError`.

| Added | Wave functions in the run |
|---|---|
| spin 0 | 1 |
| spin 0 + spin 0 | 1 (summed) |
| spin 0 + spin 1 | 1 + 3 = 4 |
| 3 x spin 1 | 3 (summed) |

(Run 2026-11-23: counts `[0] -> 1`, `[0, 0] -> 1`, `[0, 1] -> 4`, `[1, 1, 1] -> 3` in `len(sim.wave_functions)` after
`initialize_simulation()`; no test checks it. The comment in `tests/spin/spin_gravity_comparison.py` agrees: "add_wave_vector merges equal spins".)
The `desired_soliton_mass` rescaling happens in `Wave_function.__init__` only if `packet_type` is an existing file and `use_units=True`.

### `add_baryons(system)`

Accepts `Baryons`, `NBodyGas` or `SinkNBody`, or a list of them (anything else raises `TypeError`). The object must have been created with this
simulation, otherwise `ValueError`. Moving a component between simulations is not supported (a component keeps a reference to the grid,
units and propagators of the simulation that built it): create it with the simulation it is going to be added to.

### `add_external_density(rho)`

Replaces the density that sources gravity by a fixed array `rho` (sets `sim.external_density` and `sim.overwrite_density = True`). Every
Poisson solve (`Propagator_Class.solve_poisson`) then uses `rho` **instead of** the density of the wave functions and baryons, so psi
and the particles move in the potential of `rho` only.

What it expects (nothing is validated, the code just uses it):

- a **CuPy** array (the solver calls `cp.mean` and `cp.fft.fftn` on it),
- shape `(N,) * dim`, the same as the grid,
- real, in Msun/kpc^3 (the potential is $-4\pi G\,\rho_k / k^2$); the mean is subtracted before the solve, so a constant offset has no effect,
- fixed in time. It is saved in checkpoints and restored by `from_checkpoint`.

### `initialize_simulation()`

Prepares everything that `evolve` needs: collects the wave vectors into `sim.wave_functions` (skipped when `is_restart`), runs the
time-step check, creates `sim.propagator` and `sim.evolution` (which owns the `Scribe` and the `Diagnostics`) and, if `sink_formation`
is set, resolves the sink thresholds and enables sink formation. It is not necessary to call it: `evolve()` calls it itself.

Exists for the possibility of modifying the objects it creates before the run starts. The output folder no longer needs it:
pass `Simulation_Class(..., output_root="my_runs")`. Overriding `Scribe.output_root` after this call still works (it
overrides the simulation value; it is not stored in checkpoints). The run folder is created when the evolution starts
(`Scribe.setup_directories`, called from `Evolution_Class.evolve`), so the override must come before that. Then start the run through
`sim.evolution.evolve`, **not** `sim.evolve` (that would call `initialize_simulation` again and build a new `Scribe`):

```python
sim.initialize_simulation()
sim.evolution.scribe.output_root = "my_runs"
sim.evolution.evolve(sim.wave_functions, save_every=50)
```

This is the pattern used in `tests/spin/spin_gravity_comparison.py`. When you call `sim.evolution.evolve` directly, `combined_psi`,
`snapshot_directory`, `accessible_times`, `current_step` and `current_time` are **not** set on the simulation.

### `evolve(save_every=None, start_step=0, diagnostics_every=3)`

Runs the simulation: `initialize_simulation()` followed by `Evolution_Class.evolve`, then stores `combined_psi`, `wave_values`,
`snapshot_directory`, `accessible_times`, `current_step = num_steps`, `current_time = total_time` on the simulation and returns the list
of final wave functions. `start_step` is used internally by `resume`; do not set it yourself.
`save_every`: snapshot (and checkpoint) when `(step + 1) % save_every == 0`, plus the initial state at t = 0 and a checkpoint of the final
step; `None` (default) means `max(1, num_steps // 5)`, about 5 snapshots; `1` saves every step (`docs/user_guide.md`, section 3). `diagnostics_every`: an energy record every this many steps
(independent of snapshots).

### `get_wave_function_at_time(time)`

Returns the saved wave function at a saved time (delegates to `Evolution_Class.get_wave_function_at_time`, sum of all components);
raises `ValueError` before the evolution exists. *Unverified* beyond reading the delegation.

### `enable_sink_particle_formation(**cfg)`

See `sink_formation` above and `docs/sink_formation.md`.

## Restart and continuation

Two different situations, two tools. Both start from a **checkpoint** of an earlier run.

| | `resume` | `start_new_segment` |
|---|---|---|
| Use when | the run crashed or was killed | the run finished and you want to go on, or go on with something changed |
| Needs | any checkpoint | a checkpoint of the **final** step (a loaded one with `current_step < num_steps` is refused) or a simulation that just finished `evolve` in the same script |
| Output | same folder (or `output_directory`) | a new folder |
| Time argument | `until`: absolute end time | `total_time`: **new duration**, counted from the end of the old run |
| Can change | only the end time, `save_every`, `diagnostics_every` | `h`, `order_of_evolution`, `use_gravity`, `static_potential`, `use_sponge`, `sponge_V0`, `save_max_vals`, `self_int`, `a_s`, `sink_formation` |

Examples: `examples/resume_aborted_simulation.py`, `examples/start_new_segment.py`, `examples/add_sink_after_relaxation.py`; runnable
versions in *Recipes*. Both paths are exercised by the reference benchmarks (`chats_playground.py`, `check_endpoint_segments` and the
restart comparison) and `tests/other/test_output_root.py` covers the output folder of both.

### Checkpoints

`evolve` writes a checkpoint at every save step (`save_every`) and at the final step (`save_checkpoint` in `checkpointing.py`) into
`<run folder>/checkpoints/step_XXXXXXXX/`; `checkpoints/latest.json` points to the newest one. A checkpoint holds the constructor
arguments (`simulation_config`), all wave functions (`complex128` arrays; older `complex64` checkpoints stay `complex64`, `CONTINUATION.md` issue 7;
psi is not copied: the manifest names the `wf_<i>_snapshot_at_time_<t>.npy` of the same step in the run folder, as a bare file name relative to the run folder, so the
whole run folder must be kept and copied together; checkpoints written without a matching snapshot, and older ones, hold `wave_<i>.npy` instead), the baryonic
components (`Baryons`, `NBodyGas`, `SinkNBody`; any other type raises `TypeError`), the external density and the state of the `Scribe`.
Components are rebuilt from the attributes listed in `_save_component` / `_restore_component`; an attribute outside those lists
is not restored (whether a gas setting outside the list matters is *unverified*). The checkpoint also holds the class-level switches
(in `simulation_config`), `E_diss_sponge_total` and the `SinkNBody` energy `E_diss_uldm_total` (so `E_tot_cons` continues after `resume`; absent in
older checkpoints = 0). The evaluated `static_potential` is written **once per run** as `<run folder>/static_potential.npy` (at the first checkpoint, from
`Evolution_Class.static_potential_field`; the user's function is not called again) and the manifest names it relative to the run folder
(`static_potential_run_file`), like the psi snapshots, so the whole run folder must be kept. Checkpoints of the older layout (the file inside the
checkpoint folder, key `static_potential_file`) still load. Test: `tests/other/test_checkpoint_extras.py`.
Not in the checkpoint: `baryonic_model`.

### `Simulation_Class.from_checkpoint(path, static_potential=None, output_directory=None)`

Rebuilds the simulation from a checkpoint (`checkpointing.load_checkpoint`).

- `path`: the run folder, its `checkpoints/` folder, one `step_*` folder, `manifest.json` or `latest.json`. Run folder and
  `checkpoints/` mean the newest checkpoint (`_resolve_manifest`).
- `static_potential`: not needed (the stored field is used); a function that is passed takes precedence. A checkpoint written before the
  field was stored needs it and raises `ValueError` otherwise.
- `output_directory`: where the files written from now on go. By default the original run folder; a new folder is created
  if needed. Earlier snapshots are not copied.
- `output_root` is stored and restored (see above); `output_directory` only changes where this continuation writes.
- The class-level switches are restored from the manifest (class defaults for an older checkpoint).
- The returned simulation has `is_restart = True`, `current_step`, `current_time` from the manifest, and `snapshot_directory` set.

### `resume(until=None, save_every=None, diagnostics_every=None)`

For a run that stopped. Continues from the loaded step in the same folder and calls `evolve()` itself (no separate call is needed):

```python
sim = Simulation_Class.from_checkpoint("resources/data/simulation_...")
sim.resume(save_every=50)             # to the original end time
sim.resume(until=2.0)                 # or to a later time
```

- `until` must be an integer multiple of `h` and later than the checkpoint step.
- `save_every` and `diagnostics_every` default to the values of the original run.
- A checkpoint of the **final** step cannot be extended to a longer time (the integrator has already applied its closing
  half-step): `ValueError` (run); resume from an earlier checkpoint or use `start_new_segment`.
- It raises `ValueError` unless the simulation was made by `from_checkpoint`.
- Running `resume` on an earlier checkpoint of a finished run **writes into the same run folder** (a new `checkpoints/step_*` for the same
  step gets a random suffix: `step_XXXXXXXX_<hex>`).

### `start_new_segment(total_time, **changes)`

Takes the **final state** of a finished run as the initial condition of a new run, with a new output folder. With unchanged physics it
is the same as one uninterrupted run up to rounding.

- Only the parameters in the table above can be changed; anything else (`dim`, `N`, `boundaries`, units) raises `ValueError`
  because it would need a remapping of the state.
- `total_time` is the **new duration** and must be an integer multiple of `h` (the new `h` if given), otherwise `ValueError` (run).
- It returns the simulation itself, and the changes are remembered in `sim._run_parameter_changes` (written to `run_config.json`).
- Components can be added before `evolve()`; the standard recipe in this project is "relax first, then switch on baryons".
- It also works on a simulation that has just finished `evolve()` in the same script; the source is then `sim.snapshot_directory`
  (run, Recipe 2).
- For an unfinished loaded run use `resume`: a checkpoint with `current_step < num_steps` is refused.
- Resets `propagator`, `evolution`, `snapshot_directory`, `accessible_times`; the sponge potential is rebuilt (so `use_sponge` and
  `sponge_V0` changes take effect). Class-level switches keep the values set on the object.

## Recipes

Complete minimal runs (N = 32, a few steps; run on 2026-11-23 on a GPU in under a minute each, with `output_root` pointing to a
scratch folder). Each needs CuPy and a GPU; run from the repository root. `output_root="resources/data"` is the default and can be
dropped. Delete the `simulation_*` folders you create.

### Recipe 1: pure ULDM

```python
from resources.Classes.Simulation_Class import Simulation_Class
from resources.Classes.Wave_vector_class import Wave_vector_class

sim = Simulation_Class(dim=3, boundaries=[(-10.0, 10.0)] * 3, N=32, total_time=0.02, h=0.001,
                       use_sponge=False, output_root="resources/data")
sim.add_wave_vector(Wave_vector_class(
    simulation=sim, packet_type="resources/solitons/GroundState(1).dat",
    means=[0, 0, 0], st_deviations=[0.5] * 3, momenta=[0, 0, 0],
    mass=1, omega=1, spin=0, desired_soliton_mass=5.0e7, random_seed=42))
sim.evolve(save_every=10)
print(sim.snapshot_directory, sim.accessible_times)      # ... [0, 0.01, 0.02]
```

### Recipe 2: relax, then add a sink (`start_new_segment`)

```python
from resources.Classes.Nbody_classes.Sink_N_Body import SinkNBody
# ... `sim` from Recipe 1, after sim.evolve(...) (or: sim = Simulation_Class.from_checkpoint(<run folder of a finished run>))

sim.start_new_segment(total_time=0.01, h=0.001)          # NEW duration, not absolute time; returns sim
sink = SinkNBody(simulation=sim, N_sinks=1, initial_masses=[1.0e7],
                 initial_positions=[[0.0, 0.0, 0.0]], initial_velocities=[[0.0, 0.0, 0.0]])
sim.add_baryons(sink)
sim.sink_accretion = True                                # optional; off by default; stored in checkpoints and run_config.json
sim.evolve(save_every=5)                                 # writes a NEW folder; accessible_times [0, 0.005, 0.01]
```

The sink is created after the relaxation run; its mass is in Msun, positions in kpc.

### Recipe 3: restart (`from_checkpoint` + `resume`) and continuation

```python
from resources.Classes.Simulation_Class import Simulation_Class

run = sim.snapshot_directory                             # folder of a run made with save_every=10, 20 steps (Recipe 1)
# the run was killed / you want to extend it from an intermediate step:
sim = Simulation_Class.from_checkpoint(run + "/checkpoints/step_00000010")   # or just `run` = newest checkpoint
sim.resume(until=0.03, save_every=10)                    # calls evolve() itself; same folder; times [0, 0.01, 0.02, 0.03]

# the run is finished and you want to go on (new folder, new duration):
sim = Simulation_Class.from_checkpoint(run)              # newest checkpoint = final step of the run
sim.start_new_segment(total_time=0.01)                   # keeps h; call evolve() afterwards
sim.evolve(save_every=10)
```

Notes: after the first `resume(until=0.03)` the newest checkpoint of `run` is the step 30 one, so `from_checkpoint(run)` then loads that
(Recipe 3 as run in this order loaded step 30). Pass `static_potential=f` to `from_checkpoint` if the original run used one.

## Unverified

- Accuracy (not just "runs") of `order_of_evolution` 4 and 6 for pure ULDM; no test or benchmark covers them.
- `use_units=False` for setups other than Sod and the harmonic oscillator; units other than kpc/Msun/Gyr/eV.
- `use_gravity=False` together with sinks (does the sink potential stay active?).
- `get_wave_function_at_time` (only the delegation was read).
- Whether every attribute of `NBodyGas`, `SinkNBody`, `Baryons` that is not in the checkpoint lists falls back to a harmless default after `from_checkpoint`.
- Correlation $\Delta E/\Delta M \approx 140\,(\mathrm{kpc/Gyr})^2$ for sponge-absorbed mass (author's measurement, not re-run).
- The numbers quoted in `docs/sink_formation.md` (Boss & Bodenheimer sink counts, cost per sink).
- The claim in `KOIOS.md` that `evolve()` with `save_max_vals=True` ends in `input()`: no `input(` call exists under `resources/` now, so it looks stale.
- Behaviour of calling `sim.evolve()` a second time on the same (not restarted) object.
