(diag-class)=
# Diagnostics

{py:class}`Diagnostics <resources.Classes.Diagnostics_Class.Diagnostics>` (`resources/Classes/Diagnostics_Class.py`) evaluates the energies, the radial density profile and the rotation curves of
the current state. It writes nothing: the results go to {py:class}`Scribe <resources.Classes.Scribe_Class.Scribe>` ([Scribe](../scribe_class/index.md)) through `Evolution_Class`. The user-level
definitions of the energy columns are on [Energy diagnostics](ev-energy-diagnostics); this reference gives the methods, the formulas as the code evaluates them, the units and the cost.

**Verified against:** branch `working_with_chat`, 2026-11-25, commit `955859c`. `Diagnostics_Class.py` is identical to that commit (`git diff HEAD` is empty). Status markers: **[run]** confirmed by a short run on the RTX 3070 notebook (N = 16 to 64, at most a few dozen steps), **[test: `name`]** covered by the named test, **[unverified]** only read in the code.

| Page | Content |
|---|---|
| this page | creation, interface, every method, radial profile and rotation curves |
| [Equations](equations.md) | kinetic and potential energy, `U_iso`, `E_diss`, sources, units |
| [Performance and validation](performance_and_validation.md) | cost, dependence on `dim`, a runnable checked example, tests, what is not verified |

See also: [Time evolution](ev-class) (who calls it and when), [Propagators](prop-poisson) (the Poisson solver that gives $\phi_w$), [Rotation curves](../rotation_curves.md), [API reference](../api.md) (autodoc).

(diag-creation)=
## Creation and ownership

`Evolution_Class.__init__` creates `self.diagnostics = Diagnostics(simulation, propagator, self._compute_sink_potential_analytic_kspace)`; it exists only after `initialize_simulation()`
(see [Initialization](ev-init)). The arguments are `simulation`, `propagator` and `sink_potential`, a callable without arguments that returns the analytic potential of all sinks on the grid. They are kept
as references and read live. The constructor also creates `RotationCurves(simulation)`. `Diagnostics` has no state that must survive a restart: it is rebuilt with `Evolution_Class`, and the cumulative energies
it reads (`sim.E_diss_sponge_total`, `E_diss_*_total` of the sinks) are stored in the checkpoint and restored by `from_checkpoint` (**[test: `test_checkpoint_extras.py`, `test_sponge_energy.py`]**).
`analytic_sink_energy` is a plain attribute, `False` after construction, and is not stored in a checkpoint.

(diag-interface)=
## The interface to Evolution and Scribe

`Evolution_Class.compute_total_energy` calls `compute_energy`, keeps `K_flow`, `U_quantum`, `K_baryons`, `W_self`, `W_static` as attributes and passes all returned values as floats to
`Scribe.log_energy_detailed`, which forms `E_total`, `W_over_E` and `E_tot_cons`. `Evolution_Class._grid_energy` (the energy of everything on the grid, used to book the energy removed by ULDM accretion
and by the sponge when sinks exist) calls `compute_energy` without `current_time`.

(diag-methods)=
## Methods

| Method | Inputs | Output | Called |
|---|---|---|---|
| `compute_energy(wave_functions, total_density, current_time=None)` | list of wave functions (objects with `.psi` and `calculate_density()`); `total_density`: CuPy `float64` grid, shape `(N,) * dim`, density without sinks; `current_time` is **not used** (kept for old callers) | dictionary with the keys `K_total, W, U_iso, K_flow, U_quantum, K_baryons, W_self, W_static, E_diss` (CuPy 0-d arrays or Python floats; Evolution converts all to `float`) | `Evolution_Class.compute_total_energy` (every energy record), `_grid_energy` |
| `_compute_kinetic_energy(wave_functions)` | wave functions | tuple `(K_flow, U_quantum, K_baryons)`; also stores them and `last_kinetic_energy` on the object | `compute_energy`; Evolution's `_compute_kinetic_energy` wrapper |
| `_compute_potential_energy(wave_functions, total_density, current_time=None)` | as above; `wave_functions` and `current_time` are **not used** (kept for old callers) | tuple `(W_self, W_static, W_total)`; also stores `W_self`, `W_static` on the object | `compute_energy`; Evolution's `_compute_potential_energy` wrapper |
| `compute_radial_profile(total_density, ix, iy, iz, Nbins=250)` | density grid; indices of the centre cell | `(bin_centers, rho_avg)`, NumPy arrays; **returns, does not save** | `Evolution_Class._compute_and_save_radial_profile` |
| `compute_rotation_curves(nbins=40, rmax=None, zmax_gas=1.0, zmax_stars=2.0, mass_fraction=0.5)` | none of the state is passed in; reads `simulation.baryonic_matter` | generator of dictionaries `component_name, R_centers, vphi_mean, vphi_std, weights, frame` | `Evolution_Class._compute_and_save_rotation_curves` |
| `_is_sink_system(component)`, `_is_gas_system(component)` | a baryonic system | `class name.lower().startswith("sink")`; `class name.lower() == "nbodygas"` | internally (`_is_gas_system` also decides which systems enter `U_iso`), and by Evolution (`_is_sink_system` in `_book_sponge_energy`) |

Attributes: `simulation`, `propagator`, `sink_potential` (constructor arguments); `last_kinetic_energy` (`K_flow + U_quantum + K_baryons` of the last kinetic evaluation, read by
`Evolution_Class.last_kinetic_energy`); `analytic_sink_energy` (switch, below); `rotation_curves` (a `RotationCurves` object); `rotation_errors` (number of rotation curves that failed and were skipped; summarized by Evolution at the end of the run); `K_flow`, `U_quantum`, `K_baryons` (set by the
kinetic part) and `W_self`, `W_static` (set by the potential part; they are CuPy 0-d arrays).


(diag-radial)=
## Radial profile

`compute_radial_profile` takes the centre cell `(ix, iy, iz)` (Evolution passes the maximum of `total_density`), forms the minimum-image distance of every cell to the centre cell's
coordinate (`boundaries` give the box size; coordinates from `simulation.grids`, always three axes), bins $r$ in the edges `[0] + geomspace(0.003, 0.95 * 0.5 * min(box), Nbins)` (so `Nbins`
bins; the interval of bin $i$ is $(b_i, b_{i+1}]$) and returns the mean density per bin that holds at least one cell, at the arithmetic bin centres. The centre cell itself ($r = 0$) is counted in the first bin $(0, 0.003]$, whose returned centre is $0.0015$ and whose mean is the density of the centre cell (the cell spacing is much larger than `RADIAL_PROFILE_R_MIN` in all usual grids, so that bin holds only this cell) **[test: `test_radial_profile_center.py`]**. Before 2026-11-25 this cell was dropped (`searchsorted(...) - 1` gave index $-1$ for $r = 0$): density profiles written earlier start at $r$ of one cell spacing and miss the maximum. The lower edge (`RADIAL_PROFILE_R_MIN = 0.003`, a module constant) is a fixed
number in length units of the simulation. The whole grid is copied to the host (`r` and `rho`, each $N^3$ doubles) and binned with `numpy.searchsorted` and `bincount`.


(diag-rotation)=
## Rotation curves

`compute_rotation_curves` loops over `simulation.baryonic_matter`; sink systems are skipped. A gas system (class `NBodyGas`) uses `RotationCurves.gas_data` and `zmax_gas`; any other
system with `positions` and `m_particle` uses `baryon_data` and `zmax_stars`; others are skipped. Names come from the `name` attribute (or `baryons_<i>`) and get `_<i>` appended if
not unique. `RotationCurves.calculate(data, nbins, rmax, zmax, mass_fraction)` finds the component's own centre, bulk velocity and axis and returns $R$, mean and standard deviation of
$v_\phi$, the weights and the `frame` dictionary (see [Rotation curves](../rotation_curves.md)). An exception inside one component is caught and printed as
`[Diagnostics] Warning: rotation curve for <name>: <error>`; the loop continues and that component has no rows for that time.


```{toctree}
:hidden:

equations
performance_and_validation
```
