(gas-class)=
# Gas (NBodyGas)

{py:class}`NBodyGas <resources.Classes.Nbody_classes.NBodyGas.NBodyGas>` (`resources/Classes/Nbody_classes/NBodyGas.py`) is the gaseous baryonic component: a compressible fluid on the uniform periodic grid of the simulation. Unlike the particle components it stores continuous density, velocity and energy fields (CuPy `float64` arrays), evolves the Euler equations with a dimensionally split finite-volume scheme, and couples to the gravitational potential sourced by all components (ψ, particles, gas, sinks). The thermodynamics is an ideal-gas equation of state with optional exponential cooling. The gas is a supporting component of the ULDM solver. The same file contains the planning helper `free_fall_estimate` ([below](gas-free-fall)).

**Verified against:** branch `working_with_chat`, 2026-11-27, commit `12d53aa`; `NBodyGas.py` and `checkpointing.py` are identical to that commit. Status markers: **[run]** confirmed by a short run on the RTX 3070 notebook (conditions stated at each result), **[test: `name`]** covered by the named test, **[unverified]** only read in the code.

| Page | Content |
|---|---|
| this page | creation and ownership, constructor, state variables and units, public methods, rotation curve, checkpoint and outputs, relation to sinks, `free_fall_estimate` |
| [Numerical scheme](numerics.md) | equations, one `drift` call, the finite-volume sweeps, CFL sub-steps, gravity coupling, floors, cooling |
| [Performance and validation](performance_and_validation.md) | cost, three checked examples (Sod tube, sound wave, free-fall collapse), tests, what is not verified |

See also: [Simulation](sim-add-baryons) (`add_baryons`), [Time evolution](ev-class) (who calls the gas, [one step](ev-order2), [orders 4 and 6](ev-order46)), [Poisson solver and forces](prop-forces) (the force grids the gas receives), [Diagnostics](diag-class) (`U_iso`, `K_baryons`), [Sink formation](../sink_formation.md) (accretion from gas), [Rotation curves](../rotation_curves.md).

(gas-creation)=
## Creation and ownership

The user creates the gas with the simulation as its first argument and registers it with `sim.add_baryons(gas)`; `add_baryons` accepts `Baryons`, `NBodyGas` and `SinkNBody` (any other type raises `TypeError`) and requires that the object was built with the same `Simulation_Class` instance (`ValueError` otherwise), see [Simulation](sim-add-baryons). The simulation keeps the gas in `sim.baryonic_matter`; add it before `initialize_simulation()` if the automatic sink thresholds should use its sound speed ([Sink formation](../sink_formation.md)). Everything below is used by `Evolution_Class`:

| User | What it does with the gas |
|---|---|
| `Evolution_Class.evolve` | with any `NBodyGas` present and `order_of_evolution` other than 2 raises `ValueError` before the loop ([Orders 4 and 6](ev-order46)) |
| `_compute_total_density` | adds `gas.deposit_to_grid()` to the density that sources gravity |
| `_evolve_order_2` | `_set_gas_potential` gives the gas `phi_total` and `potential_update`; then `gas.drift(dt=h, potential_grid=forces_total, ...)` once per step ([drift](gas-drift)) |
| `_perform_sink_accretion`, `check_and_create_sinks` | sinks remove density, momentum and energy from the gas arrays ([sinks](gas-sinks)) |
| `Diagnostics.compute_energy` | `kinetic_energy()` goes to `K_baryons`, `internal_energy()` to `U_iso` ([Energy diagnostics](ev-energy-diagnostics), [Diagnostics](diag-dissipation)) |
| `Diagnostics.compute_rotation_curves` | `RotationCurves.gas_data(gas)` ([rotation curve](gas-rotation)) |
| `Scribe` | the gas density is part of `baryons_snapshot_…` and `total_density_snapshot_…`; the rotation curve is written under `gas.name`; the checkpoint stores the state ([checkpoint](gas-checkpoint)) |

`Evolution_Class` and `Diagnostics` recognize a gas system by the class name (`class.__name__.lower() == "nbodygas"`); `Simulation_Class` uses the rule "name ends with `gas`" for the sink thresholds ([unverified]: a subclass with another name would be handled differently by the two).

(gas-constructor)=
## Constructor

`NBodyGas(simulation, total_mass=None, rho=None, vx=None, vy=None, vz=None, v=None, cs=1.0, cfl=0.4, rho_floor=1e-12, max_substeps=100, name="gas", gamma=5/3, tcool=None, e_floor=1e-10)`

| Argument | Type, shape | Unit (default units) | Meaning and checks |
|---|---|---|---|
| `simulation` | `Simulation_Class` | | read for `dim`, `N`, `dx`, `dV`, `boundaries`; stored as `gas.simulation` |
| `total_mass` | float | Msun | uniform density $M/(N^{\mathrm{dim}}\,\mathrm dV)$; used only when `rho` is `None`; `ValueError` if both are `None` or if both are given |
| `rho` | array `(N,) * dim` | Msun/kpc³ | initial density, copied with `cp.array(..., dtype=float64, copy=True)`; a wrong shape, or a value that is not finite and positive, raises `ValueError` |
| `vx`, `vy`, `vz` | arrays `(N,) * dim` | kpc/Gyr | initial velocity components, default zero arrays, copied like `rho`; shape checked for all three, also those beyond `dim` |
| `v` | list or tuple of `dim` arrays | kpc/Gyr | alternative to `vx, vy, vz` for any `dim`; giving it together with any of them raises `ValueError`; a wrong length or shape raises `ValueError` |
| `cs` | float | kpc/Gyr | reference sound speed; sets the initial internal energy ([below](gas-state)) and is read by the sink code as the gas sound speed; not changed during a run |
| `cfl` | float | 1 | Courant number of the substeps, $0.4$ |
| `rho_floor` | float | Msun/kpc³ | density floor, $10^{-12}$ |
| `max_substeps` | int | 1 | maximum number of CFL substeps in one `drift` call, 100 |
| `name` | str | | label of the component (rotation-curve name, `run_config.json`, checkpoint) |
| `gamma` | float | 1 | adiabatic index, $5/3$ |
| `tcool` | float or `None` | Gyr | cooling time of the internal energy; `None`: no cooling |
| `e_floor` | float | (kpc/Gyr)² | floor of the specific internal energy, $10^{-10}$ |

The constructor reads the grid spacing per axis from `simulation.dx` (a list; `ValueError` unless it has `dim` finite positive entries), keeps $\mathrm dx=\min_d \mathrm dx_d$ for the CFL step and the cell volume `simulation.dV`. `ValueError` is raised for `gamma` not finite or $\le1$, `cfl` outside $(0,1]$, `cs` negative, `tcool` not `None` and $\le0$, `rho_floor` $\le0$, `e_floor` negative (zero is accepted), `max_substeps` $<1$. The input arrays are copied, so `gas.rho`, `gas.vx`, … never alias the arrays of the user (one CuPy array passed as `vx=vy=vz` gives three independent components) **[test: `test_gas_constructor_inputs`]**.

Gas is built for any `dim` of the simulation: the conservation of mass, momentum and energy of one `drift` without gravity was run for `dim` = 1, 2, 3 ([example](gas-example)); the rotation curve needs `dim` = 3 and sinks are 3D. For `dim` < 3 the components `vx, vy, vz` beyond `dim` are zero arrays of the grid shape that are rebuilt after every update. `dim` > 3 is handled in the code (extra components live only in `gas.vel`, gravity acts on the first three) and was not run **[unverified]**.

(gas-state)=
## State variables, units and storage

All arrays are CuPy `float64` of shape `(N,) * dim` (5 arrays for `dim` = 3 plus short-lived temporaries inside a sweep).

| Attribute | Content |
|---|---|
| `rho` | mass density $\rho$ |
| `vel` | list of `dim` velocity arrays; `vx`, `vy`, `vz` are the first three (the same objects as `vel[i]`) |
| `E` | total energy density $E=\rho e+\tfrac12\rho\lvert\mathbf v\rvert^2$ (internal plus kinetic) |
| `cell_volume`, `dx_list`, `dx` | $\mathrm dV$, the spacings per axis, $\min_d \mathrm dx_d$ |
| `cs`, `gamma`, `cfl`, `rho_floor`, `e_floor`, `max_substeps`, `tcool`, `name` | constructor values |
| `E_radiated` | cumulative energy removed by cooling, $\sum(\rho e-\rho e_\mathrm{new})\,\mathrm dV$ |
| `E_guard_injected` | cumulative energy added by the internal-energy guard of the gravity correction ([floors](gas-floors)); class default $0$ |
| `phi_total`, `potential_update` | set by `Evolution_Class` before every drift ([drift](gas-drift)); class default `None` |

The hydro step replaces `rho`, `vel`, `vx`, `vy`, `vz` and `E` by new arrays, so a reference taken before a `drift` does not follow the gas. `vx`, `vy`, `vz` are the same objects as `vel[0]`, `vel[1]`, `vel[2]`: change velocities in place (`gas.vx[:] = ...`) or assign `vel` and the named components together, as `Evolution_Class` and the sink code read both. If the grid spacing is not given as a list in `simulation.dx`, the constructor computes it from `simulation.boundaries` and `N`. `drift` is not atomic: when it raises (`FloatingPointError` from the substeps), the gravity half kick and some hydro substeps may already have been applied, so the call is not to be repeated with a smaller `dt`; restart from a checkpoint instead.

The momentum density is not stored; it is formed as $\rho\mathbf v$ inside each sweep. The pressure is $P=(\gamma-1)\max(E-\tfrac12\rho v^2,\ \rho e_\mathrm{floor})$ and the sound speed $c_s^2=\gamma P/\rho$.

**Initial state.** The constructor sets the specific internal energy to the same value in every cell, $e_0=c_s^2/\big(\gamma(\gamma-1)\big)$, so that $E=\rho e_0+\tfrac12\rho v^2$, $P=\rho c_s^2/\gamma$ and the sound speed equals `cs` everywhere (checked: $c_s^2=9.000$ for `cs` = 3, $\gamma=1.4$ **[run]**), unless $e_0<e_\mathrm{floor}$ (very small `cs`): the diagnostics and the solver then use the floored internal energy, and `cs` itself still has the value that was passed. Densities between 0 and `rho_floor` are accepted by the constructor and floored by the first hydro step ([floors](gas-floors)); the initial velocities must be finite (`ValueError` naming the component, `v[i] must contain finite values`) **[test: `test_gas_constructor_inputs`]**. A different initial pressure or temperature field is set by assigning `gas.E` after construction ([examples](gas-example)). `cs` itself is not updated afterwards.

**Units.** The gas uses the units of the simulation ([Units](sim-units)): by default kpc, Gyr, Msun, so $\rho$ in Msun/kpc³, velocities in kpc/Gyr ($1\ \mathrm{km/s}=1.0227\ \mathrm{kpc/Gyr}$), $P$ and $E$ in Msun/(kpc Gyr²) and energies $E\,\mathrm dV$ in Msun kpc²/Gyr². There is no Boltzmann constant or mean molecular weight: the thermal state is described by $e$ (or `cs`) only. With `use_units=False` the same code runs dimensionless with $G=1$ (the Sod tube below).

(gas-methods)=
## Public methods

| Method | Returns | Content |
|---|---|---|
| `drift(dt, potential_grid, first_step=False, last_step=False)` | `None` | evolves the gas by `dt`, [described here](gas-drift); `first_step` and `last_step` are accepted and not used |
| `deposit_to_grid()` | `gas.rho` (the array itself, not a copy) | what `Evolution_Class` adds to the total density |
| `total_mass()` | float | $\sum\rho\,\mathrm dV$ |
| `total_momentum()` | tuple of 3 floats | $\sum\rho v_d\,\mathrm dV$ for the first three axes, $0.0$ for missing ones |
| `kinetic_energy()` | float | $\tfrac12\sum\rho\lvert\mathbf v\rvert^2\,\mathrm dV$ |
| `internal_energy()` | float | $\sum\max(E-\tfrac12\rho v^2,\ \rho e_\mathrm{floor})\,\mathrm dV$ |
| `total_energy_components()` | `(K, U)` | `kinetic_energy()` and `internal_energy()` |
| `compute_rotation_curve(nbins=40, center=None, zmax=None, rmax=None, axis=None, mass_fraction=0.5, mass_weighted=True)` | four NumPy arrays | [rotation curve](gas-rotation) |

The scalar results (`total_mass`, `kinetic_energy`, `internal_energy`, the entries of `total_momentum` and of `total_energy_components`) are Python floats obtained through a device-to-host transfer. `K + U` equals $\sum E\,\mathrm dV$ to $2\times10^{-16}$ (relative) for states above the floors **[run]**, and `kinetic_energy()` and `internal_energy()` of a known uniform state agree with the closed forms ([example](gas-example)). The remaining methods (underscore names) are the numerical scheme ([Numerical scheme](numerics.md)).

(gas-rotation)=
## Rotation curve

`compute_rotation_curve` builds `RotationCurves(simulation)`, takes `rotation.gas_data(self, center, axis)` and returns the first four values of `RotationCurves.calculate`: `R_centers`, `vphi_mean`, `vphi_std`, `weights` (NumPy arrays; bins without mass are `nan`). `gas_data` uses the grid-cell centres as positions, the gas velocities and the cell masses $\rho\,\mathrm dV$ as weights (`mass_weighted=False` uses unit weights); it raises `ValueError` unless the simulation is 3D. The frame (centre of mass with periodic unwrapping, bulk velocity subtracted, axis from the total angular momentum unless `axis` is given) and the binning are those of `RotationCurves` ([Rotation curves](../rotation_curves.md)). `Diagnostics.compute_rotation_curves` does not call this method: it calls `gas_data` and `calculate` itself with `zmax_gas` (default 1.0) and writes the result under `gas.name` ([Diagnostics](diag-rotation)). The arguments are those of `NBody.compute_rotation_curve` with `mass_weighted` added at the end. A rigidly rotating gas is checked in the [example](gas-example).

(gas-checkpoint)=
## Checkpoint, run configuration and outputs

`checkpointing._save_component` writes `component_<i>_NBodyGas.npz` with the arrays `rho, vx, vy, vz, E` and, as metadata, `name, cfl, rho_floor, max_substeps, gamma, cs, tcool, e_floor, E_radiated, E_guard_injected`. `_restore_component` creates the object with `NBodyGas.__new__` (no constructor call), sets these values (`E_guard_injected` is `0.0` for a checkpoint that lacks it; a stored `rho_ref` of an older checkpoint is ignored) **[test: `test_checkpoint_extras`]**, rebuilds `dim`, `dx_list`, `dx` and `cell_volume` from the simulation and `vel = [vx, vy, vz][:dim]`. Compared attribute by attribute with the original after a save and restore (3D, N = 8, after one drift) **[run]**:

| Attribute | After restore |
|---|---|
| `rho, vx, vy, vz, E`, all constructor values, `E_radiated`, `E_guard_injected`, `dx`, `cell_volume` | identical (arrays bit for bit) |
| `phi_total`, `potential_update` | `None` (class default); `Evolution_Class` sets them again before every drift |
| `_face_work` | absent (it is recomputed in every hydro step) |

One more `drift` with zero force from the saved and from the restored object gave bit-identical arrays **[run]**. For `dim` > 3 the restore keeps only three velocity components **[unverified]**.

`run_config.json` lists the gas only as `{"type": "NBodyGas", "name": ..., "count": null}`; its physical parameters are in the checkpoint only. The energy file has no gas column of its own: the gas enters `K_baryons` (kinetic) and `U_iso` (internal energy with the floor), and thus `E_total`. `E_radiated` and `E_guard_injected` are in no output file and not in `E_diss`; with `tcool` set the energy removed by cooling is therefore not booked in `E_tot_cons` (read in the code, not run **[unverified]**). A restart is described in [Simulation: restart](sim-restart).

(gas-sinks)=
## Relation to sinks

The gas class has no code for sinks; `SinkNBody` and the sink routines change the gas arrays, `Evolution_Class` decides when:

- **Bondi accretion** (`sim.sink_accretion = True`): before every step `_perform_sink_accretion` calls `sink_system.accrete_from_gas(gas, dt=h, sound_speed=gas.cs)`. The sink removes mass from the corner cells of its CIC stencil (`rho` is reduced, then clamped from below by `rho_floor`), `E` is multiplied by the ratio of the new and old density cell by cell (the specific energy and the velocity of the cell are unchanged), and the gas momentum of the removed mass is added to the sink (its velocity follows from momentum conservation). With `bondi_local` the local $c_s=\sqrt{\gamma P/\rho}$ and the gas speed relative to the sink replace the constant `gas.cs` ([Sink formation](../sink_formation.md)). Evolution then recomputes the total density.
- **Sink formation** (`check_and_create_sinks`): the new sink consumes the gas excess above the density threshold within `gas_r_acc_cells` cells (at most the density of the cell); `rho` is reduced in place, `E` scales with the mass, and the thermal energy that leaves with the gas is booked in the dissipated energy of the sink. With `federrath_checks` the gas pressure enters the thermal and the collapse test ([Sink formation](../sink_formation.md)).
- **Thresholds**: the automatic Truelove threshold uses `gas.cs` (`Simulation_Class._estimate_gas_cs_eff`) or the local $\gamma P/\rho$ with `dynamic_threshold`.

Gas feels the sinks through the force grid `forces_total`, which includes the sink potential ([Poisson solver and forces](prop-forces)). The accreted mass is subject to the density floor: where a cell is emptied below `rho_floor` the floor value is restored ([floors](gas-floors)). Accretion and formation with gas were not run for this page **[unverified]**.

(gas-free-fall)=
## `free_fall_estimate`

`free_fall_estimate(mass, radius, G=None, steps_per_t_ff=100, print_summary=True)` (a function of the same module) plans the collapse of a cold uniform gas sphere of `mass` [Msun] and `radius` [kpc]:

$$
\rho_0=\frac{3M}{4\pi R^3},\qquad t_\mathrm{ff}=\sqrt{\frac{3\pi}{32\,G\,\rho_0}},\qquad h=\frac{t_\mathrm{ff}}{\texttt{steps\_per\_t\_ff}},\qquad t_\mathrm{total}=1.3\,t_\mathrm{ff}.
$$

`mass`, `radius` and `G` (if given) must be finite and positive and `steps_per_t_ff` an integer $\ge1$, otherwise `ValueError` **[test: `test_gas_constructor_inputs`]**. It returns the dictionary `{"rho0", "t_ff", "h", "total_time", "steps"}` with `steps = round(1.3 * steps_per_t_ff)` and prints a summary if `print_summary` is true (times in Gyr). `G=None` imports `astropy` and uses $G$ in kpc³/(Msun Gyr²); with `use_units=False` pass `G=1`. $t_\mathrm{ff}$ is the time in which a pressure-free uniform sphere collapses to a point. Every shell follows $r=r_0\cos^2\eta$ with $t/t_\mathrm{ff}=\tfrac2\pi(\eta+\sin\eta\cos\eta)$; the simulated density maximum appears near $t\approx1.05\,t_\mathrm{ff}$ (1.10 at N = 32 and 1.06 at N = 64 with $h=t_\mathrm{ff}/100$, [example](gas-example)). A window `h` much larger than $t_\mathrm{ff}/100$ needs many CFL substeps; when more than `max_substeps` are needed `drift` raises `FloatingPointError` ([substeps](gas-substeps)). The function does not know the box: the periodic images of the sphere and the background density change the collapse slightly. `1.0e12` Msun in 5 kpc gives $t_\mathrm{ff}=5.85$ Myr **[test: `test_gas_free_fall_collapse`]**, $10^{11}$ Msun in 5 kpc gives 18.52 Myr **[run]**.

```{toctree}
:hidden:

numerics
performance_and_validation
```
