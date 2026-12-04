# Sink formation

Reference for the `sink_formation` argument of `Simulation_Class` (key table and a short summary are in
`docs/simulation_class/index.md`). Written for LLM agents; verified against commit `b3f3ca5` (2026-11-23) by reading the code unless a
statement says otherwise.

Code path: `Simulation_Class.__init__` stores the dict in `sim._sink_cfg` -> `Simulation_Class.initialize_simulation` calls
`Simulation_Class._resolve_sink_thresholds` (fills automatic thresholds, **overwrites** `sim._sink_cfg` with the resolved
dict) -> `Evolution_Class.enable_sink_particle_formation` (stores the settings, builds a `SinkFormationTracker`) ->
`Evolution_Class._check_and_form_sinks` (every step of the loop) -> `check_and_create_sinks` and `SinkNBody.merge_or_create`
(`resources/Classes/Nbody_classes/Sink_N_Body.py`).

## Configuration keys

`Evolution_Class.enable_sink_particle_formation(**cfg)` takes the keys below. Unknown keys passed directly to it are swallowed
(`**kwargs`), but `Simulation_Class` validates the dict first (`_validate_sink_config`) and raises `ValueError` for an unknown key. `merge_r_cells` and `merge_interval` are read directly from `sim._sink_cfg`
in `Evolution_Class._check_and_form_sinks`.

| Key | Default | Meaning |
|---|---|---|
| `source` | `"both"` | what counts in the density **and** is consumed: `"baryons"` (particles), `"gas"` or `"both"`; anything else raises `ValueError` |
| `density_threshold` | `None` | total density [Msun/kpc^3] above which a sink seed appears. **Overrides every automatic value.** If `None`: `gas_density_threshold`; if that is `None` too, no sink ever forms (a boxed warning is printed) |
| `gas_density_threshold` | `None` | if `None`, a gas system is present (added **before** `initialize_simulation`), `source` is gas/both and `gas_mode == "truelove"`: $\rho = \pi c_s^2 / [G (N_J\,dx)^2]$ with the constant `gas.cs`. A number given here replaces it |
| `baryon_sigma_floor`, `baryon_NJ` | -, `gas_NJ` | if `density_threshold` is `None`, `source` includes baryons, `dynamic_threshold` is off and `baryon_sigma_floor` is given: $\pi \max(\sigma, \sigma_{floor})^2 / [G (N_J dx)^2]$ with sigma = 1D velocity dispersion of the particles at initialisation (written into `density_threshold`) |
| `include_uldm` | `False` | add the ULDM density $\sum_i \lvert\psi_i\rvert^2$ to the density that is compared with the threshold. The ULDM is not consumed, but with `True` the gas excess that the sink takes is also computed from this total density, so a ULDM core above the threshold can make a sink swallow gas whose own density is far below it; the default `False` avoids that |
| `federrath_checks` | `False` | extra checks of Federrath et al. (2010) on the region of the seed: converging flow and gravitationally bound ($E_{th} + E_{kin} + E_{grav} < 0$, $E_{grav} = -\tfrac35 G M_b^2 / r$ with $M_b$ the **baryonic** mass only: the ULDM does not enter, its self-binding is not attributed to the baryons and a baryon-ULDM binding term is not estimated, so the criterion is conservative about the ULDM); the potential-minimum check is replaced by the density-maximum condition. Works for particles (kinetic energy relative to the centre of mass, noisy below ~10 particles in the region) and gas ($E_{th} = \sum P\,dV/(\gamma-1)$, ideal gas; see `federrath_thermal_factor`). A region without baryonic mass (an ULDM-only peak) never passes |
| `federrath_thermal_factor` | `None` | thermal term of the bound check for gas. `None`: $P/(\gamma-1)$ per volume (default). A number $f$ replaces $1/(\gamma-1)$ by $f$, i.e. $E_{th} = f \sum P\,dV$: an explicit heuristic pressure-support proxy that emulates an isothermal flow with $\gamma\to1$, not the Federrath et al. expression. $f = 3/2$ is what `tests/sink/test_boss_bodenheimer.py` uses |
| `dynamic_threshold` | `False` | recompute the Truelove threshold at every check: $\pi c^2 / [G (N_J dx)^2]$ with $c^2 = \max(\gamma P/\rho$ of the gas in that cell, $\sigma^2$ of the particles now, floor$^2)$, floor = max of `baryon_sigma_floor`, `gas_cs_floor`. Infinite where there is no gas and no particles. An explicit `density_threshold` wins (the flag is then ignored); otherwise it replaces the automatic `gas_density_threshold` and the one-off sigma estimate. $\sigma$ is one global value (1D dispersion of all particles), not local |
| `consecutive_steps` | `1` | number of consecutive checks the threshold must be exceeded |
| `check_interval` | `10` | check every this many steps (`step % check_interval == 0`, counted from step 0 of the run, also after a restart) |
| `gas_r_acc_cells` | `2` | accretion/aggregation radius in cells, for particles and gas |
| `gas_NJ`, `gas_cs_floor`, `gas_cs_truelove`, `gas_mode` | `4`, -, -, `"truelove"` | inputs to the automatic gas threshold (`gas_cs_truelove` replaces `gas.cs`; `gas_cs_floor` is a lower bound on it) |
| `merge_r_cells`, `merge_interval` | `2`, `10` | right after a formation event, sinks closer than `merge_r_cells` cells that are bound are merged if `step % merge_interval == 0` and there is more than one sink |
| `enable_gas_sinks`, `gas_consecutive_steps`, `gas_check_interval` | - | **ignored** (kept so old configurations load): gas is handled by `source`, with the common `consecutive_steps` and `check_interval` |

Working example of a configuration: `examples/variety/testing.py` (gas) and `examples/dwarf_sandbox.py` (ULDM + stars + gas,
`include_uldm=False`, `federrath_checks=True`, `dynamic_threshold=True`).

The resolved dict (with the automatic thresholds written in as numbers) is what is stored in checkpoints. After
`from_checkpoint` / `start_new_segment` the thresholds are therefore explicit values, not recomputed (unverified for the
`dynamic_threshold` case, where the per-step recomputation is controlled by the flag and does not depend on the stored value).

## How a sink forms

Validated by `tests/sink/test_sink_formation.py` and `tests/sink/test_boss_bodenheimer.py` (author's note from 2026-11-04; not
re-run for this document).

- The check runs every `check_interval` steps; a cell is a candidate after `consecutive_steps` checks above the threshold.
- Candidates are the cells that are the density maximum within `gas_r_acc_cells` cells (one GPU filter pass), taken densest first;
  none within that radius of an existing sink or of one created in the same call. A skipped cell keeps its count and may form
  a sink later, e.g. after the neighbouring sink has moved away.
- **One sink consumes both**: all particles within the radius, and in every cell within the radius the excess of the consumable
  density (gas + particles, **without** the ULDM) over the threshold (at most the gas density above its floor; the cell energy
  scales with its mass). The ULDM only helps to select the seed: a cell whose gas is below the threshold keeps all of it, even
  where the ULDM lifts the total density above the threshold (then the seed is skipped and no sink forms).
- The sink is placed at the **centre of mass** of what it consumed and carries its total mass and momentum. The kinetic energy
  lost and the internal energy of the removed gas are stored in `E_diss_formation_total` (part of `E_diss`, hence of `E_tot_cons`).
- New sinks are merged into one `SinkNBody` system (`SinkNBody.merge_or_create`), which is appended to `sim.baryonic_matter`.
- The criterion is the Truelove (Jeans resolution) condition, a density criterion; without `federrath_checks` there is no check
  that the region is bound or converging. A cell with ULDM only (no baryons) never forms a sink (there is nothing to consume).
- Boss & Bodenheimer benchmark (`tests/sink/test_boss_bodenheimer.py`, plots by `plot_boss_bodenheimer.py`): the m = 2 collapse
  forms two sinks on opposite sides at 1.0-1.1 t_ff. Without `federrath_checks` the collapsing cores keep re-forming sinks
  (7 at N = 64, 23 at N = 128); with them exactly 2 remain at both resolutions (author's numbers, not re-run).
- Cost: a few ms per created sink (145 sinks from a uniform sphere in 6 s), almost independent of the number of candidate cells
  (author's measurement, not re-run).

## Related switches (not part of the dict)

Set on the instance before `evolve`; see "Class-level switches" in `docs/simulation_class/configuration.md`.

- `sim.sink_accretion = True`: sinks eat gas and particles before every step. Bondi accretion uses the constant `gas.cs`
  by default; `sink.bondi_local = True` (class attribute of `SinkNBody`) switches to the Bondi-Hoyle-Lyttleton rate with the local
  sound speed $\gamma P/\rho$ and the gas speed relative to the sink, both interpolated to the sink position
  (`tests/sink/test_sink_bondi_local.py`).
- `sim.sink_merging = True`, `sim.sink_merge_radius`: merge bound sinks at every step (independent of `merge_r_cells`).
- `sim.sink_accretion_uldm = True` (with `sink_accretion`): sinks absorb $\psi$ (`SinkNBody.accrete_from_uldm`).

## Pitfalls

- Gas must be added with `add_baryons` **before** `initialize_simulation()` / `evolve()`, otherwise the automatic gas threshold is
  not computed (`_get_first_gas_system` finds nothing); the boxed "sinks will never form" warning then appears if no other threshold exists.
- `source="baryons"` with neither `density_threshold` nor `baryon_sigma_floor` (and not `dynamic_threshold`) leaves the threshold
  `None`: no sink forms. `initialize_simulation` prints a boxed warning "sinks will never form" with the reason
  (`Simulation_Class._warn_if_no_sink_threshold`).
- Unknown keys raise `ValueError` with the closest valid key (`Simulation_Class._validate_sink_config`), in the constructor,
  `enable_sink_particle_formation` and `start_new_segment`.
- Sink formation is written for `dim = 3` (`check_and_create_sinks` unpacks `(ix, iy, iz)` and builds a 3D footprint); not
  verified for other dimensions.
- `Simulation_Class.enable_sink_particle_formation(**cfg)` can be used instead of the constructor argument; it merges `cfg` into
  `sim._sink_cfg` and applies it at once if `sim.evolution` already exists.
