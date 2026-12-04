(sim-validation)=
# Validation and implementation notes

**Verified against:** branch `working_with_chat`, 2026-11-24. Status markers used on this page:

| Marker | Meaning |
|---|---|
| **[run]** | confirmed by a short run (N = 16–48, at most a few hundred steps) |
| **[test: `name`]** | covered by the named test in `tests/` |
| **[unverified]** | only read in the code, or a claim carried over without re-running |

None of the runs are evidence of convergence at production resolution.

## Validation status

| Feature | Evidence |
|---|---|
| Initial time-step restriction | `tests/other/test_time_step_gravity.py`, `tests/other/test_time_step_strict.py` |
| Static potential for baryons | `tests/other/test_static_potential_baryons.py` |
| Checkpoint switches and extra fields | `tests/other/test_checkpoint_switches.py`, `tests/other/test_checkpoint_extras.py` |
| Output folders, resume and new segment | `tests/other/test_output_root.py`; reference benchmarks in `chats_playground.py` (`check_endpoint_segments`, restart comparison) |
| Sponge energy bookkeeping | `tests/other/test_sponge_energy.py` |
| Time-centred particle forces | `tests/particle/test_particle_time_centered_force.py` |
| Sink configuration keys | `tests/other/test_sink_config_validation.py` |
| Dimensionless gas (`use_units=False`) | `tests/gas/test_gas_sod_shock_tube.py` |
| Self-interaction off by default | `tests/other/test_self_int_default.py` |
| Same-spin summation counts, recipes | short runs, 2026-11-23 (no test) |

## Evidence behind individual statements

| Statement (page) | Evidence |
|---|---|
| `evolve()` reuses the objects of an explicit `initialize_simulation()`; a second `evolve()` builds new propagator, engine and folder ([API](api.md)) | **[run, 2026-11-24]**; numerical meaning of a second `evolve()` is **[unverified]** |
| Wave-function counts after adding vectors of the same / different spin ([API](api.md)) | **[run, 2026-11-23]**: `len(sim.wave_functions)` after `initialize_simulation()`; no test checks it |
| Pure ULDM with `order_of_evolution` 4 and 6 starts and finishes ([Configuration](configuration.md)) | **[run, N = 32, 10 steps]**; accuracy **[unverified]** |
| `output_root` stored / restored / ignored by checkpoint functions | **[test: `tests/other/test_output_root.py`]** |
| `use_units=False` for Sod shock tube, harmonic oscillator | **[test: `tests/gas/test_gas_sod_shock_tube.py`]**; other setups **[unverified]** |
| `use_gravity=False`: the analytic sink potential is zero, no force on a particle, `W_s_self = W_cross = 0` | **[test: `tests/sink/test_sink_gravity_off.py`]** |
| Class switches saved in checkpoints and `run_config.json` | **[test: `tests/other/test_checkpoint_switches.py`]** |
| Time-centred force (second order, about 1.7× cost) | **[test: `tests/particle/test_particle_time_centered_force.py`]** |
| Static potential reaches particles, sink and gas; `K + W` incl. `W_static` conserved to a few per cent | **[test: `tests/other/test_static_potential_baryons.py`]** |
| `gravity_potential(...)` example function | **[unverified]**, not tested for a long time (author's note) |
| Sponge bookkeeping leaves ψ bitwise unchanged; cost about 1.5× per step (N = 48, no sinks) | checked; **[test: `tests/other/test_sponge_energy.py`]** |
| Self-interaction off by default | **[test: `tests/other/test_self_int_default.py`]** |
| Sink configuration key validation | **[test: `tests/other/test_sink_config_validation.py`]** |
| Time-step restriction raises / warns | **[test: `tests/other/test_time_step_gravity.py`, `tests/other/test_time_step_strict.py`]** |
| Checkpoint contents (`static_potential_run_file`, energy counters, snapshot references) | **[test: `tests/other/test_checkpoint_extras.py`]** |
| Final-step checkpoint cannot be extended by `resume()` | **[run]** |
| `resume()` from an earlier checkpoint of a finished run appends duplicate rows | **[run, 2026-11-24]** (resume from step 5 of a 10-step run) |
| `start_new_segment`: `total_time` must be a multiple of `h`; works on a just-finished simulation | **[run]** |
| Recipes 1–3 (N = 32, a few steps, under a minute each) | **[run, 2026-11-23]** |
| `get_wave_function_at_time` | **[unverified]**: only the delegation was read |

### Sponge energy bookkeeping: measured deviation

Run: kicked soliton leaving through the sponge. The deviation converges with `h`.

| Run | Worst deviation of `E_tot_cons` |
|---|---|
| sponge, with bookkeeping | 1.9 × 10⁻⁴ |
| sponge, without bookkeeping | 1.3 × 10⁻³ |
| same run without sponge | 0.8 × 10⁻⁴ |

## Unverified

- Accuracy (not just "it runs") of `order_of_evolution` 4 and 6 for pure ULDM.
- `use_units=False` beyond Sod and the harmonic oscillator; units other than kpc / Msun / Gyr / eV.
- The physical formulation of self-interaction.
- `get_wave_function_at_time` (only the delegation was read).
- Whether attributes of `NBodyGas`, `SinkNBody`, `Baryons` outside the checkpoint lists fall back to harmless defaults after
  `from_checkpoint`.
- The numerical meaning of calling `evolve()` twice on the same object.

## Implementation notes (where the behaviour lives)

Source pointers by function name, moved out of the user pages.

| Topic | Code |
|---|---|
| Argument type checks (`MissingArgumentError`, `TypeMismatchError`, the list/tuple check of `boundaries`) | `parameter_check`, the decorator of `__init__` |
| Grid and `boundaries` format | `unpack_boundaries` (`BoundaryFormatError`) |
| Units, constants, `use_units=False` | `setup_units` (propagator repeats it); soliton rescaling in `Wave_function.__init__` |
| `use_gravity=False` | `Propagator_Class.compute_gravity_potential` |
| Gas requires order 2 | `Evolution_Class.evolve` (`ValueError`) |
| Static potential: ψ | `Propagator_Class.compute_static_potential_propagator`, `Evolution_Class._calculate_coefficients_and_propagators` |
| Static potential: baryons | `Evolution_Class.static_potential_field`, `Evolution_Class._baryon_environment` and the gas potential refresh |
| Static potential: repeated calls | `check_time_step_restriction`, `Diagnostics._compute_potential_energy` (term `W_static`) |
| Time-step restriction | `check_time_step_restriction` |
| Sponge | `Simulation_Class._build_sponge_potential`, `Propagator_Class.compute_total_potential`, `Evolution_Class._book_sponge_energy` |
| Self-interaction | `Propagator_Class.compute_self_interaction_potential`, `Propagator_Class.get_self_int_potential` |
| Sink key validation | `Simulation_Class._validate_sink_config` |
| Sink accretion (Bondi, ULDM) | `SinkNBody.bondi_local`, `SinkNBody.accrete_from_uldm` |
| External density | `Propagator_Class.solve_poisson` |
| Output folders and files | `Scribe.setup_directories`, `Evolution_Class.compute_total_energy`, `_finalize_evolution` |
| Checkpoints | `save_checkpoint` / `load_checkpoint` in `resources/Functions/checkpointing.py`; attribute lists `_save_component` / `_restore_component`; `_resolve_manifest` |
