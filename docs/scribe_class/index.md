(scr-class)=
# Scribe

{py:class}`Scribe <resources.Classes.Scribe_Class.Scribe>` (`resources/Classes/Scribe_Class.py`) is the only class of the run that writes files: snapshots, the text files and
`run_config.json`. It keeps the lists that describe what was saved (`accessible_times`, `wave_values`, `energy_log`, the max values), which checkpoints store, and the write buffers
that are flushed at save steps. It does not analyse the physical state: the energies and profiles it logs come from
{py:class}`Diagnostics <resources.Classes.Diagnostics_Class.Diagnostics>` ([Diagnostics](../diagnostics_class/index.md)) and from `Evolution_Class`. It only derives `E_total`, `W_over_E` and `E_tot_cons` from them, and `save_final_state` deposits the baryon density of the final snapshot itself.

**Verified against:** branch `working_with_chat`, 2026-11-25, commit `955859c`. `Scribe_Class.py` is identical to that commit (`git diff HEAD` is empty). Status markers: **[run]** confirmed by a short run on the RTX 3070 notebook (N = 16 to 64, at most a few dozen steps), **[test: `name`]** covered by the named test, **[unverified]** only read in the code.

| Page | Content |
|---|---|
| this page | creation, interface to Evolution and Diagnostics, restart |
| [API](api.md) | attributes and every method |
| [Files](files.md) | life cycle of the files, `run_config.json`, formats not described elsewhere |
| [Performance and validation](performance_and_validation.md) | a runnable checked example, tests, what is not verified |

See also: [Outputs and diagnostics](ev-schedules) (user view of the files and of the energy columns: this reference does not repeat it), [Time evolution](ev-class) (the order of the calls in
the loop, [Restart behaviour](ev-restart)), [Simulation class](sim-restart) (checkpoints, `output_root`, `resume`, `start_new_segment`), [API reference](../api.md) (autodoc).

(scr-creation)=
## Creation and ownership

`Evolution_Class.__init__` creates `self.scribe = Scribe(self.simulation)`. `Evolution_Class` is created by `Simulation_Class.initialize_simulation()`, so `sim.evolution.scribe` exists only
after it (see [Initialization](ev-init)). The `Scribe` keeps a reference to the simulation and reads it live. At construction it copies `simulation.output_root` (default
`"resources/data"`); a later change of `sim.output_root` is therefore not seen unless `sim.evolution.scribe.output_root` is set as well (read in the code; **[test: `test_output_root.py`]** checks
the default, the custom value, the checkpoint round trip and that `resume` creates no new folder). No file is opened until `setup_directories` (fresh run) or `write_missing_headers`
(restart).

(scr-interface)=
## The interface to Evolution and Diagnostics

`Evolution_Class.compute_total_energy` is the only place where energies reach the `Scribe`:

```text
Diagnostics.compute_energy(...)  -->  dict  -->  Evolution (keeps K_flow, U_quantum, K_baryons, W_self, W_static as attributes)
                                                  -->  Scribe.log_energy_detailed(current_time, **dict as floats)
                                                  -->  Scribe.flush_max_values(...)   (only with save_max_vals)
```

| Column of `energy.csv` | Computed in |
|---|---|
| `K_flow`, `U_quantum`, `K_baryons`, `K_total`, `W_self`, `W_static`, `W`, `U_iso`, `E_diss` | `Diagnostics` ([definitions](diag-kinetic)); `Scribe` only formats and writes them |
| `E_total`, `W_over_E`, `E_tot_cons` | `Scribe.log_energy_detailed` |

The radial profile and the rotation curves follow the same pattern: `Evolution_Class._compute_and_save_radial_profile` passes the result of `Diagnostics.compute_radial_profile` to
`Scribe.save_radial_density_profile`; `_compute_and_save_rotation_curves` passes every dictionary yielded by `Diagnostics.compute_rotation_curves` to `Scribe.save_rotation_curve`.

(scr-restart)=
## What happens at a restart

| Situation | `Evolution_Class` / `Scribe` |
|---|---|
| `evolve()` on a fresh simulation (`start_step == 0`) | `setup_directories` creates `<output_root>/simulation_<YYYYmmdd_HHMMSS_microseconds>` and the four text files with their headers; `accessible_times = [0]`; `wave_values = [[] for each wave function]` |
| `Simulation_Class.resume()` (`start_step > 0`) | a **new** `Evolution_Class` and so a new `Scribe`, with all lists empty; Evolution sets the file paths to the folder in `simulation.snapshot_directory`, calls `write_missing_headers`, restores `accessible_times`, `wave_values`, `energy_log` and the max values from the checkpoint (`manifest["scribe"]`), and sets `max_vals_filename`. The text files are opened in append mode and never truncated |
| `from_checkpoint(path, output_directory=new)` then `resume()` | as above in the new folder: `write_missing_headers` gives the four text files their headers; `wave_values` still point to the files of the original folder, so `get_wave_function_at_time` keeps working |
| `start_new_segment()` | `evolution` and `snapshot_directory` are reset; the next `initialize_simulation()` makes a new `Evolution_Class`, a new `Scribe`, an empty `energy_log`, and `evolve()` a new folder with a new `run_config.json` |

**[run]** (10 steps, `save_every=4`, `diagnostics_every=3`, `resume` from the step-4 checkpoint into the same folder): `energy.csv` ends with the records at
`0.006` and `0.009` written twice; `max_locations.txt` has the rows for `0.004 … 0.009` and `0.010` twice; `energy.txt` has 4 rows (one per time);
`run_config.json` has two lifecycle entries (`new`, `resume`), both `completed`. This is the behaviour described in [Restart behaviour](ev-restart).


```{toctree}
:hidden:

api
files
performance_and_validation
```
