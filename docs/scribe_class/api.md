# API of the Scribe

(scr-attributes)=
## Attributes

| Attribute | Set by | Meaning, who reads it |
|---|---|---|
| `simulation` | `__init__` | reference; read by `save_run_config` (h, units, baryons, wave functions), `save_rotation_curve` (units), `record_max_location` (`grids`), `save_final_state` (`N`, `dim`, `baryonic_matter`) |
| `output_root` | `__init__`, from `simulation.output_root` | parent of the run folder; read by `setup_directories` only |
| `snapshot_directory` | `setup_directories`, or Evolution at a restart | run folder; read by almost every method, by `save_checkpoint` and by `Simulation_Class.evolve` (copied to `sim.snapshot_directory`) |
| `energy_path`, `trajectory_path`, `max_locations_path`, `rotation_curve_path`, `max_vals_filename` | `setup_directories` or Evolution at a restart | paths of `energy.csv`, `particle_trajectory.csv`, `max_locations.txt`, `rotational_velocity.dat`, `max_values.csv`. All of them are `None` until `setup_directories` or the restart branch of Evolution sets them |
| `wave_values` | `setup_directories`, `save_initial_states`, `save_snapshots`, `save_final_state`; restored at a restart | per wave function the list of its snapshot paths (`snapshot_directory/wf_<i>_snapshot_at_time_<t>.npy`, full path strings). Read by `latest_wave_snapshot_files`, `get_wave_function_at_time`, checkpoints; copied to `sim.wave_values` after `sim.evolve()` (the same list object) |
| `accessible_times` | `setup_directories` (the integer `0`), `save_snapshots`, `save_final_state`; restored at a restart | times of the saved snapshots, parallel to the inner lists of `wave_values`. Read by `get_wave_function_at_time`, `save_metadata`; copied to `sim.accessible_times` |
| `energy_log` | `log_energy_detailed`; restored at a restart | list of dictionaries, one per energy record; read by `save_energy_log` and stored in checkpoints. Keys: `time, K_total, W, E_total, K_flow, U_quantum, K_baryons, W_self, W_static`, the ratio (key spelled as in the note below the table), `E_diss, E_tot_cons`: **no `U_iso`** |
| `max_wave_vals_during_evolution` | `track_max_value`; restored at a restart (keys converted to `int`) | `{step: max of total_density}`; read by `flush_max_values`, `save_max_values`, checkpoints |
| `_max_location_lines`, `_max_location_axes` | `record_max_location` | text buffer of `max_locations.txt` (emptied by `flush_max_locations`); host copies of the three grid axes, made at the first call |
| `trajectory_log` | `log_single_particle` | buffer of dictionaries, emptied by `flush_trajectory_buffer` |
| `_max_vals_written` | `flush_max_values` (created with `getattr(self, "_max_vals_written", 0)`) | number of max values already in `max_values.csv`; a new `Scribe` starts at 0 |
| `write_errors` | `__init__` (0), incremented by `log_energy_detailed`, `save_snapshots`, `save_final_state`, `save_rotation_curve` | number of failed writes that did not stop the run (the energy record, the rotation-curve rows, a baryon or total-density snapshot). `Evolution_Class._finalize_evolution` prints one summary warning if this and `Diagnostics.rotation_errors` are not zero; not stored in a checkpoint |

The key of the ratio in `energy_log` is the string `W/|E|`; the header of `energy.csv` calls the same column `W_over_E`, and `energy.txt` (written from `energy_log`) uses `W/|E|`
(**[run]**). `U_iso` is added to `E_total` before the record is made, so `E_total` in `energy_log` is correct while the term itself is not stored there.


(scr-methods)=
## Methods

"Called" is the call in `Evolution_Class.evolve` (or its helpers); `fresh` means `start_step == 0`. All files are in `snapshot_directory`. Times in file names are
`f"{t:.6f}"`, except the initial state (`_at_time_0.npy`).

| Method | Purpose, inputs, output | Writes | Called |
|---|---|---|---|
| `setup_directories(num_wave_functions)` | creates `<output_root>/simulation_<timestamp>`, sets all paths, writes the four headers, initializes `wave_values` (one empty list per wave function) and `accessible_times = [0]`. Returns the folder | `energy.csv`, `particle_trajectory.csv`, `max_locations.txt`, `rotational_velocity.dat` (opened with `"w"`, header only) | fresh run, once |
| `write_missing_headers()` | for each of the four text files that does not exist: write its header (the same constants as `setup_directories`) | the missing ones | restart, after the paths are set |
| `save_run_config(status, current_step)` | creates or updates `run_config.json`; `status` is `"running"` or `"completed"`; raises `ValueError` if there is no folder yet; sets `simulation._run_id` (a `uuid4().hex`) once per simulation object. The file is published with `checkpointing._replace_with_retry`; an unreadable existing file is kept as `run_config.json.corrupt-<uuid>` ([details](scr-run-config)) | `run_config.json` | start of every `evolve` (also a restart), and in `_finalize_evolution` |
| `save_initial_states(wave_functions, total_density=None)` | `np.save(cp.asnumpy(wf.psi))` for each wave function and of `total_density` (Evolution passes the density with the sinks added); appends the paths to `wave_values` | `wf_<i>_snapshot_at_time_0.npy`, `total_density_snapshot_at_time_0.npy` | fresh run, before the loop |
| `save_snapshots(wave_functions, current_time, total_density=None, baryon_density=None)` | the same at `current_time`; `baryon_density` is the summed deposited density of all baryonic systems. A failure while saving the baryon or total density prints a warning, increments `write_errors` and continues. Appends `current_time` to `accessible_times`; returns the list of the wave-function file names | `wf_<i>_…`, `baryons_snapshot_…`, `total_density_snapshot_…` | every save step |
| `latest_wave_snapshot_files()` | the last path of every `wave_values` list (`None` for an empty list) | none | before each `save_checkpoint`, so that the checkpoint refers to the snapshot instead of copying psi |
| `save_final_state(wave_functions, num_steps, save_every, h=None, total_time=None, total_density=None)` | writes the snapshots of `total_time` **only if** `num_steps % save_every != 0` (wave functions, `total_density`, a freshly deposited baryon density; appends `total_time` to `accessible_times`); otherwise it only collects the names of the existing files. `h` is not used (kept for old positional callers; Evolution passes `total_time=` and `total_density=` by name); `total_time=None` raises `ValueError`. Returns the file names | as above | after the loop |
| `save_metadata(num_steps, h, total_time, order, num_wave_functions)` | text file with these values and the comma-separated `accessible_times` | `metadata.txt` (`"w"`) | `_finalize_evolution` |
| `record_max_location(ix, iy, iz, time_value)` | converts the cell indices to coordinates with host copies of the grid axes, appends to the text buffer (`%.9e`) | nothing until flushed | every step and after the loop, `dim == 3` only |
| `flush_max_locations()` | appends the buffered lines to `max_locations.txt` | `max_locations.txt` (`"a"`) | every save step and after the loop |
| `log_energy_detailed(time, K_total, W, U_iso, K_flow, U_quantum, K_baryons, W_self, W_static, E_diss=0.0)` | computes `E_total = K_total + W + U_iso`, `E_tot_cons = E_total + E_diss`, `W_over_E = W / abs(E_total)` (`nan` if `E_total == 0`); appends a dictionary to `energy_log` and one line to `energy.csv` (`%.15e`). A failure of the file write prints `Error writing energy log`, increments `write_errors` and the record stays only in memory | `energy.csv` (`"a"`) | every energy record, via `Evolution_Class.compute_total_energy` |
| `save_energy_log()` | `pandas.DataFrame(energy_log).to_csv(…, float_format="%.15e")`, prints the path | `energy.txt` (overwritten) | `_finalize_evolution`, once |
| `save_radial_density_profile(bin_centers, rho_avg, current_time)` | `np.savetxt` with header `radius,density` | `density_profiles/density_data_at_time_<t>.csv` (the folder is created at the first call; an existing file of the same time is overwritten) | fresh run (t = 0), every save step and after the loop, `dim == 3` |
| `track_max_value(step, max_value)` | `max_wave_vals_during_evolution[step] = float(max_value)` | none | step 0 on a fresh run and every step, with `save_max_vals` |
| `flush_max_values(resolution, spin)` | appends the values recorded since the last call; at the first call of a `Scribe` (also after a restart) it writes the whole file again: lines `,N<resolution>` and `,s=<spin>`, then `step,value` (`repr` of the float) | `max_values.csv` | every energy record, with `save_max_values` on |
| `save_max_values(resolution, spin)` | rewrites the file from the dictionary through `pandas` and prints the path | `max_values.csv` | `_finalize_evolution`, with `save_max_vals` |
| `get_wave_function_at_time(time, wf_index=None, num_wave_functions=None)` | loads the snapshot nearest to `time` in `accessible_times` and returns a CuPy array with the dtype of the saved file (`complex128` for the snapshots `Scribe` writes); there is no interpolation, only the nearest saved time; with `wf_index=None` it returns the **sum of the wave functions** (sum of $\psi_i$, not of the densities). Raises `IndexError` if a list has fewer files than `accessible_times`; raises `ValueError` if `accessible_times` is empty; returns `None` with `wf_index=None` if there are no wave functions (read in the code) | none | user code; `Evolution_Class.get_wave_function_at_time` is a wrapper |
| `log_single_particle(time, position)` | appends `time, x, y, z` to a buffer | nothing until flushed | every step if `track_particle`, and after the loop |
| `flush_trajectory_buffer()` | appends the buffer to `particle_trajectory.csv` with `pandas`, empties it | `particle_trajectory.csv` (`"a"`) | every save step and after the loop |
| `save_rotation_curve(time, component_name, R_centers, vphi_mean, vphi_std, weights, frame=None)` | with `frame`: one row to `rotation_frames.csv` (header at the first write); then one row per finite `R` to `rotational_velocity.dat`. Empty `R_centers`: returns after the frame row. A failure of the second write prints `Error writing rotation curve` and increments `write_errors` | `rotation_frames.csv`, `rotational_velocity.dat` (`"a"`) | every save step, once per non-sink baryonic component |

Helpers (static): `_callable_name(value)` (dotted `module.qualname` or `None`), `_portable_path(value)` (path relative to the project root if possible, else the string),
`_git_state()` (`git rev-parse HEAD` and `git status --porcelain` in the project root with a timeout of 5 s each; `{"commit": None, "dirty": None}` if git fails).

