# Performance and validation

**Verified against:** branch `working_with_chat`, 2026-11-25, commit `955859c`. `Scribe_Class.py` is identical to that commit (`git diff HEAD` is empty). Status markers: **[run]** confirmed by a short run on the RTX 3070 notebook (N = 16 to 64, at most a few dozen steps), **[test: `name`]** covered by the named test, **[unverified]** only read in the code.

The example was run on 2026-11-25 from the project root with `venv/Scripts/python.exe` (about 10 s).

(scr-example)=
## Example 2: Scribe through a short run

A moving soliton, $N = 16$, 10 steps, `save_every=4`, `diagnostics_every=3`, `save_max_vals=True`, output in a folder of your choice. Delete the folder afterwards.

```python
import io, json
from contextlib import redirect_stdout
from pathlib import Path
from resources.Classes.Simulation_Class import Simulation_Class
from resources.Classes.Wave_vector_class import Wave_vector_class

H = 1e-3
sim = Simulation_Class(dim=3, boundaries=[(-9.6, 9.6)] * 3, N=16, total_time=10 * H, h=H, order_of_evolution=2,
                       use_gravity=True, use_units=True, use_sponge=False, self_int=False, m_s=2.5e-22,
                       save_max_vals=True, output_root="scribe_example_output")
sim.add_wave_vector(Wave_vector_class(packet_type="resources/solitons/GroundState(1).dat", means=[1.77, 0, 0],
                                      st_deviations=[0.5] * 3, simulation=sim, mass=1, omega=1, momenta=[50.0, 0, 0],
                                      spin=0, desired_soliton_mass=5.0e7))
with redirect_stdout(io.StringIO()):
    sim.evolve(save_every=4, diagnostics_every=3)

run = Path(sim.snapshot_directory)
print(sorted(p.name for p in run.iterdir()))
for name in ("energy.csv", "energy.txt", "max_values.csv", "max_locations.txt", "metadata.txt"):
    print("---", name); print("\n".join((run / name).read_text().splitlines()[:5]))
scribe = sim.evolution.scribe
print(scribe.accessible_times, list(scribe.energy_log[0]), len(scribe.max_wave_vals_during_evolution))
print(json.loads((run / "run_config.json").read_text())["lifecycle"])
```

What the files contain (**[run]**; the numbers are those of this run):

| Item | Content |
|---|---|
| folder | `checkpoints`, `density_profiles` (4 files: $t$ = 0, 0.004, 0.008, 0.010), `energy.csv`, `energy.txt`, `max_locations.txt`, `max_values.csv`, `metadata.txt`, `particle_trajectory.csv` and `rotational_velocity.dat` (header only: no baryons), `run_config.json`, and `wf_0_…` and `total_density_snapshot_…` at $t$ = 0, 0.004, 0.008, 0.010 (no `baryons_snapshot_…`: no baryons) |
| `energy.csv` | header and 4 records at $t$ = 0, 0.003, 0.006, 0.009; first record: `K_total` $4.2549\times10^{9}$, `W` $-3.8266\times10^{9}$, `E_total` $4.2835\times10^{8}$, `W_over_E` $-8.93$, `E_diss` 0 |
| `energy.txt` | the same 4 records; header `time,K_total,W,E_total,K_flow,U_quantum,K_baryons,W_self,W_static`, then the ratio column (named as in `energy_log`, see [attributes](scr-attributes)), then `E_diss,E_tot_cons`; no `U_iso` |
| `max_values.csv` | `,N16`, `,s=None`, then 11 rows `step,value` for steps 0 to 10 (step 0: $7.0116\times10^{6}$) |
| `max_locations.txt` | header `# time, ix, iy, iz, x, y, z` and 11 rows; the maximum starts at cell `9, 8, 8` ($x = 1.2$) |
| `metadata.txt` | `Total steps: 10`, `Time step: 0.001`, `Total time: 0.01`, `Method order: 2`, `Number of wave functions: 1`, `Accessible times:` and `0,0.004,0.008,0.01` |
| `scribe.accessible_times` | `[0, 0.004, 0.008, 0.01]`; `wave_values[0]` holds the four matching `wf_0_snapshot_at_time_….npy` paths |
| `run_config.json` | one lifecycle entry: `mode: new`, `status: completed`, `schedule: {start_step: 0, save_every: 4, diagnostics_every: 3}`, `current_step: 10`; `git.commit` is the commit of the working tree and `git.dirty` is `true` if `git status --porcelain` lists anything (also untracked files) |

A `resume()` from the step-4 checkpoint into the same folder, run after the above, appended `energy.csv` records at 0.006 and 0.009 a second time and the `max_locations.txt` rows of 0.004 to
0.010 a second time, left `energy.txt` with 4 rows and added a second lifecycle entry (`resume`).


(scr-tests)=
## Tests

| Test | Checks |
|---|---|
| `tests/other/test_evolution_output_files.py` | trajectory rows for every time; `max_locations.txt` has the row of $t = 0$ once and `num_steps + 1` rows; headers of the four text files after a resume into a new directory; the radial profile is centred on the maximum of the saved state |
| `tests/other/test_max_values_during_run.py` | `max_values.csv` exists in the middle of the run, the mid-run copy is a prefix of the final file, one row for each step, the format is readable by the plotting reader |
| `tests/other/test_output_root.py` | `output_root` default, custom value, checkpoint round trip, `resume` creates no folder, `start_new_segment` keeps `output_root` |
| `tests/other/test_checkpoint_snapshot_reuse.py` | a checkpoint refers to the snapshot written by `Scribe` (`latest_wave_snapshot_files`); resume from an intermediate checkpoint gives bitwise the same final psi |
| `tests/other/test_checkpoint_extras.py`, `test_checkpoint_switches.py` | `E_diss_uldm_total` and the class switches survive a checkpoint |
| `tests/other/test_scribe_diagnostics_fixes.py` | paths are `None` before setup; `run_config.json` is written despite two `PermissionError`s of `os.replace`; a corrupt file is kept as `.corrupt-<uuid>`; the dead state is gone; the old positional call of `save_final_state` with `h` gives the same files as the new one and `total_time=None` raises `ValueError`; write errors are counted |

No test checks `get_wave_function_at_time` or `save_energy_log`.

(scr-unverified)=
## Not verified

- `Scribe` for `dim` 1 and 2, and with `use_units=False`.
- The rotation-curve path: `save_rotation_curve` with a baryonic component was not run for this page (the example has no baryons); the header of `rotation_frames.csv` was read in the code, not seen in a file.
- The value-by-value agreement of `max_values.csv` written by `flush_max_values` and by `save_max_values` for spin values other than `None` and for several wave functions.
- Behaviour when two Python processes write the same run folder, when another program holds `run_config.json` open on Windows, and when a run is killed between the write of a text file and its flush.
- Whether snapshot file names (`{t:.6f}`) stay unique for time steps shorter than $10^{-6}$ in simulation units.
