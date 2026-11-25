# Files written by the Scribe

(scr-lifecycle)=
## Life cycle of the files

| File | Opened | Buffer and flush | Rewritten |
|---|---|---|---|
| `energy.csv` | `"w"` (header) in `setup_directories`; then `"a"` per record | none: every record is written at once | never |
| `max_locations.txt` | `"w"` (header); then `"a"` | `_max_location_lines`, flushed at save steps and after the loop | never |
| `particle_trajectory.csv`, `rotational_velocity.dat`, `rotation_frames.csv` | `"w"` (header) or created at the first write; then `"a"` | trajectory: `trajectory_log`; rotation curves: none | never |
| `max_values.csv` | first `flush_max_values` of the `Scribe` | none | at that first call, and once more at the end by `save_max_values` |
| `energy.txt`, `metadata.txt` | at the end | none | overwritten (they list each time once, also after a restart) |
| `run_config.json` | start and end of every `evolve` | none | replaced atomically, see below |

A run that is killed leaves the text files as written so far; the buffered rows of the last interval (`max_locations.txt`, `particle_trajectory.csv`) are lost, the rest of the
files up to the last record is on disk. `run_config.json` then keeps `status: "running"`.


(scr-run-config)=
## `run_config.json`: how it is written

`save_run_config` reads an existing `run_config.json` (an unreadable or invalid file is renamed to `run_config.json.corrupt-<uuid>`, a warning is printed and the lifecycle starts empty), keeps its `lifecycle` list, finds the entry whose `run_id` equals
`simulation._run_id` or appends a new one (`started_at`, UTC), updates it (`mode` from `simulation._run_mode`, `status`, `source_checkpoint` as a portable path, `source_step`,
`source_time`, `parameter_changes`, `schedule`, `current_step`, `current_time = current_step * h`, and `completed_at` for `"completed"`), and rebuilds the rest of the
file: `simulation` from `checkpointing.simulation_config(simulation)` plus `static_potential` as a dotted name, `random_seeds`, `git`, `components`, `wave_functions`. The text is
written to a hidden temporary file `.run_config.json.<uuid>.tmp` in the run folder, `checkpointing._replace_with_retry` moves it over the target (`os.replace`, repeated up to 5 times after a `PermissionError`, as for checkpoints), and the temporary file is removed in a `finally` block
(**[run]**: none left after a finished run). The replacement protects a reader from a half-written file; it does not make two processes that write the same folder safe. The keys are described on [`run_config.json`](ev-run-config).

Consequences read from the code (**[run]** for the first): a resume into the same folder adds a second lifecycle entry (`new`, then `resume`, both `completed`); all fields outside
`lifecycle` are those of the latest call; with `from_checkpoint(…, output_directory=new)` the file in the new folder starts with an empty lifecycle, so it contains only the
resumed segment.


(scr-formats)=
## Formats not listed elsewhere

- `max_values.csv`: `,N<N>` on the first line and `,s=<spin>` on the second, then `step,value`. `flush_max_values` writes `repr(float)`; `save_max_values` writes the same
  through `pandas`. The comment header that `save_max_values` writes first (four lines starting with `#`) is overwritten by the following `to_csv` call to the same path, so the final
  file has no comment lines (**[run]**: first line `,N16`).
- `metadata.txt`: `Total steps`, `Time step`, `Total time`, `Method order`, `Number of wave functions`, `Accessible times:` and the comma-separated `str` of each time (the first is `0`).
- `max_locations.txt` rows: `time, ix, iy, iz, x, y, z`, all `%.9e` except the integer indices (**[run]**: `0.000000000e+00, 9, 8, 8, 1.200000000e+00, 0.000000000e+00, 0.000000000e+00`).
  `x, y, z` are the coordinates of the cell centre of the indices, taken from the axes of `simulation.grids`.
