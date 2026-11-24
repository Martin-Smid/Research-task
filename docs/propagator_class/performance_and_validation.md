(prop-validation)=
# Performance and validation

**Verified against:** branch `working_with_chat`, 2026-11-24, commit `f47ce8c` (real-FFT solver from `323ef22`). Status markers used on this page:

| Marker | Meaning |
|---|---|
| **[run]** | confirmed by a short run (N = 16–256 for single calls, at most a few hundred steps, RTX 3070 notebook) |
| **[test: `name`]** | covered by the named test in `tests/` |
| **[unverified]** | only read in the code, or not run for this page |

None of the runs are evidence of convergence at production resolution.

(prop-cost)=
## Cost and precision

FFT calls, counted by wrapping `cp.fft.fftn`, `ifftn`, `rfftn` and `irfftn` around one call of each method (**[run]**, N = 32, `dim` = 3, one propagator built
from a default simulation: `use_gravity=True`, `overwrite_density=False`, `use_self_int=False`, no sponge, no static potential; `psi` given where the method takes it):

| Method (condition) | `rfftn` | `irfftn` | `fftn` | `ifftn` |
|---|---|---|---|---|
| `compute_kinetic_propagator`, `compute_static_potential_propagator`, `compute_self_interaction_potential`, `compute_sponge_potential` | 0 | 0 | 0 | 0 |
| `solve_poisson`, `compute_gravity_potential` (`use_gravity=True`) | 1 | 1 | 0 | 0 |
| `compute_gravity_potential` with `use_gravity=False` | 0 | 0 | 0 | 0 |
| `compute_total_potential`, `compute_total_propagator` without `gravity_potential` (`use_gravity=True`) | 1 | 1 | 0 | 0 |
| the same with `gravity_potential` given | 0 | 0 | 0 | 0 |
| `compute_force_grids_from_potential`, `dim` = 3 (`dim` = 2 gives 1 and 2, `dim` = 1 gives 1 and 1) | 1 | 3 | 0 | 0 |
| `Wave_function.drift` (application of a kinetic propagator, per wave function; complex $\psi$) | 0 | 0 | 1 | 1 |

With `use_self_int=True` or a sponge the methods above add no FFT (the potentials are evaluated pointwise); the extra FFTs of the sponge belong to the energy bookkeeping
in `Evolution_Class` ([Time evolution, Cost](ev-cost)).

The real transforms transform and store only the half spectrum (last axis `N // 2 + 1`); the number of calls equals that of the complex transforms.
The kinetic drift of $\psi$ stays on the complex `fftn` / `ifftn` because $\psi$ is complex. Totals per step for whole configurations are in
[Time evolution, Cost](ev-cost).

**Memory** (**[run]**, N = 64, `dim` = 3, CuPy memory pool emptied before the call; the pool keeps the freed blocks, so these are pool sizes after the call,
including the returned arrays and the temporaries): `solve_poisson` 10 MiB (14 MiB with the complex transforms), `compute_force_grids_from_potential` 12 MiB (22 MiB),
`compute_kinetic_propagator` 12 MiB. One `float64` grid is 2 MiB and one `complex128` grid 4 MiB at this size.
The first call of a method in a process also allocates cuFFT work areas, so a first call can show more (14.3 MiB instead of 10.2 MiB for `solve_poisson` at N = 64);
the values above are the steady state.
Persistent half-spectrum arrays (3D): `_poisson_denominator` (`float64`, 1.03 MiB at N = 64, 64.5 MiB at N = 256), `_poisson_zero` (`bool`, 0.13 and 8.1 MiB) and
`_force_k` (three `complex128` arrays, 6.2 MiB and 387 MiB). Every stored kinetic and static propagator is one `complex128` grid (16 bytes per cell).

**Precision.** $k$ and the Poisson input after the cast are `float64` (the spectra `complex128`); the Poisson denominator is real (`float64`), the propagators are
`complex128`; potentials and forces are returned as `float64`, except potentials that contain the self-interaction or the sponge (`complex128`). The sponge array
itself is stored as `complex64` by the simulation.

(prop-real-fft)=
## Real FFT: deviations and speed

**[run]** 2026-11-24, RTX 3070 notebook. "Before" is the version with the complex `fftn` / `ifftn` (commit `0271969`), "after" the real-FFT one. The real-FFT
version is not bitwise equal to the old one; a reference set made from the old code therefore differs at round-off level.

**Regression scenarios** (the sets of `chats_playground.py`: 4 scenarios, 7 diagnostics runs, 12 optimization runs, 331 numeric quantities, 3 steps at N = 16).
Largest relative deviation, `max|a-b| / max|a|` (energies: `|a-b| / |a|` at the worst sample):

| Quantity | Largest deviation |
|---|---|
| sink velocities (`wave_baryons_sink`, order 6) | 2e-10 |
| `K_flow` (`wave_baryons`, order 2) | 5e-11 |
| `E_total`, `E_tot_cons`, `W`, `W_self` | 2e-15 |
| `psi` | 1e-15 |
| density, maximum density | 5e-16 |
| particle and sink positions | 0 (bitwise) |

No quantity exceeds 1e-5. The numbers of `solve_poisson` and analytic-sink calls of `check_optimization_rtx3070.py` are unchanged.

**Sensitivity runs** (old Poisson and force functions swapped into the same simulation):

| Run | Result |
|---|---|
| light sink oscillating in a soliton (N = 64, 600 steps, 0.3 Gyr) | sink position 0, $\psi$ modulus 3e-15, density maximum 4e-15, $K$ and $W$ 3e-15 at the end; grows slowly, no amplification |
| free-fall collapse of a gas sphere (N = 64, 130 steps, to the densest point and beyond) | density 1e-14, gas energy 6e-13, velocity 3e-12 (1e-11 in the last sample, after the collapse) |

**Speed** (ms per call, mean of 30, N-cubed grid, 3D, `float64` input; steps: `Evolution_Class.evolve`, 30 steps, best of several runs; the same configuration
scattered by up to 30 % between sessions on this shared GPU):

| Operation | N = 32 | N = 64 | N = 128 | N = 256 |
|---|---|---|---|---|
| `solve_poisson` before / after | 1.46 / 1.30 | 1.23 / 1.19 | 4.94 / 3.02 | 33.8 / 20.5 |
| `compute_force_grids_from_potential` before / after | 1.63 / 1.01 | 1.41 / 1.28 | 8.39 / 4.85 | 67.2 / 38.5 |
| step, ULDM only, before / after | | 20.0 / 19.4 | 62.8 / 48.6 (43.2 / 51.2 in an earlier session) | |
| step, ULDM + 4096 particles, before / after | | 69.1 / 69.8 | 110 / 103 (179 / 187 earlier) | |

For N <= 64 the calls are dominated by launch latency and the gain is not resolved; from N = 128 the Poisson solver and the force grids are about 1.7 times faster.
The step time does not show a reproducible gain in this measurement: the kick does one Poisson solve per step and the drift (complex `fftn` / `ifftn` of $\psi$)
is unchanged.

(prop-examples)=
## Examples

Both need a CUDA GPU, run from the repository root, write nothing to disk (the constructors create no output folder) and take a few seconds. On Windows call
`examples._runtime.configure_cuda_on_windows()` before CuPy is imported, as the scripts in `examples/` do. **[run]** 2026-11-24.

### (a) Poisson solver on a known solution

For $\rho = \rho_0 + A\cos x\cos 2y$ on $[-\pi,\pi)^3$ one has $k^2 = 5$, so $\Phi = -4\pi G A\cos x\cos 2y/5$ (zero mean).

```python
import sys
sys.path.insert(0, ".")
from examples._runtime import configure_cuda_on_windows
configure_cuda_on_windows()
import numpy as np
import cupy as cp
from resources.Classes.Simulation_Class import Simulation_Class
from resources.Classes.Propagator_Class import Propagator_Class

sim = Simulation_Class(dim=3, boundaries=[(-np.pi, np.pi)] * 3, N=32, total_time=0.01, h=1e-3)
prop = Propagator_Class(sim)
x, y, _ = sim.grids
rho = 3.0 + 2.0 * cp.cos(x) * cp.cos(2 * y)
phi_exact = -4 * np.pi * prop.G * 2.0 * cp.cos(x) * cp.cos(2 * y) / 5.0
phi = prop.compute_gravity_potential(rho)
print("amplitude", float(cp.abs(phi_exact).max()))
print("max error", float(cp.abs(phi - phi_exact).max()))
print("relative error", float(cp.abs(phi - phi_exact).max() / cp.abs(phi_exact).max()))
print("mean of phi", float(phi.mean()), phi.dtype)
```

Result (run): amplitude 2.26e-05, relative error about 7e-16, mean about 7e-24, dtype `float64`. The error is rounding only: the density is a single Fourier mode.

### (b) Kinetic propagator on a plane wave

A plane wave $\psi=e^{ik_0x}$ with $k_0 = 2\pi m/L$ is an eigenfunction of $\hat K$: after one application the phase must be $-\tilde\hbar k_0^2 h/2$ everywhere and
the modulus 1.

```python
import sys
sys.path.insert(0, ".")
from examples._runtime import configure_cuda_on_windows
configure_cuda_on_windows()
import numpy as np
import cupy as cp
from resources.Classes.Simulation_Class import Simulation_Class
from resources.Classes.Propagator_Class import Propagator_Class

L = 20.0
sim = Simulation_Class(dim=3, boundaries=[(-L / 2, L / 2)] * 3, N=32, total_time=0.01, h=1e-3)
prop = Propagator_Class(sim)
k0 = 2 * np.pi * 3 / L
psi0 = cp.exp(1j * k0 * sim.grids[0])
K = prop.compute_kinetic_propagator()                    # time_factor = 1: one full step of length h
psi1 = cp.fft.ifftn(cp.fft.fftn(psi0) * K)               # what Wave_function.drift does
ratio = psi1 / psi0
phase_expected = -sim.h_bar_tilde * k0 ** 2 * sim.h / 2
print("expected phase", phase_expected)
print("numeric phase ", float(cp.angle(ratio[0, 0, 0])))
print("phase spread over the grid", float(cp.abs(ratio - ratio[0, 0, 0]).max()))
print("modulus - 1", float(cp.abs(cp.abs(ratio) - 1).max()))
```

Result (run): both phases are $-3.4832\times10^{-3}$ (relative difference 9e-16), spread over the grid 5e-16, modulus deviates from 1 by 4e-16.

(prop-tests)=
## Tests

| Test | Checks |
|---|---|
| `tests/other/test_propagator_operators.py` | operators against analytic results: Poisson solution to 1e-12 with zero mean, kinetic phase and half step, force grids for `dim` 1, 2, 3, half step of `compute_total_propagator` |
| `tests/other/test_propagator_rfft.py` | real-FFT Poisson solver and forces against the explicit full-FFT formulas (`dim` 1–3, N = 16, 17, 32, smooth fields and noise, 1e-12) and the analytic harmonic density |
| `tests/other/test_propagator_sources.py` | all methods use the propagator's own copy of `h_bar_tilde` (also after `sim.h_bar_tilde` is changed); `_poisson_denominator` is `float64` and gives bit for bit the same Poisson solution as a complex denominator |
| `tests/other/test_propagator_external_density.py` | the `use_external` switch and `overwrite_density` |
| `tests/other/test_propagator_external_density_callers.py` | which callers use the external density (table in [Poisson solver](prop-external-density)) |
| `tests/other/test_propagator_sink_low_dim.py` | the analytic sink potential for `dim` 1, 2, 3 (a stand-in sink, no evolution) |
| `tests/other/test_kick_total_propagator_count.py` | one total propagator per kick without self-interaction (bitwise equal $\psi$), one per wave function with it |
| `tests/other/test_static_propagators_edge.py` | static propagator keys: edge factor 0.5 only in order 2 |
| `tests/other/test_self_int_default.py` | only that `self_int` is off by default |

Tests that call its methods directly (search by name): `tests/particle/test_particle_breathing_soliton.py`, `tests/particle/test_particle_kepler_orbit.py`,
`tests/sink/test_sink_force_vs_analytic.py` and `tests/sink/test_sink_force_smoothing.py` (`compute_force_grids_from_potential`, the last also `compute_gravity_potential`),
`tests/gas/test_gas_gravity_work_conservation.py` and `tests/gas/test_gas_internal_energy_positive.py` (`solve_poisson` and the force grids),
`tests/sink/test_sink_gravity_single_count.py` (a recording stand-in replaces the propagator; one gravity solve per kick). Everything else reaches the class
through `initialize_simulation` / `evolve`. `resources/diagnostics/check_optimization_rtx3070.py` counts `solve_poisson` calls and the benchmarks of
`chats_playground.py` compare the results of the reference set.

(prop-unverified)=
## Not verified

- Accuracy of the kinetic and static-potential propagators for orders 4 and 6 and of the splitting error in general: only the single operators were checked against
  exact solutions, not their composition.
- The self-interaction potential: the formula was read and its prefactor checked, but its physical meaning and units were not; what the `a_s` conversion from cm to
  `dUnits` means with `use_units=False` was not examined.
- Whether `compute_force_grids_from_potential` is meaningful for potentials dominated by the Nyquist wavenumber (the derivative of the Nyquist mode is dropped, as in the
  complex version): smooth fields and random noise were compared with the full-FFT formula, the physics of a Nyquist-dominated field was not.
- Pool sizes for grid sizes other than N = 64 (the 10, 12 and 12 MiB are for one run).
- Deviations of the real-FFT version were measured on the 3-step regression scenarios and two longer runs, not on a production run.
- With an external density the gas does not see its own density change (see the note in [Poisson solver](prop-external-density)).
- The sponge's physical effect (not run here, see [Simulation class](sim-sponge)); only the damping factor of one kick was inspected, also for a negative time factor.
  How `_book_sponge_energy` behaves for the negative sub-steps of orders 4 and 6 was not examined.
- That `compute_self_interaction_potential` and the sponge add no FFT was read in the code and not counted with the options switched on.
- `use_units=False` end to end: the constructor values were run, a full evolution with it was not.
