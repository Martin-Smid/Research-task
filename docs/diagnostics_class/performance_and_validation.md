# Performance and validation

**Verified against:** branch `working_with_chat`, 2026-11-25, commit `955859c`. `Diagnostics_Class.py` is identical to that commit (`git diff HEAD` is empty). Status markers: **[run]** confirmed by a short run on the RTX 3070 notebook (N = 16 to 64, at most a few dozen steps), **[test: `name`]** covered by the named test, **[unverified]** only read in the code.

The example was run on 2026-11-25 from the project root with `venv/Scripts/python.exe` (about 10 s).

(diag-cost)=
## Cost, per call

FFT calls counted by wrapping `cp.fft.fftn`, `ifftn`, `rfftn`, `irfftn` around one `compute_energy` (**[run]**, N = 32, 3D, one wave function, `use_gravity=True`, no baryons, no static potential):

| Part | `fftn` | `ifftn` | `rfftn` | `irfftn` |
|---|---|---|---|---|
| kinetic part, per wave function | 2 (of $\psi$, of $\sqrt\rho$) | $2\,\mathtt{dim}$ (3D: 6) | 0 | 0 |
| potential part (`compute_gravity_potential`, `use_gravity=True`) | 0 | 0 | 1 | 1 |
| total in the run | 2 | 6 | 1 | 1 |

Each call also allocates, besides the FFT outputs, the arrays `grad_psi_squared`, `grad_sqrt_rho_squared` and the products in the integrals (since the 2026-11-25 fixes, without sinks no `rho_s` and no zero sink potential; the timings below were measured before that change); with sinks
every `deposit_to_grid_smoothed()` adds two `fftn` and two `ifftn` per sink system and `sink_potential()` one `ifftn` (**[unverified]**: read in the code, not counted).
Measured on the RTX 3070 (**[run]**, one wave function, no baryons, 20 calls averaged after a warm-up, all kernels synchronized): `compute_energy` 8.2 ms at N = 32 and 10.1 ms at
N = 64, against 0.35 ms and 0.62 ms for `_compute_total_density`; the CuPy memory pool held 9 MiB (N = 32) and 72 MiB (N = 64), where one real grid is 0.25 and 2 MiB (the pool also keeps
cached blocks, so this is an upper bound of the live memory). The returned values are 0-d CuPy arrays (or Python floats) that Evolution converts one by one with `float`; each conversion of a CuPy value synchronizes the device (number of such values per record: **[unverified]**).


(diag-dim)=
## Dependence on `dim`

| Part | `dim` 1, 2, 3 |
|---|---|
| kinetic part | loops over `simulation.dim` axes; no restriction |
| potential part | uses the real-FFT Poisson solver, valid for 1 to 3 dimensions ([Propagators](prop-poisson)); the sink pieces for `dim` < 3 were not run |
| radial profile | three axes of `grids` and `boundaries`; Evolution calls it only for `dim == 3` |
| rotation curves | Evolution calls them at every save step for any `dim`; the classes behind `RotationCurves` assume 3D positions (**[unverified]** for `dim` < 3) |

(diag-example)=
## Example 1: Diagnostics against exact solutions

`Diagnostics` is built from a simulation, its propagator and a sink-potential callable (zero here); the wave functions are stand-ins with `.psi` and `calculate_density()`.
Box $L = 19.2$, $N = 32$, 3D, default units. Exact values: plane wave $\psi = A e^{ikx}$, $k = 2\pi n/L$: $K_\mathrm{flow} = \tfrac12\tilde\hbar^2k^2A^2L^3$, $U_\mathrm{quantum} = 0$;
real Gaussian $\psi = A e^{-r^2/4\sigma^2}$ with mass $M = A^2(2\pi\sigma^2)^{3/2}$: $U_\mathrm{quantum} = 3\tilde\hbar^2M/(8\sigma^2)$, $K_\mathrm{flow} = 0$; the same Gaussian times $e^{ikx}$:
$K_\mathrm{flow} = \tfrac12\tilde\hbar^2k^2M$; density $\rho = \rho_0\,(1+\varepsilon\cos kx)$: $W_\mathrm{self} = -\pi G\rho_0^2\varepsilon^2L^3/k^2$.

```python
import io
from contextlib import redirect_stdout
import numpy as np, cupy as cp
from resources.Classes.Simulation_Class import Simulation_Class
from resources.Classes.Wave_vector_class import Wave_vector_class
from resources.Classes.Diagnostics_Class import Diagnostics

N, L = 32, 19.2
sim = Simulation_Class(dim=3, boundaries=[(-L / 2, L / 2)] * 3, N=N, total_time=0.01, h=1e-3, order_of_evolution=2,
                       use_gravity=True, use_units=True, use_sponge=False, self_int=False, m_s=2.5e-22)
sim.add_wave_vector(Wave_vector_class(packet_type="resources/solitons/GroundState(1).dat", means=[0, 0, 0],
                                      st_deviations=[0.5] * 3, simulation=sim, mass=1, omega=1, momenta=[0, 0, 0],
                                      spin=0, desired_soliton_mass=5.0e7))
with redirect_stdout(io.StringIO()):
    sim.initialize_simulation()                       # builds the propagator; nothing is evolved or written

diag = Diagnostics(sim, sim.propagator, lambda: cp.zeros((N,) * 3))
hb, G = sim.h_bar_tilde, sim.G
x, y, z = sim.grids
k = 2 * np.pi * 3 / L

class WF:                                             # stand-in with the two members Diagnostics uses
    def __init__(self, psi): self.psi = cp.asarray(psi, dtype=cp.complex128)
    def calculate_density(self): return cp.abs(self.psi) ** 2

K, U, _ = diag._compute_kinetic_energy([WF(0.7 * cp.exp(1j * k * x))])
print(float(K), 0.5 * hb**2 * k**2 * 0.7**2 * L**3, float(U))

s, A = 1.0, 2.0
r2 = x**2 + y**2 + z**2
M = A**2 * (2 * np.pi * s**2) ** 1.5
K, U, _ = diag._compute_kinetic_energy([WF(A * cp.exp(-r2 / (4 * s**2)))])
print(float(U), 3 * hb**2 * M / (8 * s**2), float(K))

# boosted Gaussian: K_flow = hb^2 k^2 M / 2, U_quantum unchanged
K, U, _ = diag._compute_kinetic_energy([WF(A * cp.exp(-r2 / (4 * s**2)) * cp.exp(1j * k * x))])
print(float(K), 0.5 * hb**2 * k**2 * M, float(U), 3 * hb**2 * M / (8 * s**2))

rho0, eps = 3.0, 0.2
rho = rho0 * (1 + eps * cp.cos(k * (x + L / 2)))
W_self, W_static, W = diag._compute_potential_energy([], rho, 0.0)
print(float(W_self), -np.pi * G * rho0**2 * eps**2 * L**3 / k**2)
```

Result (**[run]**; the relative error is |computed - exact| / |exact|):

| Case | Quantity | Computed | Exact | Relative error |
|---|---|---|---|---|
| plane wave, $n = 3$, $A = 0.7$ | $K_\mathrm{flow}$ | $1.028039\times10^{5}$ | $1.028039\times10^{5}$ | $1.4\times10^{-16}$ |
| | $U_\mathrm{quantum}$ | $1.1\times10^{-27}$ | 0 | (absolute, against $K = 10^5$) |
| Gaussian, $\sigma = 1$, $A = 2$ | $U_\mathrm{quantum}$ | $1.453119\times10^{3}$ | $1.453119\times10^{3}$ | $4.7\times10^{-16}$ |
| | $K_\mathrm{flow}$ | $2.3\times10^{-13}$ | 0 | (absolute, against $U_\mathrm{quantum} = 1.5\times10^{3}$) |
| boosted Gaussian | $K_\mathrm{flow}$ | $1.867410\times10^{3}$ | $1.867410\times10^{3}$ | $1.2\times10^{-16}$ |
| | $U_\mathrm{quantum}$ | unchanged | | $6.3\times10^{-16}$ |
| $\rho_0 = 3$, $\varepsilon = 0.2$, $n = 3$ | $W_\mathrm{self}$ | $-3.736149\times10^{-2}$ | $-3.736149\times10^{-2}$ | $1.9\times10^{-16}$ |
| | $W_\mathrm{static}$ | 0 | 0 | (no `static_potential`) |

These cases test the formulas for $K_\mathrm{flow}$, $U_\mathrm{quantum}$ and $W_{ww}$ with a plane wave and a cosine density (single modes, where the spectral derivatives are exact) and with a Gaussian (not a single mode: smooth and well resolved on this grid, so the agreement at the rounding level is the evidence, not an exactness argument); they say nothing about the sink
terms, the gas terms or a field with power near the Nyquist wavenumber. FFT calls of one `compute_energy` in the same setup, counted by wrapping the four `cp.fft` functions:
`fftn` 2, `ifftn` 6, `rfftn` 1, `irfftn` 1.


(diag-tests)=
## Tests

| Test | Checks |
|---|---|
| `tests/other/test_checkpoint_extras.py`, `test_checkpoint_switches.py` | `E_diss_uldm_total` and the class switches survive a checkpoint |
| `tests/other/test_sponge_energy.py` | `E_diss` (sponge) keeps `E_tot_cons` conserved; the booked sum continues after a resume |
| `tests/other/test_diagnostics_gas_internal_energy_once.py` | the gas internal energy is counted once in `U_iso`, whatever other systems exist |
| `tests/sink/sink_energy_conservation.py` (a measurement script, not a test) | sets `diagnostics.analytic_sink_energy`; not read further for this page |
| `tests/other/test_scribe_diagnostics_fixes.py` | `W_self`, `W_static`, `W` bit for bit equal to the old formula (without sinks, with a static potential, with sinks with and without `smooth_force`); `sink_potential` is not called without sinks; `static_potential` is not re-evaluated at a record, and a replaced function is used; `rotation_errors` counter |
| `tests/other/test_radial_profile_center.py` | `compute_radial_profile` (N = 16): the centre cell is the first bin (centre `RADIAL_PROFILE_R_MIN / 2`, value of that cell); sums and counts of all bins agree with an independent NumPy loop; every cell with $r \le 0.95 \cdot L/2$ is counted once; all other bins equal the old formula |

No test checks `Diagnostics._compute_kinetic_energy` or `_compute_potential_energy` against an analytic value; the example above covers them for plane-wave, Gaussian and cosine-density fields.

(diag-unverified)=
## Not verified

- More than one sink system. `Diagnostics` sums `SinkNBody.potential_energy_analytic()` over the sink systems, and that method counts only the pairs inside one system, so the interaction energy between two separate sink systems is not in the analytic $W_{ss}$. Evolution keeps one `sink_system` (the first sink system) for formation, merging and accretion, and no test uses two sink systems: several sink systems are not a supported configuration (read in the code, not run).
- The FFT and allocation counts of `compute_energy` with sinks (`deposit_to_grid_smoothed`, `sink_potential`) and with gas; the number of `_grid_energy` calls per step with sponge and sinks or ULDM accretion.
- $W_{ss}$ and $W_{ws}$ (sink terms) against an independent value; the gas term $U_\mathrm{iso}$ and `K_baryons` of gas; `W_static` with a non-trivial `static_potential`.
- `Diagnostics` for `dim` 1 and 2 (the kinetic and Poisson parts are written for any `dim`, no run here), and with `use_units=False`.
- The rotation-curve path: `compute_rotation_curves` with a baryonic component was not run for this page.
- The precision of the energy columns after conversion of a 0-d CuPy array: values were compared to the exact ones above in `float64`, not for large grids where the sums are long.
