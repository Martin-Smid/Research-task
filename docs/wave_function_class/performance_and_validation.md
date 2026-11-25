# Performance and validation

**Verified against:** branch `working_with_chat`, 2026-11-25, commit `f032abe` plus uncommitted fixes: `Wave_function_class.py`, `Wave_vector_class.py` and `Errors.py` are changed against HEAD, `Wave_Packet_Class.py` is identical to it. Status markers: **[run]** confirmed by a short run on the RTX 3070 notebook (N = 32 to 96; the examples take no time step), **[test: `name`]** covered by the named test, **[unverified]** only read in the code.

The example was run on 2026-11-25 from the project root with `venv/Scripts/python.exe` (about 7 s, one job; it creates no `simulation_*` folder).

(wf-cost)=
## Cost

Measured on the RTX 3070 (**[run]**, one wave function, 3D, `drift` averaged over 20 calls after a warm-up, all kernels synchronized):

| N | constructor with a profile file (rescaling, the three soliton numbers): three sorts | one sort | `drift` |
|---|---|---|---|
| 32 | not measured | not measured | 0.49 ms |
| 64 | 186 ms | 132 ms | 0.61 ms |
| 128 | 1.44 s | 1.03 s | not measured |

`drift` is one `fftn`, one multiplication and one `ifftn` on the whole grid (counted by wrapping `cp.fft.fftn` and `ifftn`: 1 and 1 **[run]**) and allocates the arrays of the two transforms. The constructor works on the host: the radius methods copy the grids to NumPy and sort all $N^3$ cells by $r$ once (`_soliton_diagnostics` gives the three numbers; the public methods each sort on their own when called separately), the profile is interpolated with `scipy`; this runs once per `Wave_function` created by the user, and once more for each blueprint of a `Wave_vector_class` (a component made by `softcopy_psi` costs one array allocation, no profile work). Memory: `psi` is one complex grid ($16 N^3$ bytes: 0.5 MiB at N = 32, 4 MiB at N = 64); the host copies in the constructor are temporary.

(wf-dim)=
## Dependence on `dim`

`Wave_function` is written for any `dim` (the grids, the Gaussian and the distance loops run over `simulation.dim` axes); a Gaussian and a profile file were constructed for `dim` 1, 2 and 3 **[run]**. The profile rescaling is the 3D spherical one for every `dim` (see [Soliton](wf-rescale)), so for `dim` 1 and 2 the grid mass is not `desired_soliton_mass`.

(wf-example)=
## Example: Gaussian and soliton against closed forms

Box $L=19.2$ kpc, N = 32, 3D, default units. The Gaussian of [packet types](wf-packets) has $\int\lvert\psi\rvert^2dV=M=(2\sqrt\pi\,\sigma)^{-3}$; with $\sqrt\rho=\psi$,
$U_\mathrm{quantum}=\tfrac12\tilde\hbar^2\int\lvert\nabla\psi\rvert^2dV=\tfrac34\tilde\hbar^2M/\sigma^2$, and a packet with momentum $p$ along $x$ has $K_\mathrm{flow}=\tfrac12p^2M$ (the energies are those of [Diagnostics](diag-kinetic)). For the file profile the check is the mass on the grid against `desired_soliton_mass`.

```python
import io, warnings
from contextlib import redirect_stdout
import numpy as np, cupy as cp
from resources.Classes.Simulation_Class import Simulation_Class
from resources.Classes.Wave_function_class import Wave_function
from resources.Classes.Diagnostics_Class import Diagnostics

warnings.filterwarnings("ignore", message="divide by zero", category=RuntimeWarning)   # interp1d: duplicated last r (float32)
PROFILE = "resources/solitons/GroundState(1).dat"

def quiet(f, *a, **k):
    with redirect_stdout(io.StringIO()):
        return f(*a, **k)

def make_sim(N, L):
    return quiet(Simulation_Class, dim=3, boundaries=[(-L / 2, L / 2)] * 3, N=N, total_time=0.01, h=1e-3, m_s=2.5e-22)

# --- Gaussian: mass and energies against closed forms
sim = make_sim(32, 19.2)
hb, dV = sim.h_bar_tilde, sim.dV
sigma, k = 1.0, 2 * np.pi * 2 / 19.2                  # two wavelengths per box
w = quiet(Wave_function, sim, packet_type="gaussian", means=[0, 0, 0], st_deviations=[sigma] * 3, momenta=[hb * k, 0, 0])
M_exact = (2 * np.sqrt(np.pi) * sigma) ** -3
M = float(np.sum(np.abs(w.psi) ** 2) * dV)
quiet(sim.initialize_simulation)                      # builds the propagator; nothing is evolved or written
diag = Diagnostics(sim, sim.propagator, lambda: cp.zeros((32,) * 3))
w.psi = cp.asarray(w.psi)                             # Evolution_Class.evolve does this
K_flow, U_q, _ = diag._compute_kinetic_energy([w])
U_exact, K_exact = 0.75 * hb**2 * M_exact / sigma**2, 0.5 * (hb * k) ** 2 * M_exact
print("mass     ", M, M_exact, abs(M / M_exact - 1))
print("U_quantum", float(U_q), U_exact, abs(float(U_q) / U_exact - 1))
print("K_flow   ", float(K_flow), K_exact, abs(float(K_flow) / K_exact - 1))

# --- soliton profile: mass on the grid against desired_soliton_mass
for N, L, M_req in ((32, 19.2, 5e7), (32, 19.2, 1e8), (64, 9.6, 5e7), (64, 9.6, 1e8)):
    s = make_sim(N, L)
    w = quiet(Wave_function, s, packet_type=PROFILE, means=[0] * 3, st_deviations=[0.5] * 3, momenta=[0] * 3,
              desired_soliton_mass=M_req)
    Mg = float(np.sum(np.abs(w.psi) ** 2) * s.dV)
    print(N, L, M_req, "lambda", w.scaling_lambda, "profile mass", w.soliton_mass, "grid mass", Mg, "deviation", Mg / M_req - 1)
```

Result (**[run]**; relative error = |computed − exact| / |exact|):

| Case | Quantity | Computed | Exact | Relative error |
|---|---|---|---|---|
| Gaussian, $\sigma=1$, $p=\tilde\hbar k$, $k=2\pi\cdot2/L$ | mass $M$ | $2.2448390\times10^{-2}$ | $2.2448390\times10^{-2}$ | $2.3\times10^{-8}$ |
| | $U_\mathrm{quantum}$ | 1.035587 | 1.035587 | $1.8\times10^{-8}$ |
| | $K_\mathrm{flow}$ | 0.2957417 | 0.2957417 | $3.3\times10^{-8}$ |
| profile, N = 32, $L=19.2$, $M_\mathrm{des}=5\times10^7$ | grid mass | $5.000055\times10^{7}$ | $5\times10^{7}$ | $1.1\times10^{-5}$ |
| profile, N = 32, $L=19.2$, $M_\mathrm{des}=10^8$ | grid mass | $1.037299\times10^{8}$ | $10^{8}$ | $3.7\times10^{-2}$ |
| profile, N = 64, $L=9.6$, $M_\mathrm{des}=5\times10^7$ | grid mass | $5.000012\times10^{7}$ | $5\times10^{7}$ | $2.4\times10^{-6}$ |
| profile, N = 64, $L=9.6$, $M_\mathrm{des}=10^8$ | grid mass | $1.000004\times10^{8}$ | $10^{8}$ | $4.1\times10^{-6}$ |
| all four | $\lambda$ against $M_\mathrm{des}/M_\mathrm{file}$ with the `float64` $M_\mathrm{file}$ | 0.941796 and 1.883592 | 0.941796 and 1.883591 | $\lesssim10^{-6}$ (the stored $\lambda$ is `float32`) |

The $10^{-8}$ level of the Gaussian rows is the single-precision momentum factor: its modulus is 1 to about $10^{-8}$, which changes $M$ and, through the same factor, the energies at that level. The Gaussian rows test the mass formula and the meaning of `momenta` and `st_deviations`; they do not test the profile path. The profile rows test
that the rescaling gives the requested mass when the grid resolves the core ($\Delta x$ against $r_{1/2}/\lambda$: 0.6 against 0.73 gives $10^{-5}$ for $5\times10^7$ and 0.6 against 0.37 gives 4 % for $10^8$); they say nothing about the density profile shape or about stationarity. The table of the radii is on [Soliton](wf-soliton-numbers).

(wf-tests)=
## Tests

| Test | Checks |
|---|---|
| `tests/other/test_sim_class_inputs.py` | a `Wave_vector_class` made with `packet_type="gaussian"` carries `sim.num_steps`; the Gaussian field on the CuPy grids has shape `(N,) * 3`, is finite and non-zero; two short evolutions with a profile file and `desired_soliton_mass` run |
| `tests/other/test_sim_class_validation.py` | a run with a profile file ends at the rounded step count |
| `tests/other/test_checkpoint_extras.py`, `test_checkpoint_snapshot_reuse.py`, `test_checkpoint_switches.py` | checkpoints of runs with wave functions are written and read (the restore path `_restore_wave`) **[unverified]**: the files use it but their assertions were not read for this page one by one |
| `tests/particle/test_particle_breathing_soliton.py` | a soliton from the profile file ($5.3\times10^7\,M_\odot$) whose `psi` is multiplied by 1.15 breathes; used as a time-dependent source for a test particle |
| `tests/sink/test_sink_oscillation_in_soliton.py` | reads `wave_function.soliton_radius` to set the start position of a sink (not rerun after the radius fix: the start position changes by the factor $\lambda$) |
| `tests/other/test_wave_function_fixes.py` | CuPy `psi` in the radius methods, `st_deviations` copied by `softcopy_psi`, silent constructor, removed methods and the alias, `None` defaults and the `momenta` check, the radii equal the grid radii (N = 64, $L=9.6$, $5\times10^7$ and $10^8$), the `dim != 3` warning, one sort and soliton numbers equal to the plain per-method formulas (gaussian, blank, soliton; N = 32 and 64; dim 3 and 2), `mass_fraction` validation and `None` for a zero or non-finite mass, `SolitonScalingError` for each failing condition and no scaling with `use_units=False` |

No test checks `Wave_function` against an analytic value (mass, `calculate_density` with a multiplicity, `drift`) or the rescaling to `desired_soliton_mass`; the example above covers the mass and rescaling on the grid, and `test_wave_function_fixes.py` the radii against the grid.

(wf-runs)=
## Further runs

**[run]** on the RTX 3070 (2026-11-25), profile file, $M_\mathrm{des}=5\times10^7\,M_\odot$, 3D, default units, one spin-0 `Wave_vector_class`; the maximum density $
ho_\mathrm{max}(t)/
ho_\mathrm{max}(0)$ is read from the saved snapshots.

| Box | N | $h$ (Gyr) | $t=0.15$ Gyr | $t=0.30$ Gyr |
|---|---|---|---|---|
| $L=9.6$ | 64 | $5\times10^{-4}$ | 0.9714 | 0.9242 |
| $L=9.6$ | 64 | $2.5\times10^{-4}$ | 0.9714 | not run |
| $L=14.4$ | 96 | $5\times10^{-4}$ | 0.9913 | not run |
| $L=9.6$, $\psi\times1.15$ (control) | 64 | $5\times10^{-4}$ | 2.0314 | 3.5039 |

The rescaled soliton changes slowly: $
ho_\mathrm{max}$ falls monotonically (7.6 % in 0.3 Gyr in the small box), the value does not depend on $h$ to four digits, and falls 3.3 times less in the larger box at the same cell size; the total mass changes by $3\times10^{-13}$. A profile multiplied by 1.15 (the setup of `test_particle_breathing_soliton.py`) grows to 3.5 times.
So the profile stays within a few per cent for 0.15 Gyr in a box of 13 core radii; the drift is insensitive to the tested time-step refinement and decreases with the box size at fixed cell size, which suggests a finite-domain effect; its origin has not been established.

Other profile files, N = 32, $L=19.2$, $M_\mathrm{des}=5\times10^7$ (**[run]**; deviation = grid mass / $M_\mathrm{des}$ − 1): `Modo-1e-77.dat` $\lambda=0.9503$, $+9.3\times10^{-6}$; `Modo-1e-80.dat` 0.9418, $+6.7\times10^{-6}$; `Modo1e-77.dat` 0.9334, $+4.9\times10^{-6}$; `ModoBH.dat` 2.676, $-0.228$ (this file starts at $r=10^{-6}$, so the interpolant is zero at the cell at $r=0$: $\psi$ at the centre cell is 0 while the maximum is 4061; the unresolved core adds to the deviation, the two contributions were not separated); no NaN in any of them. `Wave_function(packet_type="LHO")` constructs in 3D and has mass 1.0 on the grid.

A `Wave_vector_class` run of 20 steps (spin 1, profile file, N = 32, checkpoint at step 10) continued with `from_checkpoint` and `resume` ends with $\psi$ **bitwise identical** to the uninterrupted run, all three components; the restored objects have the same attributes as the originals.

(wf-unverified)=
## Not verified

- `packet_type="LHO"`: `_create_LHO_packet` returns a CuPy array (the Gaussian path converts to NumPy with `cp.asnumpy`, this one does not). `Wave_function(packet_type="LHO")` constructs **[run]**, but `Wave_vector_class` then multiplies this CuPy `psi` by the NumPy momentum factor and raises `TypeError: Unsupported type <class 'numpy.ndarray'>` **[run]**. The likely fix (not applied, it is in `Wave_Packet_Class.py`) is `cp.asnumpy` in `_create_LHO_packet`. No working LHO state was evolved and `omega` is not described beyond its role.
- Whether the profile is stationary in an infinite box and the cause of the small drift described under [Further runs](wf-runs); the profile files `*.bin` of `resources/solitons/` (N-body data, not read by `Wave_function`) were not opened.
- `softcopy_psi` with a `multiplicity` other than 1 inside a run (only `calculate_density` was checked: density scales as $m^2$, 9 for $m=3$ **[run]**).
- The accuracy of the constructor's radii at high resolution and for non-spherical states: they use grid distances, not interpolated ones.
- Precision: the profile is read and interpolated in `float32`, the factor `scaling_lambda` is `float32`; reading the file in `float64` instead (monkeypatched, N = 32, $5\times10^7$) changes $\psi$ by at most $8.8\times10^{-4}$ of a maximum 3280, i.e. $2.7\times10^{-7}$ relative **[run]**; it is not applied because it would change $\psi$ and the reference benchmark set.
