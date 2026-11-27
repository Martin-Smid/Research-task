# Performance and validation

**Verified against:** branch `working_with_chat`, 2026-11-25, commit `cf76772` plus uncommitted changes of `Wave_Packet_Class.py` and the new `tests/other/test_wave_packet_fixes.py` (commit hash to be filled in after the commit). Status markers: **[run]** confirmed by a short run on the RTX 3070 notebook (conditions stated at each result), **[test: `name`]** covered by the named test, **[unverified]** only read in the code.

The example was run on 2026-11-25 from the project root with `venv/Scripts/python.exe` (about 7 s, one job; it creates no `simulation_*` folder).

(wp-cost)=
## Cost

`create_psi_0` for the Gaussian runs on the GPU and copies the result to the host; the profile file path is interpolated with `scipy` on the host (three grid copies with `cp.asnumpy`). The momentum factor is built on the host for every packet type, once per `Packet`, as a `complex64` grid ($8N^3$ bytes: 0.25 MiB at N = 32, 2 MiB at N = 64). Times were not measured separately; the constructor of a whole `Wave_function` is on [Wave function](wf-cost).

(wp-example)=
## Example: Gaussian, momentum factor, LHO, profile table

Box $L=19.2$ kpc, N = 32, 3D, default units. Closed forms: the Gaussian of [Packet types](wp-types) has $\int\lvert\psi_0\rvert^2dV=\prod_d(2\sqrt\pi\sigma_d)^{-1}$; the momentum factor has the phase step $p\,\Delta x/\tilde\hbar$ per cell; the LHO ground state has the shape of the Gaussian and unit mass.

```python
import io, warnings
from contextlib import redirect_stdout
import numpy as np, cupy as cp
from resources.Classes.Simulation_Class import Simulation_Class
from resources.Classes.Wave_Packet_Class import Packet

warnings.filterwarnings("ignore", message="divide by zero", category=RuntimeWarning)   # interp1d: duplicated last r (float32)
PROFILE = "resources/solitons/GroundState(1).dat"

with redirect_stdout(io.StringIO()):
    sim = Simulation_Class(dim=3, boundaries=[(-9.6, 9.6)] * 3, N=32, total_time=0.01, h=1e-3, m_s=2.5e-22)
hb, dV = sim.h_bar_tilde, sim.dV

def packet(packet_type="gaussian", **kw):
    args = dict(packet_type=packet_type, dim=3, grids=sim.grids, dx=sim.dx, h_bar_tilde=hb,
                means=[0, 0, 0], st_deviations=[1.0] * 3, momenta=[0, 0, 0])
    args.update(kw)
    return Packet(**args)

# 1) Gaussian: type, mass, centre
sig = [1.0, 1.5, 0.8]
psi = packet(means=[1.2, -0.6, 0.0], st_deviations=sig).create_psi_0()
M_exact = np.prod([1 / (2 * np.sqrt(np.pi) * s) for s in sig])
centre = [float(cp.asnumpy(g)[np.unravel_index(np.abs(psi).argmax(), psi.shape)]) for g in sim.grids]
print("gaussian:", type(psi).__name__, psi.dtype, "mass", float(np.sum(np.abs(psi) ** 2) * dV), M_exact,
      "rel. error", abs(float(np.sum(np.abs(psi) ** 2) * dV) / M_exact - 1), "maximum at", centre)

# 2) momentum factor: phase step per cell, phase at the centre, precision against float64
p = 0.3
psi = packet(momenta=[p, 0, 0]).create_psi_0()
step = np.angle(psi[1:, 16, 16] / psi[:-1, 16, 16]).mean()
print("phase step per cell", step, "expected", p / hb * sim.dx[0])
x = cp.asnumpy(sim.grids[0])
for mom in (0.2, 5.0, 50.0):
    f = packet(momenta=[mom, 0, 0]).momentum_propagator
    ref = np.exp(1j * (mom / hb) * x)
    print(f"p={mom}: dtype {f.dtype}, max phase {np.abs(mom / hb * x).max():.1f}, max|f - f64| {np.abs(f - ref).max():.1e}, max||f| - 1| {np.abs(np.abs(f) - 1).max():.1e}")
print("zero momenta: f == 1 everywhere:", bool(np.all(packet().momentum_propagator == 1)))

# 3) LHO: NumPy array, unit mass, same shape as the Gaussian
lho = packet("LHO").create_psi_0()
gauss = packet().create_psi_0()
ratio = np.abs(lho) / np.abs(gauss)
print("LHO: array module", type(lho).__module__, lho.dtype, "mass", float(np.sum(np.abs(lho) ** 2) * dV), "shape ratio spread", float(np.abs(ratio / ratio[16, 16, 16] - 1).max()))

# 4) profile file: table and the relation of the two soliton masses
pf = packet(PROFILE)
table = pf.read_ground_state_data(PROFILE)
print("table:", table.dtype, table.shape, table[0], table[-1], "equal r after float32:", int((np.diff(table[:, 0]) == 0).sum()))
print("compute_original_soliton_mass * hb^2/G =", hb**2 / sim.G * pf.compute_original_soliton_mass(PROFILE))
```

Result (**[run]**):

| Check | Computed | Reference | Difference |
|---|---|---|---|
| Gaussian, $\sigma=(1,1.5,0.8)$, mass | 0.018706993 | 0.018706992 | $4.8\times10^{-8}$ relative |
| Gaussian, centre $\mu=(1.2,-0.6,0)$ | maximum at (1.2, −0.6, 0.0) | $\mu$ | the maximum is on a grid point |
| momentum $p=0.3$, phase step per cell | 0.0229510444 | $p\Delta x/\tilde\hbar=0.0229510450$ | $5\times10^{-10}$ absolute |
| momentum factor, $p=0.2,\ 5,\ 50$ | dtype `complex64`; $\max\lvert f-f_{64}\rvert$ $2.9\times10^{-8}$, $2.4\times10^{-7}$, $1.8\times10^{-6}$ | `float64` formula | grows with the phase |
| zero momenta | $f=1$ everywhere | 1 | exact |
| LHO | NumPy `complex128` array, mass 1.0 | the Gaussian shape | modulus ratio constant to $7\times10^{-16}$ |
| profile table | `float32`, shape (2049, 2), first row (0, 1), last row (11.8, 0), 1 pair of equal $r$ | file | |
| $\tilde\hbar^2/G\cdot$`compute_original_soliton_mass` | $5.3090069\times10^{7}$ | $M_\mathrm{file}$ of `Wave_function`, $5.309007\times10^{7}$ (`float64`) | $\lesssim10^{-8}$ relative |

The example tests the formulas and the types of the four constructions and the single-precision momentum factor; it does not test the field built from a file beyond the table (see [Wave function](wf-rescale)), or non-periodic momenta. The Gaussian was also built for `dim` 1 and 2 (N = 64, $L=9.6$): masses 0.2820948 and 0.07957747 against the closed forms 0.2820948 and 0.07957747 **[run]**.

(wp-tests)=
## Tests

`tests/other/test_wave_packet_fixes.py` (N = 16, about 6 s) calls `Packet` directly; the other tests reach it through `Wave_function` and `Wave_vector_class`:

| Test | Covers |
|---|---|
| `tests/other/test_wave_packet_fixes.py` | the LHO packet as a NumPy array of mass 1 with the shape of the Gaussian, `Wave_vector_class(packet_type="LHO")` constructed and evolved for 3 steps; NumPy and empty `means`/`st_deviations`; `grids`; default and wrong `momenta`; Gaussian `st_deviations` zero, negative, NaN, infinite; the profile reader (no data row, bad number with line number, missing file, `pathlib.Path`, unsorted/single-row/tab-separated files, the plain `float32` table); the Gaussian mass in dim 1, 2, 3 |
| `tests/other/test_wave_function_fixes.py` | `Wave_function` input checks (`means`, `st_deviations` through the packet creator; `momenta`), the profile construction used by the soliton scaling |
| `tests/other/test_sim_class_inputs.py` | a Gaussian field on the CuPy grids: shape, finite, non-zero |
| `tests/spin/test_spin_independent_fields.py`, `tests/other/test_wave_vector_fixes.py` | `momentum_propagator`: equal to 1 for zero momentum, applied exactly once, used by the components |

Not covered by a test: the `complex64` precision of the momentum factor, the phase of a Gaussian with momentum, `compute_original_soliton_mass`.

(wp-unverified)=
## Not verified

- A packet with `momenta` whose wavenumber is not a multiple of $2\pi/L$ (the factor is not periodic in the box; no run looked at the effect in a simulation).
- The effect of the `float32` momentum factor on an evolved state for large phases (only the factor itself was compared with `float64`).
- Relative profile paths from another working directory.
- Profile files other than `GroundState(1).dat` and the `Modo*.dat` files, in particular files with Windows line endings or a header with other comment markers.
- `lin_harmonic_oscillator` for quantum numbers other than 0 (the function takes them from a list that is always zero).
