# Performance and validation

**Verified against:** branch `working_with_chat`, 2026-11-25, commit `cf76772`; the files `Wave_function_class.py`, `Wave_vector_class.py` and `Errors.py` are identical to that commit; `Wave_Packet_Class.py` has uncommitted changes (commit hash to be filled in after the commit). Status markers: **[run]** confirmed by a short run on the RTX 3070 notebook (conditions stated at each result), **[test: `name`]** covered by the named test, **[unverified]** only read in the code.

The example was run on 2026-11-25 from the project root with `venv/Scripts/python.exe` (about 8 s, one job; it creates no `simulation_*` folder).

(wv-cost)=
## Cost

Constructor time on the RTX 3070 (**[run]**, profile file, one call each): at N = 32, 32 to 45 ms for $s=0,1,3$ in either mode; at N = 64, 234 to 296 ms for the default mode and 261 to 415 ms for `independent_fields` ($s=0,1,3$). The time is almost all the blueprint `Wave_function` ([cost](wf-cost)); the components cost $2s+1$ array multiplications on the host in the default mode, and $2s+1$ pairs of random grids (and two FFTs per component with a `power_spectrum`) in the `independent_fields` mode.
Memory: $2s+1$ complex grids of $16N^3$ bytes for the components plus the blueprint grid; the components of a simulation stay on the host until the run starts ([Wave function](wf-packets)). The tensor-index bookkeeping (`index_multiplicities`) uses the multinomial coefficient and does not grow with $s!$: the constructor takes 0.03 s for $s=4$, 7 and 8 at N = 32 (the blueprint dominates) **[run]**. The spin basis is built in $O(2s\cdot3^s)$ memory and time, only when `polarization_bases` is first read (the constructor does not build it any more; 0.9 ms for $s=3$, 79 ms and 19 MiB for $s=10$ **[run]**).

(wv-example)=
## Example: components, normalization, basis, seeds

A spin-$s$ vector from the soliton profile (box $[-9.6,9.6]^3$, N = 32, default units, momentum $p=(0.2,0,0)$). Checks: the number of components; orthonormality of the basis; the components equal $a_m e^{-i\varphi_m}\psi_0 f$; their masses are $a_m^2M_0$ and sum to $M_0$; the density equals $\lvert\psi_0\rvert^2$; seeds (same seed identical, other seed different, global NumPy seed, `independent_fields`); how many wave functions the simulation holds after `add_wave_vector`; what `cleanup_wave_vector` leaves.

```python
import io, warnings
from contextlib import redirect_stdout
import numpy as np
from resources.Classes.Simulation_Class import Simulation_Class
from resources.Classes.Wave_vector_class import Wave_vector_class

warnings.filterwarnings("ignore", message="divide by zero", category=RuntimeWarning)   # interp1d: duplicated last r (float32)
PROFILE = "resources/solitons/GroundState(1).dat"

def quiet(f, *a, **k):
    with redirect_stdout(io.StringIO()):
        return f(*a, **k)

def make_sim():
    return quiet(Simulation_Class, dim=3, boundaries=[(-9.6, 9.6)] * 3, N=32, total_time=0.01, h=1e-3, m_s=2.5e-22)

sim = make_sim()
dV = sim.dV
mass = lambda psi: float(np.sum(np.abs(psi) ** 2) * dV)

def vector(spin, simulation=None, **kw):
    return quiet(Wave_vector_class, simulation=simulation or sim, packet_type=PROFILE, means=[0, 0, 0],
                 st_deviations=[0.5] * 3, momenta=[0.2, 0, 0], desired_soliton_mass=5e7, spin=spin, **kw)

# 1) components, orthonormality of the basis (full tensor contraction), tensor-index bookkeeping
for s in range(4):
    basis = Wave_vector_class.generate_spin_basis(s)
    gram = np.array([[np.vdot(a, b) for b in basis] for a in basis])
    v = vector(s, random_seed=1)
    print(f"s={s}: components {len(v.wave_vector)}, tensor shape {np.shape(basis[0])}, max|Gram - 1| {np.abs(gram - np.eye(2*s+1)).max():.1e}, "
          f"index combinations {v.num_tensor_components}, sum of multiplicities {sum(v.index_multiplicities.values())} (3^s = {3**s})")

# 2) default path: psi_m = a_m exp(-i phi_m) psi_0 f
v = vector(2, random_seed=7)
bp, f = v.wave_blueprint, v.wave_blueprint.packet_creator.momentum_propagator
err = max(np.abs(w.psi - a * np.exp(-1j * p) * bp.psi * f).max()
          for w, a, p in zip(v.wave_vector, v.polarization_coefficients, v.polarization_phases))
M0 = mass(bp.psi)
print("sum a^2", np.sum(v.polarization_coefficients ** 2), " max|psi_m - a_m e^{-i phi_m} psi_0 f| =", err)
print("M0", M0, " M0 / requested - 1", M0 / 5e7 - 1, " sum of component masses / M0 - 1", sum(mass(w.psi) for w in v.wave_vector) / M0 - 1)
print("component mass / (a^2 M0) - 1:", [float(mass(w.psi) / (a ** 2 * M0) - 1) for w, a in zip(v.wave_vector, v.polarization_coefficients)])
rho = sum(np.abs(w.psi) ** 2 for w in v.wave_vector)
print("max|rho - |psi_0|^2| / max rho:", np.abs(rho - np.abs(bp.psi) ** 2).max() / rho.max())

# 3) seeds
same = lambda x, y: all(np.array_equal(p.psi, q.psi) for p, q in zip(x.wave_vector, y.wave_vector))
a, b, c = vector(1, random_seed=5), vector(1, random_seed=5), vector(1, random_seed=6)
print("default: same seed identical", same(a, b), ", other seed identical", same(a, c))
np.random.seed(11); d = vector(1); np.random.seed(11); e = vector(1)
print("global np.random.seed: identical", same(d, e), ", random_seed attribute", d.random_seed)
a, b, c = (vector(1, random_seed=s, independent_fields=True) for s in (5, 5, 6))
print("independent: same seed identical", same(a, b), ", other seed identical", same(a, c))
g = [w.psi for w in a.wave_vector]
print("independent: mass / (a^2 M0):", [float(mass(x) / (co ** 2 * M0)) for x, co in zip(g, a.polarization_coefficients)],
      " |<g0,g1>| / (|g0||g1|) =", abs(np.vdot(g[0], g[1])) / np.sqrt(np.vdot(g[0], g[0]).real * np.vdot(g[1], g[1]).real),
      " N^-1.5 =", 32 ** -1.5)

# 4) several vectors in one simulation
for spins in ([0], [1], [1, 1], [0, 1], [1, 1, 1]):
    s = make_sim()
    for i, sp in enumerate(spins):
        s.add_wave_vector(vector(sp, simulation=s, random_seed=i))
    quiet(s.initialize_simulation)
    print("added spins", spins, "-> wave functions", len(s.wave_functions), ", seeds", s.wave_vector_seeds)

# 5) cleanup
v = vector(1, random_seed=1)
v.cleanup_wave_vector()
print("after cleanup:", v.wave_vector, v.wave_blueprint, v.polarization_bases, v.polarization_coefficients,
      v.polarization_phases, "spin", v.spin, "seed", v.random_seed)
```

Result (**[run]**):

| Check | Result |
|---|---|
| components, $s=0,1,2,3$ | 1, 3, 5, 7 |
| $\max\lvert G-1\rvert$ of the basis, $s=0,1,2,3$ | $0$, $2.2\times10^{-16}$, $4.4\times10^{-16}$, $2.2\times10^{-16}$ |
| index combinations / sum of multiplicities | 1 / 1, 3 / 3, 6 / 9, 10 / 27 (the sum is $3^s$) |
| $\sum a_m^2$ (spin 2) | $0.9999999999999999$ |
| $\max\lvert\psi_m-a_m e^{-i\varphi_m}\psi_0 f\rvert$, all components | $0$ |
| blueprint mass $M_0$ against `desired_soliton_mass` $=5\times10^7$ | $5.000055\times10^7$, $+1.1\times10^{-5}$ |
| $\sum_m M_m/M_0-1$; $M_m/(a_m^2M_0)-1$ for each $m$ | $-1.3\times10^{-8}$; $-1.3\times10^{-8}$ for each of the five |
| $\max\lvert\rho-\lvert\psi_0\rvert^2\rvert/\max\rho$ | $1.3\times10^{-8}$ |
| default path, same seed / other seed identical | `True` / `False` |
| default path, `np.random.seed(11)` twice: identical; `random_seed` | `True`; `None` |
| `independent_fields`, same seed / other seed identical | `True` / `False` |
| `independent_fields`: $M_m/(a_m^2M_0)$ | $0.99999998$ for all three |
| `independent_fields`: component correlation / $N^{-3/2}$ | 0.0060 / 0.0055 |
| wave functions after `add_wave_vector` of spins [0], [1], [1,1], [0,1], [1,1,1] | 1, 3, 3, 4, 3; one seed entry per added vector |
| after `cleanup_wave_vector` | `wave_vector` is `[]`; `wave_blueprint`, `polarization_bases`, coefficients and phases are `None` (reading `polarization_bases` does not rebuild it); `spin` and `random_seed` stay |

The $10^{-8}$ deviations come from the single-precision momentum factor $f$ (its modulus is not exactly 1); without momentum they are zero to the rounding of the sums. The example tests the bookkeeping of the class (components, amplitudes, masses, seeds, counts) and the orthonormality; it checks the initialization and the algebra of the representation, not the evolution (the tests below check invariance under unitary mixing and the reduction to the scalar field within the implemented model), the statistics of the random fields, or a `power_spectrum`.

(wv-tests)=
## Tests

All spin tests are plain scripts in `tests/spin/` (`tests/spin/README.md`); they print `PASS`, run in seconds and are **not** part of `tests/run_all.py`.

| Script | Covers |
|---|---|
| `test_spin_basis.py` | the polarization tensors of `generate_spin_basis`, $s=0\dots4$: orthonormal, symmetric, traceless, eigenstates of $J_z$ and $J^2$, $J_+$ with Condon–Shortley phases (pure NumPy) |
| `test_spin_rotation_invariance.py` | mixing the $2s+1$ components with a unitary matrix leaves the evolution unchanged ($s=1,2$, 100 steps), with a non-mixed control |
| `test_spin_scalar_reduction.py` | a spin-$s$ vector whose components share one profile evolves exactly like the scalar field ($s=1,2,3$) |
| `test_spin_independent_fields.py` | `independent_fields=True`: density statistics, mass fractions, seed reproducibility, uncorrelated components, momentum factor applied once, `power_spectrum`, the default path unchanged |
| `test_spin_granule_statistics.py` | density granule statistics of $n=2s+1$ independent white Gaussian components against the analytic $\Gamma(n,1/n)$ distribution, unchanged under free evolution; it also prints what the amplitudes of the default path give |
| `test_spin_correlated_fields.py`, `test_spin_textured_fields.py` | field generators of the private work area `paper_runs/` (not documented here), not `Wave_vector_class` |
| `tests/other/test_wave_vector_fixes.py` | `polarization_bases` is lazy (not built by the constructor, built once on the first read, equal to `generate_spin_basis(s)`, `None` after cleanup), components keep `st_deviations`, `independent_fields=True` without a seed works and stores the seed, the stored phases and coefficients do not share memory with the arguments, `get_index_multiplicities` equals the count of distinct permutations ($s=0$ to 7, sum $3^s$), `power_spectrum` validation and the fields of a valid spectrum |
| `tests/other/test_sim_class_inputs.py` | a vector made with `packet_type="gaussian"` has `num_steps` of the simulation, its field has the grid shape and is finite |

Not covered by a test: coefficient and phase validation (`ValueError` branches), the spin type validation, `cleanup_wave_vector`, the number of wave functions after several `add_wave_vector` calls (checked by the example above), the recording of the seeds in `run_config.json` and checkpoints beyond what the checkpoint tests incidentally do, and `Wave_vector_class` with `dim` 1 or 2.

(wv-runs)=
## Further runs

**[run]** on the RTX 3070 (2026-11-25), profile file, $M_\mathrm{des}=5\times10^7$:

| Check | Result |
|---|---|
| `dim` 1 (N = 64) and `dim` 2 (N = 64), $L=9.6$, spin 1, both modes, 8 steps with $h=5\times10^{-4}$ | runs; 3 wave functions; mass conserved to $2\times10^{-15}$; all values finite. The mass on the grid is $1.73\times10^7$ (1D) and $2.88\times10^7$ (2D), not $5\times10^7$ ([Soliton](wf-rescale)) |
| spin 4 and 5, N = 32, 4 steps | 9 and 11 wave functions; mass conserved to $9\times10^{-16}$; finite |
| `independent_fields=True` with `polarization_coefficients=[1,2,3]` and non-zero phases | mass fractions 0.071429, 0.285714, 0.642857 = $a_m^2/14$ to six digits |
| `power_spectrum` $P=e^{-(k/k_0)^2}$, $k_0=3\cdot2\pi/L$, spin 1, N = 32 | mass $a_0^2M_0$ to $1.6\times10^{-8}$ relative; shell-averaged $\lvert g_k\rvert^2/P$ of shells 1 to 5 relative to shell 1: 1, 1.17, 1.20, 1.26, 1.15 (a single realization: the shells hold few modes, so this agrees with the spectrum only within the statistical scatter) |
| `power_spectrum` returning negative values, or zero everywhere | `ValueError` ("must not be negative", "must be positive for at least one wave number") **[run]**; complex, non-finite and wrongly shaped spectra also raise `ValueError` **[test: `test_wave_vector_fixes.py`]** |
| `random_seed=None` with `independent_fields=True` | works; the drawn seed is stored |
| restart of a spin-1 run (checkpoint at step 10 of 20) | `resume` gives $\psi$ bitwise identical to the uninterrupted run |
| `cleanup_wave_vector` of two spin-3 vectors that were added to the simulation (N = 64) | the simulation keeps its 7 components (host arrays); the CuPy pool "used" bytes fell from 110.7 to 55.5 MiB across the call (what was released was not identified: the call also runs `gc.collect`) |

(wv-unverified)=
## Not verified

- A `power_spectrum` with a measured spectrum from many realizations (only `test_spin_independent_fields.py` checks a band-limited one), and a callable that returns non-NumPy arrays.
- Spins above 5 in a run (the basis up to $s=4$ is tested without a simulation; $s=10$ only for the time of the basis).
- Whether the same seed gives the same fields on another machine or NumPy version: only the same machine was compared (bitwise).
- `polarization_phases` non-zero in the `independent_fields` mode: they are a global phase per component by construction; no check beyond the masses.
- What exactly `cleanup_wave_vector` releases from the GPU pool (see above).
