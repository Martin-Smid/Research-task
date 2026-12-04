# Performance and validation

**Verified against:** branch `working_with_chat`, 2026-11-27, commit `12d53aa`; `NBodyGas.py` differs from that commit only by the reconstruction of the primitive variables (rho, v, P; the results below marked as the Sod, free-fall and Jeans tests were rerun with it, the rest were not). Status markers: **[run]** confirmed by a short run on the RTX 3070 notebook (conditions stated at each result), **[test: `name`]** covered by the named test, **[unverified]** only read in the code.

The two examples were run on 2026-11-27 from the project root with `venv/Scripts/python.exe`, one job at a time (about 25 s for the first, 35 s for the second). The tests of this page were run once each on the same day (all `PASS`, times below).

(gas-cost)=
## Cost

The 3D hydro step is bound by the number of CuPy kernel launches, not by the grid: one `drift` call with one CFL substep (no gravity, no cooling) took 64 ms at N = 32, 67 ms at N = 64 and 117 ms at N = 128; one directional sweep is about 20 ms at N = 32 (many small elementwise kernels per sweep, three sweeps per substep) **[run]**. In 1D a window took 15 to 16 ms (Sod tube, N = 100 to 400). The CFL estimate costs 1.6 ms (N = 32). Memory: five `float64` arrays of the state; the CuPy memory pool of the process grew to 17, 147 and 1187 MiB at N = 32, 64, 128 (3D, includes the temporaries of the sweeps and the test arrays) **[run]**. A step of the whole simulation adds the Poisson solve for the starting potential and a second one in `potential_update` ([Poisson solver](prop-forces)): the free-fall collapse of the second example took 11.2 s for 130 steps at N = 32 and 20.3 s at N = 64, including a sort-and-sum of the density at every step for the sampling **[run]**.

The number of substeps per `drift` is $\lceil h/\Delta t_\mathrm{CFL}\rceil$ (re-evaluated, [CFL substeps](gas-substeps)): 54, 110 and 220 windows for the Sod tube at N = 100, 200, 400, each with one substep. The cost of the gas is therefore proportional to the number of substeps, which is set by $h$, the sound speed and the velocities.

(gas-example)=
## Example 1: Sod tube, sound wave, energies, rotation curve

Dimensionless periodic box $[0,1)^{\mathrm{dim}}$ without gravity (`use_units=False`, `use_gravity=False`), $\gamma=1.4$, `cfl` = 0.4. The windows are CFL steps (`advance`). The exact density of the Sod problem is `exact_density` of `tests/gas/test_gas_sod_shock_tube.py` (Toro's exact Riemann solver). In the periodic box the high state ($\rho=1$, $P=1$) fills $[0.25,0.75)$, so there are two mirrored jumps; at $t=0.1$ the waves have not met and the density is compared on $x\ge0.5$ with the Sod problem whose jump is at $x=0.75$.

```python
import io, sys, time
from contextlib import redirect_stdout
import numpy as np, cupy as cp
sys.path.insert(0, "tests/gas")
from test_gas_sod_shock_tube import exact_density          # exact Riemann solution (Toro), returns rho(x, t)
from resources.Classes.Simulation_Class import Simulation_Class
from resources.Classes.Nbody_classes.NBodyGas import NBodyGas

def make(dim, n, rho, vel, pressure, gamma=1.4, **kw):
    """Dimensionless periodic box [0, 1)^dim, no gravity; the pressure is set through E."""
    with redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=dim, boundaries=[(0.0, 1.0)] * dim, N=n, total_time=1.0, h=1e-3, use_gravity=False,
                               use_units=False, use_sponge=False, self_int=False, save_max_vals=False, m_s=2.5e-22)
        gas = NBodyGas(simulation=sim, rho=rho, v=vel, gamma=gamma, cfl=0.4, **kw)
    gas.E = cp.asarray(pressure) / (gamma - 1.0) + 0.5 * gas.rho * sum(v * v for v in gas.vel)
    return sim, gas

def advance(gas, t_end):
    """CFL-limited windows without gravity; returns the number of windows."""
    zero = cp.zeros(gas.rho.shape); n = 0; t = 0.0
    while t < t_end - 1e-14:
        dt = min(gas._compute_cfl_timestep(), t_end - t)
        gas.drift(dt, (zero, zero, zero)); t += dt; n += 1
    return n

# 1) Sod tube (periodic box, high state on [0.25, 0.75), compared on x >= 0.5 where the jump at 0.75 is a Sod problem)
for n in (100, 200, 400):
    x = np.arange(n) / n; high = (x >= 0.25) & (x < 0.75)
    sim, gas = make(1, n, np.where(high, 1.0, 0.125), [np.zeros(n)], np.where(high, 1.0, 0.1), rho_floor=1e-12, e_floor=1e-12, max_substeps=10**6)
    dx = 1.0 / n; M0, E0 = float(cp.sum(gas.rho)) * dx, float(cp.sum(gas.E)) * dx
    t0 = time.time(); windows = advance(gas, 0.1); seconds = time.time() - t0
    rho = cp.asnumpy(gas.rho); m = x >= 0.5
    print(f"Sod N={n}: {windows} windows, {seconds:.1f} s, L1(rho) = {np.mean(np.abs(rho[m] - exact_density(x[m], 0.1, 0.75))):.4e}, "
          f"dM/M = {abs(float(cp.sum(gas.rho)) * dx / M0 - 1):.1e}, dE/E = {abs(float(cp.sum(gas.E)) * dx / E0 - 1):.1e}, "
          f"P = {float(cp.sum(gas.rho * gas.vel[0])) * dx:.1e}, rho in [{rho.min():.4f}, {rho.max():.4f}]")

# 2) uniform gas and a right-moving sound wave, half a period (the pattern moves by L/2)
G = 1.4; cs = np.sqrt(G)                                  # rho0 = p0 = 1
sim, gas = make(1, 64, np.ones(64), [np.zeros(64)], np.ones(64)); advance(gas, 0.5)
print("uniform: max|rho - 1|, max|v|, max|E - E0|:", float(cp.abs(gas.rho - 1).max()), float(cp.abs(gas.vel[0]).max()), float(cp.abs(gas.E - 1 / (G - 1)).max()))
for n in (32, 64, 128):
    x = np.arange(n) / n; a = 1e-4; d = a * np.cos(2 * np.pi * x)
    sim, gas = make(1, n, 1 + d, [cs * d], 1 + G * d); advance(gas, 0.5 / cs)
    c = np.fft.rfft(cp.asnumpy(gas.rho) - 1)[1] * 2 / n
    print(f"sound wave N={n}: |mode|/a = {abs(c) / a:.4f}, phase = {np.angle(c):.5f} (exact pi), relative phase error {abs(abs(np.angle(c)) - np.pi) / np.pi:.1e}")

# 3) energies and momentum of a known uniform state (unit box): rho = 2, v = (0.3, -0.4, 0), cs = 3, gamma = 1.4
n = 8; ones = np.ones((n, n, n)); sim, _ = make(3, n, ones, [0 * ones] * 3, ones)
gas = NBodyGas(simulation=sim, rho=2 * ones, v=[0.3 * ones, -0.4 * ones, 0 * ones], cs=3.0, gamma=1.4)
print("K =", gas.kinetic_energy(), "(exact 0.25); U =", gas.internal_energy(), f"(exact {2 * 9.0 / (1.4 * 0.4):.10f}); P =", gas.total_momentum(), "(exact 0.6, -0.8, 0)")

# 4) rotation curve of a rigidly rotating gas, Omega = 2 about the z axis (3D, N = 32, box [-1, 1)^3)
with redirect_stdout(io.StringIO()):
    sim = Simulation_Class(dim=3, boundaries=[(-1.0, 1.0)] * 3, N=32, total_time=1.0, h=1e-3, use_gravity=False, use_units=False,
                           use_sponge=False, self_int=False, save_max_vals=False, m_s=2.5e-22)
x, y, z = (cp.asnumpy(g) for g in sim.grids); rho = np.exp(-(x**2 + y**2 + z**2) / 0.2) + 1e-3
gas = NBodyGas(simulation=sim, rho=rho, vx=-2.0 * y, vy=2.0 * x, vz=0 * x)
R, vphi, sigma, w = gas.compute_rotation_curve(nbins=10)
cut = 2 * R[0] * len(R)                                     # the bins are (i + 1/2) * cut / nbins
cx, cy = (np.sum(rho * q) / rho.sum() for q in (x, y)); Rc = np.hypot(x - cx, y - cy); bin_of = np.minimum((Rc / cut * 10).astype(int), 9)
expected = np.array([np.sum((rho * 2 * Rc)[(bin_of == i) & (Rc > 0) & (Rc <= cut)]) / np.sum(rho[(bin_of == i) & (Rc > 0) & (Rc <= cut)]) for i in range(10)])
print(f"rotation curve: {np.isfinite(vphi).sum()} of {len(R)} bins filled, max|vphi / (Omega <R>_bin) - 1| = {np.abs(vphi / expected - 1).max():.1e}, d(vphi)/dR = {np.polyfit(R, vphi, 1)[0]:.3f} (Omega = 2)")
```

Result (**[run]**):

| Check | Computed | Reference | Difference |
|---|---|---|---|
| Sod, $L_1(\rho)$ on $x\ge0.5$, N = 100 / 200 / 400 | $1.778\times10^{-2}$ / $9.623\times10^{-3}$ / $5.277\times10^{-3}$ | exact Riemann solution | ratio of successive errors 0.54 and 0.55 (order about 0.9, as for a solution with a shock and a contact) |
| Sod, mass, total energy, total momentum | relative change $\le2.2\times10^{-16}$, $0$, $\lvert P\rvert\le7\times10^{-18}$ | conserved | rounding |
| Sod, density range at $t=0.1$ | $[0.1250,\ 1.0000]$ (all N) | initial range $[0.125,\ 1]$ | no over- or undershoot |
| uniform gas, $t=0.5$ | $\rho$, $\mathbf v$, $E$ unchanged | initial state | exactly 0 |
| sound wave, N = 32 / 64 / 128, amplitude $a=10^{-4}$, half a period | phase $3.13927$ / $3.14137$ / $3.14156$ | $\pi$ | relative phase error $7.4\times10^{-4}$ / $7.2\times10^{-5}$ / $1.1\times10^{-5}$ (falls by factors 10 and 6.4 when N doubles) |
| sound wave, amplitude of the mode relative to $a$ | 1.0954 / 1.0547 / 1.0288 | 1 | amplified by $+9.5\,\%$ / $+5.5\,\%$ / $+2.9\,\%$ (roughly halves when N doubles; proportional to `cfl`, [Numerical scheme](gas-sweeps)) |
| uniform state: $K$, $U$, $\mathbf P$ | 0.25, 32.14285714285716, (0.6, −0.8, 0.0) | 0.25, 32.1428571429, (0.6, −0.8, 0) | $\lesssim10^{-15}$ |
| rotating gas: rotation curve | 10 of 10 bins; $\max\lvert v_\varphi/(\Omega\langle R\rangle_\mathrm{bin})-1\rvert=2.2\times10^{-4}$, $\mathrm d v_\varphi/\mathrm dR=2.053$ | independent NumPy mass-weighted mean in each bin; $\Omega=2$ | $\langle R\rangle$ of the bin differs from its centre, hence the slope is not exactly $\Omega$ |

The example tests the scheme without gravity, the initial-state formula, `K`, `U`, `total_momentum` and the rotation-curve path through `compute_rotation_curve` against independent values. It does not test gravity, cooling, the floors and a non-uniform pressure in more than one dimension. The conservation of mass, momentum and energy of a 2D (N = 48) and a 3D (N = 24) pulse is given on [Numerical scheme](gas-sweeps) **[run]**; the sound speed of the wave $\sqrt\gamma$ is confirmed by the phase after half a period. The amplitude amplification of the sound wave is a property of the scheme (a single Euler stage per sweep) and shrinks with `cfl`: $+0.2\,\%$ for `cfl` = 0.05 (N = 64).

(gas-example-collapse)=
## Example 2: free-fall collapse against `free_fall_estimate`

A cold gas sphere of $10^{11}$ Msun and radius 5 kpc (density 1 inside, $10^{-3}$ of that outside, box $[-10,10)^3$ kpc, `cs` = 1 km/s, $\gamma=5/3$) falls in its own gravity (`use_gravity=True`, ψ absent). `free_fall_estimate` gives $t_\mathrm{ff}$, the step $h=t_\mathrm{ff}/100$ and 130 steps. The half-mass radius $r_{50}$ is compared with the free-fall solution $r=r_0\cos^2\eta$, $t/t_\mathrm{ff}=\tfrac2\pi(\eta+\sin\eta\cos\eta)$ ([`free_fall_estimate`](gas-free-fall)); the run goes through `sim.evolve` (the full Evolution path).

```python
import io, shutil, tempfile, time
from contextlib import redirect_stdout
import numpy as np, cupy as cp
from resources.Classes.Simulation_Class import Simulation_Class
from resources.Classes.Nbody_classes.NBodyGas import NBodyGas, free_fall_estimate

KMS = 1.0227121650537077                                    # 1 km/s in kpc/Gyr
MASS, RADIUS = 1.0e11, 5.0                                  # Msun, kpc

def analytic_radius(tau):
    """r(t)/r0 of every shell of the pressure-free uniform sphere, tau = t / t_ff: r = r0 cos^2(eta), tau = (2/pi)(eta + sin eta cos eta)."""
    lo, hi = 0.0, np.pi / 2
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if (2 / np.pi) * (mid + np.sin(mid) * np.cos(mid)) < tau else (lo, mid)
    return float(np.cos(0.5 * (lo + hi)) ** 2)

def collapse(N):
    estimate = free_fall_estimate(MASS, RADIUS, print_summary=(N == 32))          # h = t_ff / 100, 130 steps
    h, t_ff, out = estimate["h"], estimate["t_ff"], tempfile.mkdtemp()
    with redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-10, 10)] * 3, N=N, total_time=estimate["total_time"], h=h, order_of_evolution=2,
                               use_gravity=True, save_max_vals=False, m_s=2.5e-22, use_sponge=False, self_int=False, output_root=out)
        x, y, z = (cp.asnumpy(g) for g in sim.grids); r = np.sqrt(x**2 + y**2 + z**2)
        rho = np.where(r < RADIUS, 1.0, 1e-3); rho *= MASS / (rho.sum() * sim.dV); zeros = np.zeros_like(rho)
        gas = NBodyGas(simulation=sim, rho=rho, vx=zeros, vy=zeros, vz=zeros, cs=1.0 * KMS, gamma=5 / 3)
        sim.add_baryons(gas)
    order = np.argsort(r.ravel()); radii = r.ravel()[order]
    def r50():                                              # radius that contains half of the mass
        cumulative = cp.asnumpy(gas.rho).ravel()[order].cumsum(); return radii[np.searchsorted(cumulative, 0.5 * cumulative[-1])]
    r50_0, rho_0, mass_0 = r50(), float(gas.rho.max()), gas.total_mass()
    samples, step, original = [], [0], gas.drift
    def recording_drift(dt, potential_grid, first_step=False, last_step=False):
        original(dt, potential_grid, first_step, last_step); step[0] += 1
        samples.append((step[0] * h / t_ff, r50() / r50_0, float(gas.rho.max()) / rho_0, gas.total_mass()))
    gas.drift = recording_drift
    t0 = time.time()
    with redirect_stdout(io.StringIO()):
        sim.evolve(save_every=10**9, diagnostics_every=10**9)
    s = np.array(samples)
    print(f"N={N}: {step[0]} steps, {time.time() - t0:.1f} s (with the sampling of r50 at every step)")
    for tau in (0.25, 0.5, 0.75):
        i = int(np.argmin(abs(s[:, 0] - tau))); exact = analytic_radius(s[i, 0])
        print(f"  t/t_ff = {s[i, 0]:.3f}: r50/r50_0 = {s[i, 1]:.4f}, free fall {exact:.4f}, difference {s[i, 1] / exact - 1:+.1%}")
    print(f"  densest point at t/t_ff = {s[np.argmax(s[:, 2]), 0]:.2f} (rho_max/rho_0 = {s[:, 2].max():.0f}), mass change {abs(s[-1, 3] / mass_0 - 1):.1e}, "
          f"E_guard_injected = {gas.E_guard_injected:.2e} (G M^2 / R = {sim.G * MASS**2 / RADIUS:.2e})")
    shutil.rmtree(out, ignore_errors=True)

collapse(32); collapse(64)
```

Result (**[run]**; `free_fall_estimate`: $\rho_0=1.91\times10^{8}$ Msun/kpc³, $t_\mathrm{ff}=18.52$ Myr, $h=1.852\times10^{-4}$ Gyr, 130 steps):

| $t/t_\mathrm{ff}$ | $r_{50}/r_{50,0}$, N = 32 | N = 64 | free fall | difference, N = 32 / 64 |
|---|---|---|---|---|
| 0.25 | 0.9627 | 0.9623 | 0.9609 | $+0.2\,\%$ / $+0.1\,\%$ |
| 0.50 | 0.8410 | 0.8498 | 0.8368 | $+0.5\,\%$ / $+1.6\,\%$ |
| 0.75 | 0.6439 | 0.6334 | 0.5972 | $+7.8\,\%$ / $+6.1\,\%$ |
| density maximum at | $1.10\,t_\mathrm{ff}$ ($\rho_\mathrm{max}/\rho_0=203$) | $1.06\,t_\mathrm{ff}$ (992) | $t_\mathrm{ff}$ (a point) | |

The total gas mass changed by 0 (N = 32) and $4.4\times10^{-16}$ (N = 64). The energy injected by the guard of the gravity correction ([floors](gas-floors)) was $1.5\times10^{15}$ and $2.0\times10^{15}$ Msun kpc²/Gyr² at the end of the run, against $GM^2/R=9.0\times10^{15}$. The example tests the full path (Evolution, Poisson, `potential_update`, gas drift) against the exact free fall of the half-mass radius and the position of the density peak; the agreement degrades towards the end of the collapse, where the sphere is a few cells wide. It does not test the thermal energy, a sphere in an isolated (non-periodic) potential, or other resolutions of the step $h$. The test `test_gas_free_fall_collapse` makes the same comparison for $10^{12}$ Msun at N = 64 (tolerances 0.02, 0.04, 0.08 at $t/t_\mathrm{ff}$ = 0.25, 0.5, 0.75).

(gas-tests)=
## Tests

All tests below were run on 2026-11-27 and printed `PASS` (times on the RTX 3070 notebook). Each file runs on its own; `tests/run_all.py` runs them together (see `tests/README.md`).

| Test | Time | Checks |
|---|---|---|
| `tests/gas/test_gas_sod_shock_tube.py` | 11 s | Sod tube N = 200 and 400 against the exact solution: mass change $<10^{-12}$, density in $[0.125,1]$ within $10^{-3}$, $L_1<1.5\times10^{-2}$ and $<8\times10^{-3}$, the error at N = 400 below $0.75$ times that at N = 200 (values $9.6\times10^{-3}$, $5.2\times10^{-3}$) |
| `tests/gas/test_gas_free_fall_collapse.py` | 25 s | free-fall collapse of $10^{12}$ Msun in 5 kpc, N = 64: $r_{50}$ against the exact solution (largest difference 0.036), density maximum between 0.9 and 1.25 $t_\mathrm{ff}$ (1.05), growth of the peak density above 20 ($1.7\times10^{3}$); `free_fall_estimate` gives $t_\mathrm{ff}=5.853$ Myr and $h=t_\mathrm{ff}/100$ |
| `tests/gas/test_gas_jeans_instability.py` | 53 s | Jeans instability, N = 32, full Evolution path: late-time growth rate within $1\,\%$ of linear theory ($-0.17\,\%$, factor 12.4 growth); stable oscillation $\cos\omega t$ within 0.03 (worst 0.0089) |
| `tests/gas/test_gas_primitive_reconstruction.py` | 5 s | cold supersonic compression ($v=30\sin 2\pi x$, $P=10^{-4}$, N = 128, 400 steps, no gravity): the energy the floors add is $5.8\times10^{-3}$ of the total energy (reconstruction of $E$ and $m$ with independent limiters: $1.12\times10^{-2}$), limit $8\times10^{-3}$; mass conserved to rounding; density and cell internal energy stay non-negative in every step; the Sod $L_1$ errors (N = 200, 400) are not above those of the old reconstruction ($9.623\times10^{-3}$, $5.277\times10^{-3}$) |
| `tests/gas/test_gas_gravity_work_conservation.py` | 7 s | $(\Delta E_\mathrm{gas}+\Delta W)/\lvert\text{work}\rvert$ below $10^{-3}$ with the interface work ($-1.2\times10^{-4}$; $+0.165$ with the cell-centred work); the refreshed potential reduces the error of a long window by a factor above 10 ($+4\times10^{-15}$ against $-2.9\times10^{-2}$) |
| `tests/gas/test_gas_gravity_energy.py` | 4 s | a gravity kick changes $E$ by exactly the change of the kinetic energy and leaves the internal energy unchanged |
| `tests/gas/test_gas_internal_energy_positive.py` | 7 s | the gravity correction never pushes $E-K$ below the floor for cold gas in a steep potential (0 cells below it) |
| `tests/gas/test_gas_adaptive_substeps.py` | 3 s | the CFL step is re-evaluated before every substep (substeps 0.5, 0.25, 0.25 for a shrinking estimate); a NaN estimate raises `FloatingPointError` |
| `tests/gas/test_gas_multidim_timestep.py` | 3 s | the 3D step calls one sweep per axis in the order 0, 1, 2 and each receives the full `dt` (a replaced `_sweep_axis`; the fluxes and the spacings are not checked) |
| `tests/gas/test_gas_vacuum_cell_velocity.py` | 3 s | a cell emptied by the update ends with $\rho_\mathrm{floor}$, zero velocity and $E=\rho_\mathrm{floor}e_\mathrm{floor}$ (a replaced `_sweep_axis`) |
| `tests/gas/test_gas_vacuum_hole_between_flows.py` | 3 s | a vacuum cell between two diverging flows creates no negative density and no mass in one sweep (1D, N = 16) |
| `tests/gas/test_gas_constructor_inputs.py` | 2 s | input arrays are copied (a shared `vx=vy=vz` is not kicked in y, z), invalid constructor parameters raise `ValueError`, `Simulation_Class._get_first_gas_system` selects by type, argument order of `compute_rotation_curve` (not timed in the page runs) |
| `tests/other/test_diagnostics_gas_internal_energy_once.py` | 2 s | `U_iso` counts the internal energy of the gas once, with and without a sink (stand-in classes named `NBodyGas`, `SinkNBody`) |

Beyond the files above, `tests/other/test_static_potential_baryons.py` covers a gas oscillating in a periodic harmonic well together with a particle and a sink ([Simulation: static potential](sim-static-potential), not run for this page **[unverified]**), and `tests/gas/test_gas_gravity_work_conservation.py` and `test_gas_internal_energy_positive.py` use the force grids of the [Poisson solver](prop-forces).

(gas-unverified)=
## Not verified

- Cooling in a full run: the exponential law was run in isolation (the page [Numerical scheme](gas-cooling)); no test covers `tcool`, and the missing booking of `E_radiated` in `E_tot_cons` is read in the code, not run.
- Sink accretion from gas (`accrete_from_gas`) and gas consumption at sink formation: described from the code, no run and no gas test in `tests/gas`; the sink tests in `tests/sink` were not read for this page.
- `dim` = 1 or 2 inside `Evolution_Class` with gravity (the gas alone was run in 1D, 2D and 3D without gravity; gravity with gas was run in 3D only); `dim` > 3.
- Orders 4 and 6 for gas: refused before the loop, so there is no result to verify (the `ValueError` is stated on the [Evolution page](ev-order46)); `baryon_time_centered_force` with gas present (gas receives `forces_total`; the particles' part is tested elsewhere).
- Not covered by any test or run: a sound wave over several periods, convergence in $h$ at fixed resolution, cooling together with an active energy floor, a complete energy balance in time (including the floors), a restart of a gravitationally coupled gas, advection of a 2D perturbation diagonal to the grid, hydrostatic equilibrium in a static potential, and mass, momentum and energy conservation of gas–sink accretion.
- Convergence of the gas–gravity system with $h$ and with resolution (only $h=t_\mathrm{ff}/100$ and two resolutions in Example 2), energy conservation of a collapse in time, the behaviour for a sphere reaching the box boundary, and the thermal energy of collapsing gas (the guard energy `E_guard_injected` is reported but its dependence on $h$ and N was not studied).
- Two gas systems in one simulation; a restart in the middle of a run with gas (the checkpoint round trip of the component was compared attribute by attribute, a full resumed run was not compared with an uninterrupted one).
- Rotation curves written by `Diagnostics.compute_rotation_curves` during a run (only `compute_rotation_curve` was run); the file formats are on [Scribe](scr-class).
- Passing `potential_grid` as a potential array (centred differences): read in the code, not run for a physical case.
- GPU kernel times were not profiled per kernel; the cost statement ("bound by kernel launches") is inferred from the flat timing between N = 32 and N = 64.
