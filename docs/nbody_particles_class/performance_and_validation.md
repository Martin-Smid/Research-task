# Performance and validation

**Verified against:** branch `working_with_chat`, 2026-11-30, base commit `d613b14` **plus uncommitted changes** in `NBody.py` and `Baryonic_N_body.py` and the new untracked test `tests/particle/test_particle_nbody_baryons.py`; the results below belong to this working tree unless they are labelled historical. Status markers: **[run]** confirmed by a short run on the RTX 3070 notebook (conditions stated at each result), **[test: `name`]** covered by the named test, **[unverified]** only read in the code.

The five examples were run on 2026-11-30 from the project root with `venv/Scripts/python.exe`, one job at a time (9, 28, 7, 8 and 13 s; the scripts below show a placeholder where an ASCII output path belongs, the runs used a scratch folder). Other processes were using the GPU (36 % utilization before the timings). The tests were run with the output folders of their simulations redirected to a scratch folder (the test files are unchanged).

(nb-cost)=
## Cost

Measured on this working tree after a warm-up call, as the mean of 20 calls with an explicit `cp.cuda.Stream.null.synchronize()` before and after the loop, on a GPU shared with other processes **[run]**:

| Call | $N_g=32$ | $N_g=64$ |
|---|---|---|
| `deposit_to_grid` (cache invalidated), $10^3$, $10^5$, $10^6$ particles | 8.5, 7.5, 11.0 ms | 8.0, 9.6, 9.7 ms |
| `_interpolate_force_trilinear`, $10^3$, $10^5$, $10^6$ particles | 13.7, 14.9, 28.9 ms | 13.9, 17.3, 27.1 ms |
| `interpolate_force_from_grid` (four FFTs and the interpolation), $10^3$ particles | 19.5 ms | 18.3 ms |
| `drift`, $10^5$ particles, zero force, one substep | 39.0 ms | 43.3 ms |

The timings are scattered by tens of percent between repeats, depend little on the grid size between 32 and 64 and show no clear trend with $N$ below $10^5$; they are indicative only and were not profiled per kernel, so the cause (kernel launches, device-to-host transfers, the shared GPU) is **[unverified]**. A `drift` call needs $n+1$ force evaluations for $n$ substeps and two device-to-host transfers of the scalar maxima ([drift](nb-drift)), so its cost grows with the number of substeps (up to 50). Memory is described on [Particles](nb-state): $48N$ bytes persistent, grid-sized and particle-sized temporaries per call; it was not measured. These numbers replace the timings of the previous revision, which were scattered in the same way; none of them is quoted here.

(nb-example-deposit)=
## Example 1: deposit and force interpolation against known values

`NBody.deposit_to_grid` and `interpolate_force_from_grid` on a 32³ grid on $[-1,1)^3$ ($\mathrm dx=1/16$), without evolving anything. (1) A particle of mass 2 at an offset $(0.25,0.5,0.75)$ cells from a node: the 8 node masses are compared with $m\,W^xW^yW^z$; a particle 0.25 cell below $x_\mathrm{max}$ shares two nodes across the periodic boundary. A particle at $x=-1.3$ is compared with its periodic image at $x=0.7$. (2) 1000 particles in $[-0.8,0.8]^3$: total mass and centre of mass. (3) A potential $\Phi=A\sum_d(1-\cos kx_d)$, $k=2\pi/L$: the force at 2000 random positions and at the grid nodes against $-A\,k\sin kx_d$. (4) Five deposits of the same $10^5$ positions are compared bit for bit.

```python
import io, sys
from contextlib import redirect_stdout
import numpy as np, cupy as cp
sys.path.insert(0, ".")
from resources.Classes.Simulation_Class import Simulation_Class
from resources.Classes.Nbody_classes.Baryonic_N_body import Baryons

N, L = 32, 2.0                                    # grid 32^3 on [-1, 1)^3, dx = 1/16
with redirect_stdout(io.StringIO()):
    sim = Simulation_Class(dim=3, boundaries=[(-1.0, 1.0)] * 3, N=N, total_time=0.1, h=1e-3, output_root="<an ASCII path>")
dx, dV = L / N, sim.dV
nodes = -1.0 + dx * np.arange(N)                  # node coordinates: x_i = x_min + i dx
X, Y, Z = np.meshgrid(nodes, nodes, nodes, indexing="ij")

def particles(n, total_mass, pos):
    b = Baryons(sim, n, total_mass, init_profile="uniform")
    b.positions = cp.asarray(pos, dtype=cp.float64); b.invalidate_density_cache()
    return b

# 1) one particle of mass 2 at a known position: offsets (0.25, 0.5, 0.75) cells from the node (5, 7, 9)
m = 2.0
rho = cp.asnumpy(particles(1, m, [[-1 + 5.25 * dx, -1 + 7.5 * dx, -1 + 9.75 * dx]]).deposit_to_grid())
expected = {(5 + i, 7 + j, 9 + k): m * wx * wy * wz for i, wx in ((0, .75), (1, .25)) for j, wy in ((0, .5), (1, .5)) for k, wz in ((0, .25), (1, .75))}
print("1) non-zero nodes:", int((rho > 0).sum()), " max |node mass - expected| / m:", max(abs(rho[c] * dV - v) for c, v in expected.items()) / m)
edge = cp.asnumpy(particles(1, m, [[1 - 0.25 * dx, 0.0, 0.0]]).deposit_to_grid()) * dV      # 0.25 cell below x_max: shares nodes 31 and 0
print("   periodic edge: mass in node 31 and node 0:", edge[31, 16, 16], edge[0, 16, 16], "(expected 0.5 and 1.5)")
outside = particles(1, m, [[-1.3, 0.3, 0.2]]).deposit_to_grid(); image = particles(1, m, [[0.7, 0.3, 0.2]]).deposit_to_grid()
print("   particle at x = -1.3 gives the same array as its image at x = 0.7:", bool(cp.array_equal(outside, image)))

# 2) 1000 particles away from the boundary: total mass, centre of mass and dipole
p = np.random.default_rng(1).uniform(-0.8, 0.8, (1000, 3)); M = 3.0
rho = cp.asnumpy(particles(1000, M, p).deposit_to_grid())
com = np.array([(rho * G).sum() * dV for G in (X, Y, Z)]) / (rho.sum() * dV)
print("2) mass error:", rho.sum() * dV / M - 1, " centre of mass, max |grid - particles|:", np.abs(com - p.mean(axis=0)).max())

# 3) force from a potential: Phi = A sum_i (1 - cos(k x_i)), F = -grad Phi = -A k sin(k x_i)
A, k = 1.0, 2 * np.pi / L
Phi = cp.asarray(A * sum(1 - np.cos(k * G) for G in (X, Y, Z)))
q = np.random.default_rng(2).uniform(-1, 1, (2000, 3))
F = cp.asnumpy(particles(2000, 1.0, q).interpolate_force_from_grid(Phi)); Fe = -A * k * np.sin(k * q)
print("3) force at 2000 random points: max |F - F_exact| / max |F_exact| =", np.abs(F - Fe).max() / np.abs(Fe).max(), " bound (k dx)^2 / 8 =", (k * dx) ** 2 / 8)
nd = particles(N, 1.0, np.stack([nodes, nodes[::-1], nodes], axis=1))
print("   at the grid nodes: max |F - F_exact| =", np.abs(cp.asnumpy(nd.interpolate_force_from_grid(Phi)) + A * k * np.sin(k * cp.asnumpy(nd.positions))).max())

# 4) repeatability of the deposit: five deposits of the same 10^5 positions
dense = particles(100000, 1.0, np.random.default_rng(3).uniform(-1, 1, (100000, 3)))
first = dense.deposit_to_grid().copy(); same = []
for _ in range(5):
    dense.invalidate_density_cache(); same.append(bool(cp.array_equal(first, dense.deposit_to_grid())))
print("4) five repeated deposits of 1e5 particles bitwise equal to the first:", same)
```

Result (**[run]**):

| Check | Result |
|---|---|
| non-zero nodes of one particle | 8, largest deviation of the node masses from $m\,W^xW^yW^z$: 0 |
| particle 0.25 cell below $x_\mathrm{max}$ | 0.5 in node 31, 1.5 in node 0 (expected 0.5 and 1.5) |
| particle at $x=-1.3$ against its image at $x=0.7$ | identical arrays |
| total mass of 1000 particles | relative error 0 (this case; a deposit sums weights that add to 1, so equality up to rounding is expected in general) |
| centre of mass, grid against particles | $1.5\times10^{-17}$ |
| force at 2000 random points | $4.79\times10^{-3}$ of the largest force (bound $(k\,\mathrm dx)^2/8=4.82\times10^{-3}$) |
| force at the grid nodes | $5.9\times10^{-14}$ (absolute, forces of order 1) |
| five deposits of the same $10^5$ positions | none of the five repeats equals the first bit for bit |

The last row is the order of the atomic additions of `scatter_add`, which the GPU decides: in a separate run of 20 deposits per size 1, 2 and 10 particles gave identical arrays every time, 1000 particles in 19 of 20, $10^5$ in none (largest relative difference $2\times10^{-17}$ and $3\times10^{-16}$) **[run]**. The density, and everything computed from it, is therefore reproducible only to rounding for runs with many particles.

The example tests the cloud-in-cell weights, the periodic wrap of the deposit, the mass and first-moment conservation of the deposit in these cases, the repeatability of the deposit and the accuracy of the FFT gradient plus the linear interpolation for one smooth mode. It does not test a density with strongly clustered particles, a node exactly on the boundary, or the Poisson solver.

(nb-example-oscillator)=
## Example 2: drift in a cosine well, convergence in $h$

One particle in the periodic cosine well $\Phi=V_p\,(1-\cos kx)$, $k=\pi$, $\omega^2=V_pk^2$ with $\omega=4$ (approximately harmonic near the minimum, where the small-oscillation frequency is $\omega$), started at rest at $x_0=0.05$ (kpc, Gyr). The force grid is the analytic $-V_pk\sin kx$ at the grid nodes, passed to `drift` as a tuple. The particle feels the force interpolated linearly between the nodes: a piecewise-linear approximation of the sine, so the field it moves in differs from the exact cosine well and the motion is not that of an exact harmonic oscillator. The reference is a classical RK4 integration (step $10^{-5}$) in **the same** piecewise-linear force, so only the time integration is measured, and the spatial interpolation error (which changes the period: $T=1.5759$ against $2\pi/\omega=1.5708$ for the linear oscillator) is not part of the error. The particle is integrated for one period in $20,40,80,160$ windows of length $h=T/\text{windows}$ with one substep per window (made certain by setting `sim.dx` to a large value in the script, which switches the step criteria off; the real value is restored), and then with the substeps chosen by `drift`. The energy is that of the interpolated force on the axis, $\tfrac12v^2+\Phi_\mathrm{grid}(x)$ with $\Phi_\mathrm{grid}$ the integral of that force (a one-dimensional force always has an antiderivative).

```python
import io, sys
from contextlib import redirect_stdout
import numpy as np, cupy as cp
sys.path.insert(0, ".")
from resources.Classes.Simulation_Class import Simulation_Class
from resources.Classes.Nbody_classes.Baryonic_N_body import Baryons

N, dx = 32, 2.0 / 32
with redirect_stdout(io.StringIO()):
    sim = Simulation_Class(dim=3, boundaries=[(-1.0, 1.0)] * 3, N=N, total_time=0.1, h=1e-3, output_root="<an ASCII path>")
nodes = -1.0 + dx * np.arange(N)
X = np.meshgrid(nodes, nodes, nodes, indexing="ij")[0]
k, omega, x0 = np.pi, 4.0, 0.05                    # periodic well Phi = Vp (1 - cos(k x)), omega^2 = Vp k^2
Vp = omega ** 2 / k ** 2
Fx = cp.asarray(-Vp * k * np.sin(k * X)); zero = cp.zeros_like(Fx)
forces = (Fx, zero, zero)                          # force grids for NBody.drift (tuple of three)

# reference: RK4 (step 1e-5) in the force the particle feels on the axis, i.e. the grid force interpolated linearly in x
xe = np.append(nodes, 1.0); Fe = np.append(cp.asnumpy(Fx[:, 16, 16]), cp.asnumpy(Fx[0, 16, 16]))
F = lambda x: np.interp(((x + 1) % 2) - 1, xe, Fe)
xs = np.linspace(-0.08, 0.08, 160001)
Phid = -np.concatenate([[0], np.cumsum(0.5 * (F(xs[1:]) + F(xs[:-1])) * np.diff(xs))]); Phid -= np.interp(0.0, xs, Phid)
E = lambda x, v: 0.5 * v * v + np.interp(x, xs, Phid)                  # energy of the interpolated field
dt, n = 1e-5, 200000; ref = np.empty((n + 1, 2)); x, v = x0, 0.0; ref[0] = x, v
for i in range(n):
    k1x, k1v = v, F(x); k2x, k2v = v + dt / 2 * k1v, F(x + dt / 2 * k1x); k3x, k3v = v + dt / 2 * k2v, F(x + dt / 2 * k2x); k4x, k4v = v + dt * k3v, F(x + dt * k3x)
    x += dt / 6 * (k1x + 2 * k2x + 2 * k3x + k4x); v += dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v); ref[i + 1] = x, v
i = np.where((ref[:-1, 1] < 0) & (ref[1:, 1] >= 0))[0][0]; T = 2 * (i - ref[i, 1] / (ref[i + 1, 1] - ref[i, 1])) * dt
print(f"period in the grid field T = {T:.5f}  (2 pi / omega = {2 * np.pi / omega:.5f})")

def run(windows, one_substep):
    b = Baryons(sim, 1, 1.0, init_profile="uniform")
    b.positions = cp.asarray([[x0, 0.0, 0.0]]); b.velocities = cp.zeros((1, 3)); b.invalidate_density_cache()
    real_dx = sim.dx
    if one_substep: sim.dx = [1.0e3] * 3           # makes the step criteria inactive: exactly one DKD step per window
    calls = [0]; trilinear = b._interpolate_force_trilinear
    def counted(*a): calls[0] += 1; return trilinear(*a)
    b._interpolate_force_trilinear = counted
    h, err, dE = T / windows, 0.0, 0.0
    for j in range(1, windows + 1):
        b.drift(h, forces); x, v = float(b.positions[0, 0]), float(b.velocities[0, 0])
        err = max(err, abs(x - np.interp(j * h / 1e-5, np.arange(n + 1), ref[:, 0])) / x0); dE = max(dE, abs(E(x, v) / E(x0, 0.0) - 1))
    sim.dx = real_dx
    return err, dE, calls[0] / windows

print("one substep per window:")
for w in (20, 40, 80, 160):
    err, dE, c = run(w, True); print(f"  h = T/{w}: max |x - x_ref| / x0 = {err:.2e}   max |dE/E| = {dE:.2e}")
print("substeps chosen by drift:")
for w in (10, 20, 40):
    err, dE, c = run(w, False); print(f"  h = T/{w}: max |x - x_ref| / x0 = {err:.2e}   max |dE/E| = {dE:.2e}   force evaluations per window = {c:.1f}")
```

Result (**[run]**; the largest position error over all windows of the period, relative to $x_0$, and the largest relative change of the energy):

| windows per period | $h$ | one substep: position error | one substep: energy | substeps chosen by `drift`: position error | energy | force evaluations per window |
|---|---|---|---|---|---|---|
| 10 | $T/10$ | | | $7.89\times10^{-3}$ | $1.57\times10^{-2}$ | 3.6 |
| 20 | $T/20$ | $1.98\times10^{-2}$ | $2.53\times10^{-2}$ | $2.93\times10^{-3}$ | $8.02\times10^{-3}$ | 2.8 |
| 40 | $T/40$ | $4.96\times10^{-3}$ | $6.21\times10^{-3}$ | $4.96\times10^{-3}$ | $6.21\times10^{-3}$ | 2.0 |
| 80 | $T/80$ | $1.24\times10^{-3}$ | $1.54\times10^{-3}$ | | | |
| 160 | $T/160$ | $3.09\times10^{-4}$ | $3.86\times10^{-4}$ | | | |

With one substep the error falls by a factor of 4.0 at every halving of $h$ (order 2.00) for the position and for the energy. With the criteria active the integrator takes 2 to 3 substeps for the larger windows (a window of $T/10$ needs 3.6 force evaluations on average, that is 2.6 substeps) and one substep from $T/40$ on (2 evaluations); the error then no longer follows a power of $h$ (it was smaller at $T/20$ than the one-substep value, and equal at $T/40$ where both use one substep). The numbers are those of the previous revision of the file and of the working tree alike (a positive window gives bitwise the same result in both, [Particles](nb-reproducibility)).

The example tests the order of the DKD integration and the substep rule in a smooth static field in 1D on a grid axis. It does not test a field that changes in time (see the tests below), several particles, the 3D motion (where the interpolated force is not in general the gradient of an interpolated potential, [Conservation](nb-conservation)), a velocity-limited step other than the counted substeps, or the particles' own gravity.

(nb-example-hernquist)=
## Example 3: Hernquist sampling

$2\times10^5$ particles with `init_profile="hernquist"`, $a=0.5$, at the centre of the box, with `cp.random.seed(1)`. The radii are compared with the Hernquist cumulative mass $M(<r)/M=r^2/(r+a)^2$: the median and the mass in the **five** shells bounded by the six edges $0.1,0.25,0.5,1,2,4$ times $a$ (the shell masses are normalized by the total sample, so shells beyond $4a$ and inside $0.1a$ are not examined); then the velocities with a bulk velocity and a dispersion, the truncation, and the reproducibility with a fixed seed.

```python
import io, sys
from contextlib import redirect_stdout
import numpy as np, cupy as cp
sys.path.insert(0, ".")
from resources.Classes.Simulation_Class import Simulation_Class
from resources.Classes.Nbody_classes.Baryonic_N_body import Baryons

with redirect_stdout(io.StringIO()):
    sim = Simulation_Class(dim=3, boundaries=[(-1.0, 1.0)] * 3, N=32, total_time=0.1, h=1e-3, output_root="<an ASCII path>")
N, a = 200000, 0.5
cp.random.seed(1)
b = Baryons(sim, N, 1.0, init_profile="hernquist", scale_radius=a, center=(0.0, 0.0, 0.0))
r = cp.asnumpy(cp.linalg.norm(b.positions, axis=1))
print("median r / a:", np.median(r) / a, " Hernquist half-mass radius / a:", 1 / (np.sqrt(2) - 1))
edges = np.array([0.1, 0.25, 0.5, 1, 2, 4]) * a
measured = np.histogram(r, bins=edges)[0] / N
exact = (edges[1:] / (edges[1:] + a)) ** 2 - (edges[:-1] / (edges[:-1] + a)) ** 2         # M(<r)/M = r^2 / (r + a)^2
print("shell mass fraction, measured / exact:", np.round(measured / exact, 4), " Poisson 1-sigma:", np.round(1 / np.sqrt(measured * N), 4))
print("largest radius / a (untruncated):", r.max() / a, "  fraction with r > 1:", float((cp.asarray(r) > 1.0).mean()), " exact:", 1 - (1 / (1 + a)) ** 2)

hv = Baryons(sim, N, 1.0, init_profile="hernquist", scale_radius=a, velocity=(1.0, 2.0, 3.0), vel_sigma=0.3)
print("velocity mean:", np.round(cp.asnumpy(hv.velocities.mean(axis=0)), 4), " std:", np.round(cp.asnumpy(hv.velocities.std(axis=0)), 4), "(bulk (1, 2, 3), sigma 0.3)")
ht = Baryons(sim, N, 1.0, init_profile="hernquist", scale_radius=a, truncation_radius=1.0)
print("truncated at 1.0: largest radius =", float(cp.linalg.norm(ht.positions, axis=1).max()))
cp.random.seed(7); p1 = Baryons(sim, 1000, 1.0, init_profile="hernquist").positions.copy()
cp.random.seed(7); p2 = Baryons(sim, 1000, 1.0, init_profile="hernquist").positions.copy()
print("same cp.random.seed -> identical positions:", bool(cp.array_equal(p1, p2)))
print("shell z-scores (measured/exact - 1) / sigma:", np.round((measured / exact - 1) / (1 / np.sqrt(measured * N)), 2))
```

Result (**[run]**; fixed-seed values of this revision, which differ from those of earlier revisions because the sequence of random draws changed):

| Check | Result |
|---|---|
| median of $r/a$ | 2.412 (exact $1/(\sqrt2-1)=2.414$, difference 0.08 %) |
| mass fraction in the five shells, measured / exact | 0.9968, 0.9981, 0.9989, 1.0022, 1.0023 (Poisson 1σ: 0.0126, 0.0084, 0.0060, 0.0051, 0.0051; deviations $-0.25,-0.23,-0.19,+0.43,+0.46\,\sigma$) |
| largest radius, untruncated | $8.5\times10^{5}\,a$; fraction with $r>1$: 0.5555 (exact 0.5556) |
| velocity with `velocity=(1,2,3)`, `vel_sigma=0.3` | mean 0.9986, 1.9996, 3.0004; std 0.2994, 0.2995, 0.3012 |
| `truncation_radius=1.0` | largest radius 0.999995 |
| same `cp.random.seed` | identical positions |

The example tests the radial sampling against the cumulative mass of the formula for one seed (all five shells within $0.5\,\sigma$, which is a statistical statement about one sample, not a proof), the bulk velocity and dispersion of the generated velocities, the truncation and the reproducibility with a seed. It does not test the isotropy of the directions, the density profile $\rho(r)$ pointwise, the Hernquist rotation (covered by the regression test below), or that the velocities are consistent with the potential of the sphere (they are not set from it).

(nb-example-disk)=
## Example 4: exponential disk sampling

$2\times10^5$ particles with `init_profile="disk"`, $R_d=0.2$, seed 1. The cylindrical radius is compared with the cumulative distribution $P(<R)=1-e^{-R/R_d}(1+R/R_d)$ of the surface density $\Sigma\propto e^{-R/R_d}$ (Kolmogorov–Smirnov distance) and its mean with $2R_d$.

```python
import io, sys
from contextlib import redirect_stdout
import numpy as np, cupy as cp
sys.path.insert(0, ".")
from resources.Classes.Simulation_Class import Simulation_Class
from resources.Classes.Nbody_classes.Baryonic_N_body import Baryons

with redirect_stdout(io.StringIO()):
    sim = Simulation_Class(dim=3, boundaries=[(-1.0, 1.0)] * 3, N=32, total_time=0.1, h=1e-3, output_root="<an ASCII path>")
N, Rd = 200000, 0.2
cp.random.seed(1)
d = Baryons(sim, N, 1.0, init_profile="disk", radius=Rd, center=(0.0, 0.0, 0.0))
x = np.sort(cp.asnumpy(cp.linalg.norm(d.positions[:, :2], axis=1)) / Rd)
cdf = 1 - np.exp(-x) * (1 + x)                                   # P(<R) of the surface density exp(-R/Rd)
ks = np.max(np.abs(cdf - np.arange(1, N + 1) / N))
print(f"mean R / Rd = {x.mean():.4f} (expected 2), Kolmogorov-Smirnov distance = {ks:.2e} (5% critical value {1.36 / np.sqrt(N):.2e})")
print("mean |z| =", float(cp.abs(d.positions[:, 2]).mean()), "(scale height 0.1);  mean v_phi =", float(cp.linalg.norm(d.velocities[:, :2], axis=1).mean()), "(200 * 1.0227 = 204.54)")
```

Result (**[run]**): $\langle R\rangle/R_d=2.0035$ (expected 2), Kolmogorov–Smirnov distance $1.57\times10^{-3}$ (5 % critical value $3.04\times10^{-3}$), $\langle\lvert z\rvert\rangle=0.0998$ (scale height 0.1), mean $v_\varphi=204.54$ ($200\times1.0227$). The regression test makes the same comparison for $2\times10^5$ particles, $R_d=0.07$ and the seed 11. The example tests the radial law of the sampling; it does not test the vertical profile beyond its mean, the isotropy of the azimuth, or any dynamical property (the disk is not in equilibrium).

(nb-example-selfforce)=
## Example 5: self-force and the momentum of a pair

(1) The acceleration a single particle receives from its own CIC density through the Poisson solver of the simulation and the same interpolation, compared with the acceleration of each of a pair at distance 0.4 kpc. (2) A pair of $10^6$ Msun particles integrated for $T=0.04$ Gyr with windows $h=2,1,0.5\times10^{-3}$ Gyr; the force grids are rebuilt from the deposited density before every window (the frozen force of `Evolution_Class` order 2), and $\lvert\mathbf v_1+\mathbf v_2\rvert/\lvert\mathbf v_1\rvert$ is the momentum that is not conserved.

```python
import io, sys
from contextlib import redirect_stdout
import numpy as np, cupy as cp
sys.path.insert(0, ".")
from resources.Classes.Simulation_Class import Simulation_Class
from resources.Classes.Nbody_classes.Baryonic_N_body import Baryons

with redirect_stdout(io.StringIO()):
    sim = Simulation_Class(dim=3, boundaries=[(-1.0, 1.0)] * 3, N=32, total_time=0.1, h=1e-3, output_root="<an ASCII path>")
    sim.initialize_simulation()                    # builds the Poisson solver and the force operator

def gravity_forces(b):
    """Force grids of the gravity of the particles alone: CIC deposit -> Poisson -> spectral gradient."""
    phi = sim.propagator.compute_gravity_potential(b.deposit_to_grid())
    return sim.propagator.compute_force_grids_from_potential(phi)

# 1) instantaneous self-force: one particle of 1e9 Msun at an off-node position, and a pair at distance 0.4 kpc
M = 1e9
one = Baryons(sim, 1, M, init_profile="uniform"); one.positions = cp.asarray([[0.1234, -0.0777, 0.3011]]); one.invalidate_density_cache()
self_a = cp.asnumpy(one._interpolate_force_trilinear(*gravity_forces(one)))[0]
pair = Baryons(sim, 2, 2 * M, init_profile="uniform"); pair.positions = cp.asarray([[-0.20, 0.01, 0.0], [0.19, -0.02, 0.03]]); pair.invalidate_density_cache()
a = cp.asnumpy(pair._interpolate_force_trilinear(*gravity_forces(pair)))
print(f"1) |a_self| = {np.linalg.norm(self_a):.2e};  pair |a1| = {np.linalg.norm(a[0]):.2e}, |a1 + a2| = {np.linalg.norm(a.sum(axis=0)):.2e};  ratio self / pair = {np.linalg.norm(self_a) / np.linalg.norm(a[0]):.1e}")

# 2) momentum of the pair (1e6 Msun each) over T = 0.04 Gyr, the force rebuilt from the deposited density before every window
M = 1e6
for h in (2e-3, 1e-3, 5e-4):
    b = Baryons(sim, 2, 2 * M, init_profile="uniform"); b.positions = cp.asarray([[-0.20, 0.01, 0.0], [0.19, -0.02, 0.03]]); b.invalidate_density_cache()
    for _ in range(round(0.04 / h)):
        b.drift(h, gravity_forces(b))
    v1 = float(cp.linalg.norm(b.velocities[0]))
    print(f"2) h = {h}: |v1| = {v1:.4f}, |v1 + v2| / |v1| = {float(cp.linalg.norm(b.velocities.sum(axis=0))) / v1:.3e}")
```

Result (**[run]**):

| Check | Result |
|---|---|
| acceleration of a single particle from its own density | $2.5\times10^{-10}$ kpc/Gyr² |
| acceleration of each of the pair; sum of the two | $2.6\times10^{3}$; $2.6\times10^{-10}$ kpc/Gyr² (ratio self / pair $9.6\times10^{-14}$) |
| $\lvert\mathbf v_1+\mathbf v_2\rvert/\lvert\mathbf v_1\rvert$ after $T=0.04$ Gyr, $h=2,1,0.5\times10^{-3}$ | 0.131, 0.0689, 0.0355 (with $\lvert\mathbf v_1\rvert=0.067,0.081,0.090$) |

The first row tests the instantaneous self-force cancellation for one off-node position and one pair geometry ([Numerical scheme](nb-selfforce)); it says nothing about the self-force of a particle that moved within a frozen field. The second shows that the momentum of the pair is not conserved and that the deviation halves with $h$ (first order), as expected for a force frozen over the window; the share of the frozen force was not separated from other sources, and angular momentum and energy of the orbit were not measured.

(nb-tests)=
## Tests

Kinds of check on this page: a **regression test** asserts exact or tolerance-bounded behaviour of one function on a small case (the new test below); a **convergence study** compares runs at several $h$ (the breathing-soliton and time-centred tests, the Kepler test); **physical or numerical validation** compares with an analytic solution (the examples above). A passing small regression test says that the stated behaviour holds for the stated case; it is not evidence of general numerical accuracy. Each test file runs on its own; `tests/run_all.py` runs them together (the new test was added to it) (see `tests/README.md`).

| Test | Executed | Checks |
|---|---|---|
| `tests/particle/test_particle_nbody_baryons.py` (new) | 2026-11-30 by this author, **PASS**, 15 s (grid $8^3$, no `evolve`) | regression test of the review fixes. `NBody`: CIC mass and periodic wrap (to $10^{-12}$), exact trilinear interpolation at nodes and midpoints; `integrate_leapfrog` evaluates the second force with the density of the drifted positions (no stale cache); `drift`: the same number of force evaluations for $\pm\Delta t$ with the right signed displacement, $\Delta t=0$ a no-op, a non-finite `dt`, velocity, acceleration or force grid rejected, force and potential grids of a wrong shape or type rejected, an empty component drifts, deposits zero and has zero kinetic energy, more than 50 requested substeps give exactly one warning and 51 evaluations, constructor validation (`N`, mass, `dim`, boundaries, `SinkNBody` still constructible). `Baryons`: `from_file` scaling with `dist_factor` and `vel_factor` independently and rejection of malformed files without modifying the object; the disk radius against Gamma(2, $R_d$) (mean $2.0035\,R_d$, KS $1.6\times10^{-3}$, tolerance $2.2/\sqrt n$); the Hernquist rotation about three axes ($\mathbf v\cdot\mathbf n=0$, $(\mathbf r\times\mathbf v)\cdot\mathbf n=j$, speed $j/\lvert\mathbf r_\perp\rvert$, finite for particles on the axis, rejected axes leave the state unchanged); the ring (default, scalar speed in three planes, vectors and `momenta` rejected, legacy `baryonic_model="ring"`); `uniform` (default zero, bulk velocity, `momenta`, dispersion); `cold_clump` (`momenta`, `as_momenta`, their combination rejected, `frac_main` limits); validation of arguments; every `initialize_*` invalidates the cache. Statistical checks use a fixed seed and tolerances of several standard errors; the grid is too small for accuracy statements |
| `tests/other/test_static_potential_baryons.py` | 2026-11-30 by this author, **PASS**, 43 s | a particle (`Baryons`, $N=1$), a sink and a gas cloud in a periodic harmonic well without gravity, half an oscillation period: position against $x_0\cos\omega t$, conservation of $K+W$ including $W_\mathrm{static}$; checkpoint round trip bitwise equal to the uninterrupted run |
| `tests/other/test_evolution_output_files.py` | 2026-11-30 by this author, **PASS**, 5 s | with one `Baryons` particle: `particle_trajectory.csv` has a row for every time $0,\dots,t_\mathrm{total}$, headers after a resume, `max_locations.txt` and the radial-profile centre |
| `tests/particle/test_particle_breathing_soliton.py` | **historical**: run on 2026-11-30 on the revision `d613b14` (before the working-tree changes), **PASS**, 523 s; not rerun | a test particle in the core of a breathing soliton (N = 64, $0.2$ Gyr, $h=4,2,1\times10^{-4}$ Gyr), frozen force of the window: the orbit at each $h$ against the orbit at the finest $h$; mean apparent order at least 0.9 (measured 1.41) and position error at $h=4\times10^{-4}$ below $5\times10^{-3}\,r_0$ (measured $1.3\times10^{-3}$) |
| `tests/particle/test_particle_time_centered_force.py` | **historical**: same revision, **PASS**, 1129 s; not rerun | the same setup with `baryon_time_centered_force = True`: mean apparent order at least 1.8 (measured 2.21), error at $h=4\times10^{-4}$ below $3\times10^{-4}\,r_0$ (measured $2.0\times10^{-5}$) |
| `tests/particle/test_particle_kepler_orbit.py` | not run | a particle on a circular orbit around a sink: (1) one substep per window equals the textbook DKD, (2) mean order of plain DKD at least 1.7, (3) production position error below $2\times10^{-3}\,r_0$. Not run: the reference orbit alone is 7680 RK4 steps at about 7 per second (about 17 minutes by the progress bar) |

The two historical convergence tests were not rerun because they need about 27 minutes of GPU time. The positive-`dt` path of `drift` and the interpolation are bitwise identical to the revision `d613b14` on a random 2000-particle state with three windows **[run]**, which supports, but does not prove, that their results carry over to the working tree.

Other tests that use `Baryons` as a test particle without testing it are `tests/other/test_time_step_gravity.py` and the files of `tests/sink/` ([Sink formation](../sink_formation.md)). No test covers the CIC deposit against the force interpolation at a useful resolution, the particle self-force or the self-gravitating dynamics; Examples 1 and 5 are not in the test set.

(nb-unverified)=
## Not verified

- `test_particle_kepler_orbit.py` was not run for this page; the claim that one substep per window is the textbook DKD is demonstrated only by the order of Example 2 and, for the substep rule, by the regression test.
- The convergence tests of the frozen and the time-centred force are historical results (previous revision); they were not rerun on the working tree.
- Orders 4 and 6 with particles (five or seven `drift` calls per step, two of them with a negative window): described from the code; the coefficients were computed, a run was not made. A particle run with `baryon_time_centered_force` in a real simulation is covered only by the breathing-soliton tests (one test particle).
- Dynamics of a self-gravitating population of many massive particles together with ψ; the self-force of a particle that moves within a frozen force window; angular momentum conservation.
- Behaviour when a particle accelerates strongly inside a window (the criteria are evaluated once at the start), and a window with several particles at very different speeds.
- The number of device-to-host transfers of `drift` (counted from the code, not instrumented) and the cause of the timings of [Cost](nb-cost).
- Isotropy of the Hernquist directions, the vertical profile of the disk beyond its mean, the positions of `cold_clump` and `spherical_clump` beyond the regression-test checks, `from_file` with a file larger than $N$ particles in a full simulation.
- A resumed run with particles compared with an uninterrupted one (the component round trip was compared attribute by attribute, a particle in a static potential resumes bitwise by `test_static_potential_baryons.py`); two `Baryons` components in one simulation; 1D and 2D simulations (rejected by the constructor).
- Memory of the CuPy pool for large $N$ and $N_g$, and the cost of `drift` at $N_g>64$.
- The bitwise equality of the positive-`dt` path with the revision `d613b14` was checked for one random state, not for all inputs.
