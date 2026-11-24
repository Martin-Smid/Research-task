# Propagators and the Poisson solver: `Propagator_Class`

Reference for {py:class}`Propagator_Class <resources.Classes.Propagator_Class.Propagator_Class>`
(`resources/Classes/Propagator_Class.py`): the operators of the split-step scheme (kinetic and potential propagators), the
FFT Poisson solver, the potential of the self-interaction and of the sponge, and the force grids $-\nabla\Phi$.
Verified on 2026-11-24 on the state committed with this file (parent commit `9201d6b`, see `git log -- docs/propagator.md`); it includes the removal of the unused
attributes, `use_external` in `solve_poisson`, the analytic sink potential for `dim < 3`, one dynamic propagator per kick without
self-interaction and the static propagators with the edge factor 0.5 only for order 2;
by reading the code unless a statement says "run".
Who calls the class and in which order: `docs/evolution_class/integration.md`. Sponge, `static_potential`, time-step check: `docs/simulation_class/physics.md`, `configuration.md`.

## Role and lifetime

`Propagator_Class` does not advance anything by itself. It **builds the operators** that `Evolution_Class` applies
(the kick multiplies $\psi$ in real space, the drift multiplies $\hat\psi$ in Fourier space) and the fields the baryons feel.
The scheme solves

$$
i\,\partial_t\psi = -\frac{\tilde\hbar}{2}\nabla^2\psi + \frac{V}{\tilde\hbar}\,\psi ,\qquad \tilde\hbar = \hbar/m ,
$$

with $V$ the potential per unit mass (the code works in kpc, Gyr, Msun by default; $\tilde\hbar$ = `h_bar_tilde` in kpc$^2$/Gyr,
$V$ in kpc$^2$/Gyr$^2$).

- **Created** by `Simulation_Class.initialize_simulation()` as `sim.propagator = Propagator_Class(sim)`, right before
  `Evolution_Class` (which receives it). `sim.propagator` is `None` before that and again after `start_new_segment`
  until the next `initialize_simulation()`. It is also usable on its own: `Propagator_Class(sim)` needs only a constructed
  `Simulation_Class` (no wave function, no `initialize_simulation`); the examples below do that (run).
- **Copied at construction** (not read again): `dim`, `h`, `dx`, `N`, `grids`, `k_space`, `G`, `h_bar`, `h_bar_tilde`.
  Changing `sim.h` afterwards does not change `propagator.h` (run: `sim.h = 5e-3` left `propagator.h = 1e-3`); a new
  `initialize_simulation()` builds a new object.
- **Read live from the simulation** at every call: `use_gravity`, `use_self_int`, `a_s`, `sponge_potential`, `overwrite_density`,
  `external_density`, `c`, `h_bar`, `h_bar_tilde`, `static_potential` (only the function passed in).
- **Precomputed in `__init__`**: the Poisson denominator $k^2$ (below). Everything else is computed when a method is called.

### Attributes

| Attribute | Content | Used by |
|---|---|---|
| `simulation`, `dim`, `h`, `dx`, `N`, `grids`, `k_space`, `G`, `h_bar`, `h_bar_tilde` | copies of the simulation values (see above); with `use_units=False` the last three are 1 | `dim`, `h`, `k_space`, `G`, `h_bar_tilde`, `grids` are used by the methods; `Evolution_Class` reads `propagator.k_space` and `propagator.G` (analytic sink potential) |
| `_poisson_denominator` | $k^2$ on the grid, `complex128`, shape `(N,)*dim`, with 1 at the zero mode | `solve_poisson` |
| `_poisson_zero` | boolean mask of the zero mode (one cell, the cell with $\mathbf k = 0$) | `solve_poisson` |
| `_a_s_code` | cache `(a_s in cm, a_s in code length units)`; refreshed when `sim.a_s` changes | `compute_self_interaction_potential` |

The propagators and potentials returned by the methods are not stored on the object (`Evolution_Class` keeps its own dictionaries).

### `use_units=False`

`setup_units` of the simulation already sets `h_bar = h_bar_tilde = G = c = mass_s = 1`; the constructor of `Propagator_Class`
sets its own `h_bar`, `h_bar_tilde` and `G` to 1 again (run: both are 1). The grid and $k^2$ do not depend on the units, so
$\tilde\hbar = G = 1$ is all that changes in the formulas below. `compute_self_interaction_potential` still converts `a_s` from
cm to `dUnits` with astropy; see *Unverified*.

## The operators

Notation: $h$ time step, $f$ the `time_factor` (coefficient of the scheme, 1 for order 2), $\tilde\hbar$ = `h_bar_tilde`.

### Kinetic propagator

`compute_kinetic_propagator(time_factor=1)` returns, in Fourier space,

$$
\hat K(\mathbf k) = \exp\!\Big(-\,i\,\tilde\hbar\,\frac{h f}{2}\,k^2\Big),\qquad k^2=\sum_{j=1}^{\mathrm{dim}} k_j^2 ,
$$

with $k_j = 2\pi\,\mathrm{fftfreq}(N, dx_j)$ (`sim.k_space`, float64). This is the exact evolution of free $\psi$ over the time
$f h$. The result is `complex128`, shape `(N,)*dim`. `Wave_function.drift(K)` does
`psi_k = fftn(psi); psi_k *= K; psi = ifftn(psi_k)`. Run: a plane wave $e^{ik_0x}$ gets the phase $-\tilde\hbar k_0^2 h/2$
(example (b) below); `compute_kinetic_propagator(0.5)` squared equals the propagator for $f=1$ (difference 2e-16).

### Static-potential propagator

`compute_static_potential_propagator(potential_function, time_factor=1)`: calls `potential_function(sim)` (an array
broadcastable to the grid, converted with `cp.asarray`; it may be complex) and returns, in real space,

$$
S(\mathbf x) = \exp\!\Big(-\,i\,\frac{h f}{\tilde\hbar}\,V_\mathrm{static}(\mathbf x)\Big),
$$

`complex128`. With `potential_function=None` it returns an array of ones. `Evolution_Class` passes
`f = coefficient * edge_factor` (the edge factor 0.5 is the half kick of the first and last step of order 2).

### Gravitational potential (Poisson solver)

`solve_poisson(density)`, `compute_gravity_potential(density)`. Periodic box, mean subtracted:

$$
\nabla^2\Phi = 4\pi G\,(\rho-\bar\rho),\qquad
\hat\Phi(\mathbf k) = -\,4\pi G\,\frac{\widehat{\rho-\bar\rho}(\mathbf k)}{k^2}\ \ (\mathbf k\neq 0),\qquad \hat\Phi(\mathbf 0)=0 ,
$$

so $\Phi$ has zero mean (run: mean 1e-22 for a potential of amplitude 2e-5) and a constant density gives $\Phi = 0$ (run).
Steps: `density - mean`, cast to `complex128`, `fftn`, multiply by $-4\pi G$, divide by `_poisson_denominator`, set the zero
mode to 0, `ifftn`, take the real part, cast to `float64`. The division order is fixed (the benchmarks compare bitwise).

| | |
|---|---|
| input | `density`: CuPy array, shape `(N,)*dim`, mass per volume (Msun/kpc$^3$ in default units); any real dtype |
| output | `float64`, same shape, $\Phi$ in kpc$^2$/Gyr$^2$ |
| `use_gravity=False` | `compute_gravity_potential` returns zeros (`float64`) without any FFT; `solve_poisson` itself does not look at the switch |
| `overwrite_density=True` (`sim.add_external_density(rho)`) | by default `solve_poisson` and `compute_gravity_potential` **ignore their argument** and use `sim.external_density`; with `use_external=False` the argument is used. The sponge bookkeeping and the potential energy solve for another field and pass `use_external=False` (table below); the kick, the gas refresh, the time-step check and the initial circular speed of baryons use the external density (`tests/other/test_propagator_external_density.py`, `test_propagator_external_density_callers.py`) |

`compute_gravity_potential` is the entry point used everywhere (kick, force grids, energy diagnostics, time-step check,
gas refresh, sponge bookkeeping); `solve_poisson` is called directly by some tests. Callers in `resources/` and whether they use the external density:

| Caller | Field | External density? |
|---|---|---|
| `Evolution_Class._compute_gravity_fields` (kick, force grids) and `compute_total_potential` | total density of the simulation | yes: it is the density that sources gravity |
| `Simulation_Class` time-step check (`check_time_step_restriction`) | initial total density | yes: the same gravity as the kick |
| `Baryonic_N_body` circular speed from the potential (zero density) | no density | yes: the potential the run will use |
| `Evolution_Class._book_sponge_energy` | density change `delta` of the damping | no (`use_external=False`) |
| `Evolution_Class._set_gas_potential`, `potential_update` | `total_density + d_rho` | yes: the gas must feel the same potential as the kick (its `d_rho` is then ignored, see *Unverified*) |
| `Diagnostics._compute_potential_energy` | the supplied density `rho_w` | no (`use_external=False`) |

### Self-interaction

`compute_self_interaction_potential(density, psi)` returns zeros (`float64`, shape of `psi`) when `sim.use_self_int` is false.
Otherwise, with $a_s$ converted from cm to code length units (`sim.a_s * units.cm` to `dUnits`, cached in `_a_s_code`)
and $\lambda = 32\pi a_s c/\hbar$ (`c`, `h_bar` of the simulation),

$$
V_\mathrm{int} = \frac{\lambda\,\tilde\hbar^{2}}{4c}\,\big(\psi\,\psi + 2\,\rho\,\psi\big) = \frac{8\pi a_s\tilde\hbar^2}{\hbar}\,\big(\psi^2 + 2\rho\,\psi\big),
$$

where $\psi^2$ is the product $\psi\cdot\psi$ (not $\lvert\psi\rvert^2$) and $\rho$ is the `density` argument (the total density:
all wave functions plus baryons, as the kick passes it). The result is `complex128`. The prefactor was checked numerically
(run: `8*pi*a_s*h_bar_tilde**2/h_bar` equals the ratio $V_\mathrm{int}/(\psi^2+2\rho\psi)$). **Experimental**; off by default
(`docs/simulation_class/physics.md`, section `self_int`, `a_s`).

### Sponge

`compute_sponge_potential()` returns `sim.sponge_potential` (built by `Simulation_Class._build_sponge_potential`, stored as
`complex64`, purely imaginary) or, without a sponge, zeros (`complex128`). In the kick it is a pure damping factor:

$$
V_s = -\frac{i}{2}V_0\,S(r)\ \Rightarrow\ \lvert e^{-i\,\Delta t\,V_s/\tilde\hbar}\rvert = e^{-\Delta t\,V_0 S/(2\tilde\hbar)} \le 1 ,
$$

with $S$ and the radii defined in `docs/simulation_class/physics.md`. Run (N = 16, $V_0=0.6$, $h=10^{-3}$): the smallest modulus of the
kick propagator is 0.99992.

### Total potential and total propagator

`compute_total_potential(psi, density, include_static=False, extra_potential=None, gravity_potential=None)` adds the
**dynamic** potentials (the static potential is applied separately through its own propagator):

$$
V = \underbrace{\Phi}_{\text{gravity}} \;+\; V_\mathrm{extra} \;+\; \underbrace{V_\mathrm{int}}_{\text{if self-interaction is on}} \;+\; \underbrace{V_s}_{\text{if a sponge exists}} .
$$

- $\Phi$ is `gravity_potential` if given (the evolution computes it once per kick and shares it between wave functions),
  otherwise a new `compute_gravity_potential(density)` (one Poisson solve).
- `extra_potential` is added to $\Phi$ when given. `Evolution_Class` does not pass it. `include_static` is ignored.
- dtype: `float64` for gravity only; `complex128` as soon as the self-interaction or the sponge enters (run: both).
  Without self-interaction and sponge, `V` is the same array object as `gravity_potential`.

`compute_total_propagator(density, psi=None, first_step=False, last_step=False, time_factor=1, extra_potential=None, gravity_potential=None)`
returns

$$
P = \exp\!\Big(-\,i\,\frac{\Delta t}{\tilde\hbar}\,V\Big),\qquad
\Delta t = \begin{cases} h f/2 & \text{if first\_step or last\_step},\\ h f & \text{otherwise,}\end{cases}
$$

as `complex128`. Both flags together give $hf/2$, not $hf/4$ (run). Run (N = 16): for gravity only $P$ equals
`exp(-1j*h*V/h_bar_tilde)` exactly; the `first_step` result squared equals the full one; `extra_potential` adds linearly.
The evolution multiplies it by the static propagator of the same kick (and by the analytic sink factor when sinks exist) and
applies it as `psi *= ...`. It is called **once per kick** without self-interaction (the result does not depend on `psi`) and once per wave function with it ($V_\mathrm{int}$ depends on `psi`).

### Force grids

`compute_force_grids_from_potential(potential)`: the acceleration $\mathbf a=-\nabla\Phi$ by spectral differentiation,

$$
\hat a_j(\mathbf k) = -\,i\,k_j\,\hat\Phi(\mathbf k),\qquad a_j = \mathrm{Re}\,\mathcal F^{-1}[\hat a_j],\quad j = 1,\dots,\mathrm{dim}.
$$

| | |
|---|---|
| input | `potential`: real CuPy array, shape `(N,)*dim` (any real dtype; cast to `complex128`) |
| output | tuple `(Fx, Fy, Fz)` of `float64` arrays of the shape of `potential`; components with index $\ge$ `dim` are zero arrays, allocated only for the missing axes (run for `dim` = 1 and 2: `Fx` correct to 3e-15, the others exactly 0) |
| sign and units | the force per unit mass (acceleration), kpc/Gyr$^2$ for a potential in kpc$^2$/Gyr$^2$; the potential may be any field (gravity, environment plus sink potential, `static_potential`), the method does not know where it comes from |

The grid forces are what `NBody.drift`, `SinkNBody.drift` and `NBodyGas.drift` interpolate or use (see `docs/evolution_class/integration.md`,
order 2, step 2). Run: for $\Phi = -C\cos x\cos 2y$ the force agrees with the analytic one to 7e-15 of its amplitude.

## What is computed when

| Quantity | When | Where it lives |
|---|---|---|
| $k^2$ denominator, zero-mode mask | once, `Propagator_Class.__init__` | `_poisson_denominator`, `_poisson_zero` |
| kinetic propagators | once per run, `Evolution_Class._calculate_coefficients_and_propagators`: 1 array (order 2, key `full`), 2 (order 4, keys `t1`, `t2`), 4 (order 6, keys `v1`...`v4`) | `Evolution_Class.kinetic_propagators`; the drift reads them |
| static propagators | once per run, only with `static_potential`: for every kick coefficient, with both edge factors 1.0 and 0.5 only in order 2: 2 arrays (order 2), 3 (order 4, keys `v0`, `v1`, `v2`), 4 (order 6, keys `t1`...`t4`); `static_potential` is evaluated once for each | `Evolution_Class.static_propagators`, keys `(label, edge_factor)` (run: the counts and keys above) |
| gravity potential | every kick (one Poisson solve, shared by all wave functions); extra solves in the energy record, the sponge bookkeeping, the gas refresh and the time-step check | not stored by the propagator |
| total potential and total propagator | every kick, once (once per wave function with self-interaction) | `psi` is multiplied, the array is not kept |
| force grids | every step with baryons (order 2: once, plus once more for sinks without the sink potential, plus once more with `baryon_time_centered_force`); every kick for orders 4 and 6 | passed to the baryonic `drift` |

Orders 4 and 6 build no edge-factor 0.5 static propagators because their kicks never use them (edge flags
are false there, `_evolve_order_4`, `_evolve_order_6`; `tests/other/test_static_propagators_edge.py`). The kinetic propagator of every order is applied at the same $h$ the
propagator had at construction.

## Switches

| Switch | Effect on `Propagator_Class` |
|---|---|
| `use_gravity=False` | `compute_gravity_potential` returns zeros (no FFT); kick potential is then only self-interaction and sponge; `solve_poisson` and `compute_force_grids_from_potential` still work when called directly |
| `add_external_density(rho)` | `overwrite_density=True`: the Poisson solves for the simulation's density (kick, time-step check) use `rho` instead of their argument; the sponge bookkeeping and `Diagnostics` pass `use_external=False` and solve for their argument |
| `use_self_int`, `a_s` | $V_\mathrm{int}$ is added to the kick potential, `a_s` in cm is converted once and cached; toggled live through the attribute on the simulation (the next kick sees it) |
| `use_sponge` (and `sponge_V0`) | `sim.sponge_potential` is not `None`: it is added to the kick potential; read live at every kick |
| `static_potential` | adds the static propagators (above); the potential is not part of `compute_total_potential` |
| `use_units=False` | $\tilde\hbar = G = h_\mathrm{bar} = 1$ in the formulas (see above) |
| `dim` | `k_space` has `dim` components; $k^2$, the Poisson solver and the kinetic propagator use all of them; `compute_force_grids_from_potential` differentiates along the first `dim` axes and returns zeros for the rest |

## Cost and precision

FFT calls, counted by wrapping `cp.fft.fftn` and `cp.fft.ifftn` (run, N = 32, `dim` = 3, one call of each method):

| Method | `fftn` | `ifftn` |
|---|---|---|
| `compute_kinetic_propagator`, `compute_static_potential_propagator`, `compute_self_interaction_potential`, `compute_sponge_potential` | 0 | 0 |
| `solve_poisson`, `compute_gravity_potential` (with gravity) | 1 | 1 |
| `compute_gravity_potential` with `use_gravity=False` | 0 | 0 |
| `compute_total_potential`, `compute_total_propagator` without `gravity_potential` | 1 | 1 |
| the same with `gravity_potential` given | 0 | 0 |
| `compute_force_grids_from_potential`, `dim` = 3 | 1 | 3 |
| `Wave_function.drift` (the application of a kinetic propagator, per wave function) | 1 | 1 |

For `dim` 1 or 2 the force grids need 1 `fftn` and `dim` `ifftn` (by reading; not counted). Totals per step for whole configurations
are in `docs/evolution_class/performance_and_validation.md` (*Cost*).

Memory (run, N = 64, `dim` = 3, CuPy memory pool emptied before the call; the pool keeps the freed blocks, so this is the
pool size after the call, which includes the returned arrays and the temporaries): `solve_poisson` 14 MiB, `compute_force_grids_from_potential` 22 MiB,
`compute_kinetic_propagator` 12 MiB. One `float64` grid is 2 MiB and one `complex128` grid 4 MiB at this size.
Persistent: `_poisson_denominator` (`complex128`) and `_poisson_zero` (`bool`), 17 bytes per cell; every stored kinetic and
static propagator is one `complex128` grid (16 bytes per cell).

Precision: $k$ and the Poisson input after the cast are `float64`/`complex128`; the denominators and all propagators are
`complex128`; potentials and forces are returned as `float64`, except potentials that contain the self-interaction or the
sponge (`complex128`). The sponge array itself is stored as `complex64` by the simulation.

## Examples

Both need a CUDA GPU, run from the repository root, write nothing to disk (the constructors create no output folder) and take a
few seconds. On Windows call `examples._runtime.configure_cuda_on_windows()` before CuPy is imported, as the scripts in `examples/` do.
Run 2026-11-24.

### (a) Poisson solver on a known solution

For $\rho = \rho_0 + A\cos x\cos 2y$ on $[-\pi,\pi)^3$ one has $k^2 = 5$, so
$\Phi = -4\pi G A\cos x\cos 2y/5$ (zero mean).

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

Result (run): amplitude 2.26e-05, relative error 8e-16, mean about 1e-22, dtype `float64`. The error is rounding
only: the density is a single Fourier mode.

### (b) Kinetic propagator on a plane wave

A plane wave $\psi=e^{ik_0x}$ with $k_0 = 2\pi m/L$ is an eigenfunction of $\hat K$: after one application the
phase must be $-\tilde\hbar k_0^2 h/2$ everywhere and the modulus 1.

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

Result (run): both phases are $-3.4832\times10^{-3}$ (relative difference 9e-16), spread over the grid 5e-16, modulus
deviates from 1 by 4e-16.

## Tests

`tests/other/test_propagator_operators.py` checks the operators against analytic results (Poisson solution to 1e-12 with zero mean, kinetic phase and
half step, force grids for `dim` 1, 2, 3, half step of `compute_total_propagator`), `tests/other/test_propagator_external_density.py` the
`use_external` switch and `tests/other/test_propagator_sink_low_dim.py` the analytic sink potential for `dim` 1, 2, 3 (a stand-in sink, no evolution),
`test_propagator_external_density_callers.py` the callers above, `test_kick_total_propagator_count.py` the propagator count per kick and `test_static_propagators_edge.py` the static propagator keys.
Tests that call its methods directly (search by name):
`tests/particle/test_particle_breathing_soliton.py`, `tests/particle/test_particle_kepler_orbit.py`, `tests/sink/test_sink_force_vs_analytic.py`
and `tests/sink/test_sink_force_smoothing.py` (`compute_force_grids_from_potential`, the last also `compute_gravity_potential`),
`tests/gas/test_gas_gravity_work_conservation.py` and `tests/gas/test_gas_internal_energy_positive.py` (`solve_poisson` and the force grids),
`tests/sink/test_sink_gravity_single_count.py` (a recording stand-in replaces the propagator; one gravity solve per kick).
`tests/other/test_self_int_default.py` only checks that `self_int` is off by default. Everything else reaches the class through
`initialize_simulation`/`evolve`. `resources/diagnostics/check_optimization_rtx3070.py` counts `solve_poisson` calls and the
benchmarks of `chats_playground.py` compare the results bitwise.

## Unverified

- Accuracy of the kinetic and static-potential propagators for orders 4 and 6 and of the splitting error in general (only the
  single operators were checked against exact solutions, not their composition).
- The self-interaction potential: the formula was read and its prefactor checked, but its physical meaning and units were not;
  `a_s` is converted from cm to `dUnits` also when `use_units=False`, and what the result means there was not examined.
- That `compute_force_grids_from_potential` is meaningful for potentials with a component at the Nyquist wavenumber (it is
  not treated specially); only smooth fields were run.
- FFT counts for `dim` 1 and 2 (read, not counted) and the pool sizes for other grid sizes than N = 64 (the 14, 22 and 12 MiB are for one run).
- With an external density the gas does not see its own density change: `potential_update(d_rho)` returns the potential of `external_density` whatever `d_rho` is. The consistent variant would be Poisson of `external_density + d_rho`; it is not implemented.
- Sponge radii and the sponge's physical effect: not run here (`docs/simulation_class/physics.md`); only the damping factor of one kick was inspected.
- `use_units=False` end to end: the constructor values were run, a full evolution with it was not.
