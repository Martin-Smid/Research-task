(prop-numerics)=
# Numerics and equations

Notation: $h$ is the time step, $f$ the `time_factor` (coefficient of the scheme, 1 for order 2), $\tilde\hbar$ = `h_bar_tilde`,
$k_j = 2\pi\,\mathrm{fftfreq}(N, dx_j)$ (`sim.k_space`, `float64`) and $k^2=\sum_{j=1}^{\mathrm{dim}} k_j^2$.
Overview and method table: [index](index.md); who applies the results: [One step](ev-one-step).

(prop-split-step)=
## Split-step propagators

(prop-kinetic)=
### Kinetic propagator

`compute_kinetic_propagator(time_factor=1)` returns, in Fourier space,

$$
\hat K(\mathbf k) = \exp\!\Big(-\,i\,\tilde\hbar\,\frac{h f}{2}\,k^2\Big).
$$

This is the exact evolution of free $\psi$ over the time $f h$ (the factor $\tfrac12$ comes from $-\tfrac{\tilde\hbar}{2}\nabla^2$, it is not a half step).
The result is `complex128`, shape `(N,)*dim`, on the **full** spectrum: it multiplies the complex transform of $\psi$. `Wave_function.drift(K)` does

```python
psi_k = fftn(psi); psi_k *= K; psi = ifftn(psi_k)
```

and `compute_kinetic_propagator(0.5)` squared equals the propagator for $f=1$ (difference 2e-16, run).

(prop-static)=
### Static-potential propagator

`compute_static_potential_propagator(potential_function, time_factor=1)` calls `potential_function(sim)` (an array broadcastable to the grid,
converted with `cp.asarray`; it may be complex) and returns, in real space,

$$
S(\mathbf x) = \exp\!\Big(-\,i\,\frac{h f}{\tilde\hbar}\,V_\mathrm{static}(\mathbf x)\Big),
$$

as `complex128` with the shape of the array that `potential_function` returns (grid-shaped for a full field, a scalar gives a 0-d array; run), which
the kick multiplies by broadcasting; `potential_function=None` gives a grid-shaped array of ones. `Evolution_Class` passes $f$ = coefficient $\times$ edge factor (the edge
factor 0.5 is the half kick of the first and last step of order 2). The propagator is built once per run, see [What is computed when](prop-when);
the potential is therefore constant in time for $\psi$. Baryons feel the real part of the same potential through `Evolution_Class`
([Simulation class](sim-static-potential)).

(prop-total-propagator)=
### Total (dynamic) propagator

`compute_total_propagator(density, psi=None, first_step=False, last_step=False, time_factor=1, extra_potential=None, gravity_potential=None)`
returns the kick factor of the **dynamic** potential $V$ ([assembly](prop-potentials)):

$$
P = \exp\!\Big(-\,i\,\frac{\Delta t}{\tilde\hbar}\,V\Big),\qquad
\Delta t = \begin{cases} h f/2 & \text{if first\_step or last\_step},\\ h f & \text{otherwise.}\end{cases}
$$

`complex128`. Both flags together give $hf/2$, not $hf/4$. Order 2 passes `first_step` for the opening half kick of the first step and `last_step`
for the closing half kick of the last one; orders 4 and 6 pass neither (their coefficients already contain the boundaries). Run (N = 16): for gravity only,
$P$ equals `exp(-1j*h*V/h_bar_tilde)` exactly, the `first_step` result squared equals the full one, `extra_potential` adds linearly.

`Evolution_Class` multiplies $P$ by the static propagator of the same kick (and by the analytic sink factor when sinks exist) and applies it as
`psi *= ...`. It is called **once per kick** without self-interaction (the result does not depend on `psi`) and once per wave function with it.

(prop-poisson)=
## Spectral Poisson solver

`solve_poisson(density, use_external=True)` and `compute_gravity_potential(density, use_external=True)`. Periodic box, mean subtracted:

$$
\nabla^2\Phi = 4\pi G\,(\rho-\bar\rho),\qquad
\hat\Phi(\mathbf k) = -\,4\pi G\,\frac{\widehat{\rho-\bar\rho}(\mathbf k)}{k^2}\ \ (\mathbf k\neq 0),\qquad \hat\Phi(\mathbf 0)=0 .
$$

$\Phi$ therefore has zero mean, and a constant density gives $\Phi = 0$ (run).

**Half-spectrum storage.** The density is real, so its spectrum is Hermitian and only the half with the last axis index $0,\dots,N/\!/2$
(`N // 2 + 1` values) is independent. The solver uses `rfftn` / `irfftn`; the arrays that it needs ($k^2$ of the half spectrum, the zero-mode mask)
are precomputed in `__init__` ([attributes](prop-init)).

1. `density - mean(density)`, cast to `float64`;
2. `rfftn`;
3. multiply by $-4\pi G$ and divide by `_poisson_denominator` (real, `float64`; the zero mode holds 1 there);
4. set the zero mode to 0;
5. `irfftn` with `s = density.shape` (so odd and even `N` both work); the result is `float64`.

The division order is fixed. Agreement with the full complex `fftn` formula is 1e-12 relative (`tests/other/test_propagator_rfft.py`); the
difference from the former complex-transform version is round-off, see [Performance and validation](prop-real-fft).

| | |
|---|---|
| input | `density`: CuPy array, shape `(N,)*dim`, mass per volume (Msun/kpc$^3$ in default units); any real dtype |
| output | `float64`, same shape, $\Phi$ in kpc$^2$/Gyr$^2$ |
| `use_gravity=False` | `compute_gravity_potential` returns zeros (`float64`) without any FFT; `solve_poisson` itself does not look at the switch |

(prop-external-density)=
### `use_external` and `overwrite_density`

With `overwrite_density=True` (set by `sim.add_external_density(rho)`) the solver **ignores its `density` argument** and solves for `sim.external_density`,
unless `use_external=False`, in which case the argument is used. The default (`use_external=True`) is the behaviour without the keyword. Precedence:

| `overwrite_density` | `use_external` | Source of $\rho$ |
|---|---|---|
| `False` | any | the `density` argument |
| `True` | `True` (default) | `sim.external_density` |
| `True` | `False` | the `density` argument |

Callers in `resources/` and whether they use the external density:

| Caller | Field | External density? |
|---|---|---|
| `Evolution_Class._compute_gravity_fields` (kick, force grids) and `compute_total_potential` | total density of the simulation | yes: it is the density that sources gravity |
| `Simulation_Class` time-step check (`check_time_step_restriction`) | initial total density | yes: the same gravity as the kick |
| `Baryonic_N_body` circular speed from the potential (zero density) | no density | yes: the potential the run will use |
| `Evolution_Class._book_sponge_energy` | density change `delta` of the damping | no (`use_external=False`) |
| `Evolution_Class._set_gas_potential`, `potential_update` | `total_density + d_rho` | yes: the gas must feel the same potential as the kick (its `d_rho` is then ignored) |
| `Diagnostics._compute_potential_energy` | the supplied density `rho_w` | no (`use_external=False`) |

```{note}
With an external density the gas does not see its own density change: `potential_update(d_rho)` returns the potential of `external_density`
whatever `d_rho` is. Whether and how that change should enter depends on what the external density represents; it is not modelled.
```

(prop-forces)=
## Force grids

`compute_force_grids_from_potential(potential)` returns the acceleration $\mathbf a=-\nabla\Phi$ by spectral differentiation,

$$
\hat a_j(\mathbf k) = -\,i\,k_j\,\hat\Phi(\mathbf k),\qquad a_j = \mathcal F^{-1}[\hat a_j],\quad j = 1,\dots,\mathrm{dim}.
$$

One `rfftn` of the potential (cast to `float64`; a complex input loses its imaginary part) and one `irfftn` with `s = potential.shape` per axis
$j<\mathrm{dim}$, multiplying by the precomputed `_force_k[j]` $=-ik_j$ of the half spectrum.

**Nyquist wavenumber.** For even `N` the Nyquist wavenumber of the **derivative axis** is set to zero in `_force_k` (odd `N` has no Nyquist mode). The real part
of the full complex transform has the same property, so this is what keeps the real-transform result equal to the full one;
without it the two would differ at order one on fields with Nyquist content.

| | |
|---|---|
| input | `potential`: real CuPy array, shape `(N,)*dim` |
| output | tuple `(Fx, Fy, Fz)` of `float64` arrays of the shape of `potential`; components with index $\ge$ `dim` are zero arrays (allocated only for the missing axes) |
| sign and units | acceleration, kpc/Gyr$^2$ for a potential in kpc$^2$/Gyr$^2$; the potential may be any field (gravity, environment plus sink potential, `static_potential`), the method does not know where it comes from |

Run: for $\Phi = -C\cos x\cos 2y$ the force agrees with the analytic one to 5e-15 of its amplitude; for `dim` = 1 and 2 `Fx` is correct to 4e-15 and the other
components are exactly 0. The forces are what `NBody.drift`, `SinkNBody.drift` and `NBodyGas.drift` interpolate or use ([One step](ev-order2), step 2).

(prop-potentials)=
## Potential assembly

`compute_total_potential(psi, density, include_static=False, extra_potential=None, gravity_potential=None)` adds the **dynamic** potentials:

$$
V = \underbrace{\Phi}_{\text{gravity}} \;+\; V_\mathrm{extra} \;+\; \underbrace{V_\mathrm{int}}_{\text{if self-interaction is on}} \;+\; \underbrace{V_s}_{\text{if a sponge exists}} .
$$

- $\Phi$ is `gravity_potential` if given (the evolution computes it once per kick and shares it between wave functions), otherwise a new
  `compute_gravity_potential(density)` (one Poisson solve).
- `extra_potential` is added to $\Phi$ when given. `Evolution_Class` does not pass it.
- $V_\mathrm{int}$ is added only if `sim.use_self_int` is true **and** `psi` is not `None`.
- $V_s$ is added only if `sim.sponge_potential` is not `None`.
- The static potential is not part of $V$: it acts through its own [propagator](prop-static). `include_static` is accepted and ignored.

```{note}
**dtype.** $V$ is `float64` for gravity only and `complex128` as soon as the self-interaction or the sponge enters (run). Without both, and
without `extra_potential`, the returned $V$ **is** the `gravity_potential` array object that was passed in (no copy); do not modify it in place.
```

(prop-self-int)=
### Self-interaction

`compute_self_interaction_potential(density, psi)` returns zeros (`float64`, shape of `psi`) when `sim.use_self_int` is false. Otherwise
`get_self_int_potential(density, psi, a_s)` is evaluated with $a_s$ converted from cm to code length units (`sim.a_s * units.cm` to `dUnits`,
cached in `_a_s_code`; the conversion is also done when `use_units=False`) and $\lambda = 32\pi a_s c/\hbar$ (`c`, `h_bar` of the simulation):

$$
V_\mathrm{int} = \frac{\lambda\,\tilde\hbar^{2}}{4c}\,\big(\psi\,\psi + 2\,\rho\,\psi\big) = \frac{8\pi a_s\tilde\hbar^2}{\hbar}\,\big(\psi^2 + 2\rho\,\psi\big),
$$

where $\psi^2$ is the product $\psi\cdot\psi$ (not $\lvert\psi\rvert^2$) and $\rho$ is the `density` argument (the total density: all wave functions plus
baryons, as the kick passes it). The result is `complex128`. The prefactor was checked numerically (run: `8*pi*a_s*h_bar_tilde**2/h_bar` equals the ratio
$V_\mathrm{int}/(\psi^2+2\rho\psi)$).

```{warning}
**Experimental.** The physical meaning and the units of this potential have not been checked; it is complex and proportional to $\psi$, not to
$\lvert\psi\rvert^2$. It is off by default (`self_int=False`, `tests/other/test_self_int_default.py`); do not use it for production runs
([Simulation class](sim-self-int)).
```

(prop-sponge)=
### Sponge

`compute_sponge_potential()` returns `sim.sponge_potential` (built by `Simulation_Class._build_sponge_potential`, stored as `complex64`, purely
imaginary) or, without a sponge, zeros (`complex128`). In a kick of positive length $\Delta t>0$ it is a pure damping factor:

$$
V_s = -\frac{i}{2}V_0\,S(r)\ \Rightarrow\ \lvert e^{-i\,\Delta t\,V_s/\tilde\hbar}\rvert = e^{-\Delta t\,V_0 S/(2\tilde\hbar)} \le 1\quad(\Delta t>0),
$$

with $S$ and the radii defined in [Simulation class](sim-sponge). The energy that it removes is booked by `Evolution_Class._book_sponge_energy`
([Simulation class](sim-sponge-energy)). Run (N = 16, $V_0=0.6$, $h=10^{-3}$): the smallest modulus of the kick propagator is 0.99992.

```{warning}
The factor damps only for a **positive** time sub-step. In orders 4 and 6 some coefficients $f$ are negative, so the sponge factor of such a kick is
**larger than 1** (run: `time_factor = -0.3` gave moduli up to 1.00002, against a minimum of 0.99992 for `time_factor = 1`, same setup). The coefficients of
each order sum to 1, so the product of the kick factors equals that of one full step; inside the step, however, the field is amplified at the sponge during the negative
sub-steps, and the drifts in between do not commute with the sponge factor.
```
