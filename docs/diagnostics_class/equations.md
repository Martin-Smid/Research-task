# Equations

(diag-kinetic)=
## Kinetic part: `K_flow`, `U_quantum`, `K_baryons`

For every wave function $\psi$ with $\rho = \lvert\psi\rvert^2$ (`calculate_density()`):

$$
K_\psi = \tfrac12\tilde\hbar^2\int\lvert\nabla\psi\rvert^2\,dV,\qquad
U_\mathrm{quantum} = \tfrac12\tilde\hbar^2\int\lvert\nabla\sqrt{\rho}\rvert^2\,dV,\qquad
K_\mathrm{flow} = K_\psi - U_\mathrm{quantum},
$$

summed over the wave functions. The gradients are spectral: `ifftn(1j * k_space[d] * fftn(f))` for every axis `d < dim`, applied to $\psi$ and to $\sqrt{\rho + 10^{-30}}$
(a regularization of the square root near zero density; the code divides by nothing there; its effect is negligible in the checks below: $U_\mathrm{quantum}$ of a plane wave is $10^{-27}$ against $K = 10^5$). $\int\dots dV$ is the sum times `prod(simulation.dx)`;
$\tilde\hbar$ is `simulation.h_bar_tilde` (read live, not the propagator's copy). Analytically, for $\psi = \sqrt\rho\,e^{i\theta}$,
$K_\mathrm{flow} = \tfrac12\tilde\hbar^2\int\rho\,\lvert\nabla\theta\rvert^2dV$; the code does not evaluate it that way, it subtracts two spectral integrals, so the identity holds for the discrete result only up to the resolution of $\psi$ and $\sqrt\rho$.

$$
K_\mathrm{baryons} = \sum_\mathrm{systems} \mathtt{kinetic\_energy()},\qquad
K_\mathrm{total} = K_\mathrm{flow} + U_\mathrm{quantum} + K_\mathrm{baryons}.
$$

`kinetic_energy()` is $\tfrac12 m_\mathrm{particle}\sum v^2$ for particles (`NBody`), $\tfrac12\sum m_i v_i^2$ for sinks (`SinkNBody`, variable masses) and $\tfrac12\int\rho v^2dV$ for
gas (`NBodyGas`); every system that has the method is included, sinks and gas as well.


(diag-potential)=
## Potential part: `W_self`, `W_static`, `W`

Let $\rho_w$ = `total_density` (waves, particles and gas, deposited without sinks), $\phi_w$ = `propagator.compute_gravity_potential(rho_w, use_external=False)` (always the potential of the density that is passed in, also when `add_external_density` makes the dynamics use the external density: the energy is that of `total_density`, not of the density that drives the kick; the periodic Poisson
solution of $\rho_w$, zero mean, zero everywhere with `use_gravity=False`; see [Poisson solver](prop-poisson)), $\phi_s$ = `sink_potential()` (analytic periodic potential of all
sinks, not evaluated if there are no sinks; zero with `use_gravity=False`, where $W_{ss}$ and the cross terms are set to zero), and $\rho_s$ the density deposited by the sinks (`deposit_to_grid_smoothed()` for a sink system with `smooth_force`, otherwise `deposit_to_grid()`).

$$
W_\mathrm{self} = \underbrace{\tfrac12\!\int\!\rho_w\phi_w\,dV}_{W_{ww}}
 + \underbrace{\tfrac12\!\int\!\rho_s\phi_s\,dV}_{W_{ss}}
 + \underbrace{\tfrac12\!\int\!\left(\rho_w\phi_s + \rho_s\phi_w\right)dV}_{W_{ws}},\qquad
W_\mathrm{static} = \int(\rho_w+\rho_s)\,\mathrm{Re}\,\phi_\mathrm{static}\,dV,
$$

$$
W = W_\mathrm{self} + W_\mathrm{static}.
$$

- `W_self` contains the cross terms with the sinks, not only the self-energy of $\rho_w$; it is the gravitational energy of everything.
- $W_{ss}$: if a sink system has `smooth_force` (the default) or `Diagnostics.analytic_sink_energy` is `True`, the grid integral is replaced by
  $\sum$ `SinkNBody.potential_energy_analytic()` over the sink systems, the analytic pair sum of Gaussian-extended bodies including the self terms and the periodic mean-density
  correction (it does not depend on the sub-cell position of a sink). `analytic_sink_energy` is `False` after construction; the test scripts `tests/sink/sink_energy_conservation.py` and
  `sink_friction_scan.py` set it from outside.
- $W_\mathrm{static}$ carries no factor $\tfrac12$ (the static potential is external). The field is taken from `simulation.evolution.static_potential_field` (evaluated once by Evolution) as long as `simulation.static_potential` is the function Evolution evaluated it from (`evolution._static_potential_source`); otherwise `simulation.static_potential(simulation)` is evaluated at that call. `None` gives 0. Replacing `sim.static_potential` after `initialize_simulation()` is not supported for the dynamics (propagators and baryon forces keep the cached field); the diagnostics follow the new function.
- Without sink systems $\phi_s$ and $\rho_s$ are not built and $W_{ss} = W_{ws} = 0$ exactly; with `smooth_force` or `analytic_sink_energy` the grid integral for $W_{ss}$ is not computed. Both shortcuts give bit for bit the same $W$ as the full formula.
- `W_self` and `W` are returned as `cp.real(...)` of the sums.


(diag-dissipation)=
## `U_iso` and `E_diss`

- `U_iso` = $\sum$ `internal_energy()` over the systems whose class name is exactly `NBodyGas` (`_is_gas_system`, case-insensitive): $\int\max(E-\tfrac12\rho v^2,\ \rho e_\mathrm{floor})\,dV$; 0 without gas.
- `E_diss` = `simulation.E_diss_sponge_total` $+$ for every sink system (`_is_sink_system`) `E_diss_kin_total + E_diss_formation_total + E_diss_merge_total + E_diss_uldm_total`.
  They are cumulative totals kept by the producers (`Evolution_Class._book_sponge_energy` for the sponge, the sink class for the others); `Diagnostics` only adds them.
- Then `Scribe.log_energy_detailed` forms $E_\mathrm{total} = K_\mathrm{total} + W + U_\mathrm{iso}$ and $E_\mathrm{tot,cons} = E_\mathrm{total} + E_\mathrm{diss}$.

Not in any column, as on the [Evolution page](ev-energy-diagnostics): the energy of the self-interaction potential and `NBodyGas.E_guard_injected`.


(diag-sources)=
## What is taken from where

| Quantity | Wave functions | `total_density` | Sinks | Gas | Other particles |
|---|---|---|---|---|---|
| $K_\mathrm{flow}$, $U_\mathrm{quantum}$ | $\psi$ itself (gradient of $\psi$ and of $\sqrt{\lvert\psi\rvert^2}$) | not used | not used | not used | not used |
| $K_\mathrm{baryons}$ | not used | not used | `kinetic_energy()` | `kinetic_energy()` | `kinetic_energy()` |
| $W_{ww}$ | through $\rho_w$ | $\rho_w$ | excluded | through $\rho_w$ | through $\rho_w$ |
| $W_{ss}$, $W_{ws}$ | through $\rho_w$ | $\rho_w$ | $\rho_s$ (deposit), $\phi_s$ (analytic) | through $\rho_w$ | through $\rho_w$ |
| $W_\mathrm{static}$ | through $\rho_w$ | $\rho_w$ | $\rho_s$ | through $\rho_w$ | through $\rho_w$ |
| $U_\mathrm{iso}$ | no | no | no | `internal_energy()` | no |
| $E_\mathrm{diss}$ | no (the sponge total is a simulation attribute) | no | four totals | no | no |

`total_density` is supplied by the caller. `Evolution_Class._compute_total_density` makes it from the wave functions and the non-sink baryonic systems, which is what the table assumes;
`Diagnostics` does not check it, so a different density given to `compute_energy` changes only the $W$ terms and not the kinetic ones.


(diag-units)=
## Units

All energies are in mass $\times$ (length/time)$^2$ of the simulation units (Msun kpc$^2$/Gyr$^2$ by default). Derived from the definitions: $\psi$ is a density amplitude ($\lvert\psi\rvert^2$ in Msun/kpc$^3$),
$\tilde\hbar$ in kpc$^2$/Gyr, so $\tilde\hbar^2\int\lvert\nabla\psi\rvert^2dV$ has the unit above; $\phi$ is a potential per unit mass (kpc$^2$/Gyr$^2$) and $G$ is `simulation.G` in the same system.
The check of the units against the analytic values below was done for the default units only (**[run]**).

