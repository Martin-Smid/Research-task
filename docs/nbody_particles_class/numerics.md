(nb-numerics)=
# Numerical scheme

**Verified against:** branch `working_with_chat`, 2026-11-30, base commit `d613b14` **plus uncommitted changes** in `NBody.py` and `Baryonic_N_body.py`; the text describes the working tree, not an identical committed version. Status markers: **[run]** confirmed by a short run on the RTX 3070 notebook (conditions stated at each result), **[test: `name`]** covered by the named test, **[unverified]** only read in the code.

This page describes what `NBody.deposit_to_grid`, the force interpolation, `NBody.drift` and `NBody.integrate_leapfrog` compute. The class is on [Particles](nb-class), the checked results on [Performance and validation](performance_and_validation.md).

(nb-grid)=
## Grid and coordinates

The grid has $N_g=$ `sim.N` nodes per axis (the same number for every axis) on the box $[x_\mathrm{min},x_\mathrm{max})$ per axis with $L_d=x_{\mathrm{max},d}-x_{\mathrm{min},d}$, spacing $\mathrm dx_d=L_d/N_g$ and cell volume $\mathrm dV$. The fields (density, force components) are stored at the **nodes** $x_i=x_\mathrm{min}+i\,\mathrm dx$, $i=0,\dots,N_g-1$; $x_\mathrm{max}$ is not a node (for $N_g=32$ on $[-1,1)$ the first axis runs from $-1$ to $0.9375$ **[run]**). "Cell" below means the interval $[x_i,x_{i+1})$ between two neighbouring nodes in which a particle lies; the density carried by a node is the mass assigned to it divided by $\mathrm dV$. A particle coordinate $p$ is wrapped, $p\to x_\mathrm{min}+\big((p-x_\mathrm{min})\bmod L\big)$, and then expressed in grid units

$$
s=\frac{p-x_\mathrm{min}}{L}\,N_g,\qquad i_0=\lfloor s\rfloor,\qquad t=s-i_0\in[0,1).
$$

The particle lies between the nodes $i_0$ and $i_1=(i_0+1)\bmod N_g$ with the linear weights $1-t$ and $t$. The same arithmetic is used for the deposit and for the interpolation, so a particle outside the box acts as its periodic image. The code uses three axes with the same $N_g$ (`(N_g,) * dim` for the density, `boundaries[0..2]` for the box); a simulation with another `dim` is rejected by the constructor.

(nb-deposit)=
## Deposit: cloud in cell

`deposit_to_grid` returns the density in mass per volume,

$$
\rho_{ijk}=\frac{m_\mathrm{particle}}{\mathrm dV}\sum_{p}W^x_{i}(p)\,W^y_{j}(p)\,W^z_{k}(p),\qquad W_{i_0}=1-t,\quad W_{i_1}=t,\quad\text{otherwise }0,
$$

that is a trilinear (cloud-in-cell) assignment to the 8 corner nodes of the cell of each particle, with periodic neighbours. The eight contributions are added with `cupyx.scatter_add` onto the flattened array (atomic additions, so particles that share a node are summed correctly). The result is `float64`, allocated on every call that misses the cache; the node index is computed in `int32`. The call is a sequence of elementwise CuPy operations plus the eight scatter-adds ([Cost](nb-cost)).

The weights of one particle sum to 1, so the deposited mass equals $N\,m_\mathrm{particle}$ mathematically for any particle positions; in floating point it holds up to rounding. In the run below the relative error of the total mass was 0, which is a result of that case, not a proof of bitwise-exact conservation for other configurations. The first moment is conserved in the same sense for particles whose cell does not straddle the periodic boundary. Properties measured with the `Baryons` class on $N_g=32$, $[-1,1)^3$ ([example 1](nb-example-deposit)) **[run]**:

- a particle at a known offset $(0.25,0.5,0.75)$ cells from the node $(5,7,9)$ gives exactly 8 non-zero nodes with the masses $m\,W^xW^yW^z$ (largest deviation from the expected values 0);
- a particle $0.25$ cell below $x_\mathrm{max}$ gives $0.25\,m$ to node 31 and $0.75\,m$ to node 0 on that axis; a particle at $x=-1.3$ gives the same array as one at $x=0.7$;
- the total mass $\sum\rho\,\mathrm dV$ equals $N m_\mathrm{particle}$ (relative error 0 for 1000 particles);
- repeated deposits of the same positions agree to rounding, not bit for bit: the atomic additions are made in an order that the GPU decides (identical arrays for 1 to 10 particles, differences up to $3\times10^{-16}$ relative for $10^5$ particles);
- the first moment $\sum\rho\,\mathbf x\,\mathrm dV$ equals $m_\mathrm{particle}\sum_p\mathbf p$: the centre of mass of the grid and of the particles differ by $1.5\times10^{-17}$ for particles in $[-0.8,0.8]^3$ (far from the boundary, where the coordinates are not wrapped).

(nb-cache-scheme)=
The result is cached in `_density_cache`; `_density_cache_valid` is set to `True` after a deposit and to `False` by `invalidate_density_cache()`, which `drift`, `integrate_leapfrog` (twice) and every `initialize_*` call. A particle moved by other code (a sink, the user) needs an explicit `invalidate_density_cache()` ([cache](nb-cache)).

(nb-force)=
## Force on the particles

`drift` accepts the force in two forms, chosen by the type of `potential_grid`:

- a tuple or list of exactly three arrays $(F_x,F_y,F_z)$, each of shape `(N_g,) * 3`: used as given. This is what `Evolution_Class` passes: the grids of $-\nabla\Phi$ made by the Poisson solver ([Poisson solver and forces](prop-forces)). The arrays are read only. A wrong number of arrays or a wrong shape raises `ValueError` (without the check CuPy advanced indexing would wrap indices of a wrongly sized grid) **[run]**, **[test: `test_particle_nbody_baryons.py`]**;
- a potential array $\Phi$ of shape `(N_g,) * 3` (`ValueError` otherwise): `interpolate_force_from_grid` forms $\mathbf F=-\nabla\Phi$ by FFT, $F_d=\mathrm{Re}\,\mathcal F^{-1}\big[-\mathrm i\,k_d\,\mathcal F[\Phi]\big]$ with $k_d=2\pi\,\mathrm{fftfreq}(N_g,\mathrm dx_d)$ in `complex128` (four transforms of the whole grid per call), and then interpolates. In `drift` this is done again at every force evaluation; the array form is not used by `Evolution_Class`. Both forms give the same positions for a force grid made the same way (maximum difference of $x$ after one window: 0, earlier revision **[run]**).

The interpolation to the particle (`_interpolate_force_trilinear`) uses the weights and indices of the deposit: the force of a particle is the weighted sum of its 8 corner values,

$$
\mathbf F_p=\sum_{\text{corners}}W^x W^y W^z\,\mathbf F_{ijk},
$$

computed as three nested linear interpolations (first in $x$, then $y$, then $z$). The result `(N, 3)` is `float64`. The interpolated force is continuous but piecewise linear in each coordinate: its derivative jumps at the cell faces. For a smooth field the error is that of linear interpolation: for $\Phi=A\sum_d(1-\cos kx_d)$ with $k\,\mathrm dx=0.196$ the largest error of the force at 2000 random points was $4.79\times10^{-3}$ of the largest force (the bound $(k\,\mathrm dx)^2/8=4.82\times10^{-3}$), at the nodes $6\times10^{-14}$ in absolute value, and the values at $x=0.99$ and $x=-1.01$ were identical (periodic images, earlier revision **[run]**) ([example 1](nb-example-deposit)).

(nb-selfforce)=
**Self-force.** With matching CIC deposition and interpolation weights and an antisymmetric discrete periodic force kernel, the instantaneous self-force of a particle cancels apart from floating-point rounding when the force is evaluated at the same particle position that was used for the deposit. The kernel of the project satisfies the assumption: the Poisson solver multiplies $\hat\rho$ by a real function of $\lvert\mathbf k\rvert$ that is even in $\mathbf k$ (zero mode removed), and `Propagator_Class.compute_force_grids_from_potential` differentiates with $-\mathrm i k_j$ per axis with the Nyquist wavenumber of the derivative axis set to zero for an even $N_g$, so the discrete derivative is antisymmetric. The potential-array route of `NBody` takes the real part of the full complex transform, which removes the Nyquist term in the same way (for a real $\Phi$ its coefficient is real and $-\mathrm ik\hat\Phi_{N/2}$ is imaginary). Measured with the Poisson solver of the simulation ([example 5](nb-example-selfforce), **[run]**): for one particle of $10^9$ Msun at an off-node position the acceleration from its own density was $2.5\times10^{-10}$ kpc/Gyr², for a pair at distance 0.4 kpc the acceleration of each is $2.6\times10^{3}$ kpc/Gyr² and $\lvert\mathbf a_1+\mathbf a_2\rvert=2.6\times10^{-10}$ (ratio $10^{-13}$, the rounding of the FFTs). This is a statement about one instant. During a `drift` window the force grid is **frozen** while the particle moves: a particle then feels the field of its own mass deposited at the start of the window, evaluated at its displaced position, and the self-force does not stay zero (it is not measured here).

(nb-drift)=
## One `drift` call

`drift(dt, potential_grid, first_step=False, last_step=False)` advances the particles from $t$ to $t+\Delta t$ ($\Delta t=$ `dt`, a Python scalar or a 0-dimensional CuPy array, positive or negative) in a force that the caller computed from the grid; the force grids are not recomputed inside. The sequence:

1. `dt` is converted to a Python float; a non-finite `dt` raises `ValueError`. The window is $\lvert\Delta t\rvert$. The density cache is invalidated.
2. The force argument is validated ([shapes](nb-force)). This happens also for $\Delta t=0$ and for an empty component.
3. For $\Delta t=0$, or a component with no particles (`positions` has no rows, e.g. after all particles were removed by sinks), the call returns here: no force evaluation, no change of the arrays **[run]**, **[test: `test_particle_nbody_baryons.py`]**.
4. $v_\mathrm{max}=\max_p\lvert\mathbf v_p\rvert$; if it is not finite, `FloatingPointError`; otherwise $v_\mathrm{max}\to\max(v_\mathrm{max},10^{-10})$ and
$$
\Delta t_v=0.25\,\frac{\min_d\Delta x_d}{v_\mathrm{max}}.
$$
5. The force at the current positions gives $a_\mathrm{max}=\max_p\lvert\mathbf a_p\rvert$; if it is not finite, `FloatingPointError` (non-finite positions end here too, since they give non-finite forces **[run]**); if $a_\mathrm{max}<10^{-15}$ the acceleration does not limit the step, $\Delta t_a=\lvert\Delta t\rvert$; otherwise
$$
\Delta t_a=0.2\sqrt{\frac{\min_d\Delta x_d}{a_\mathrm{max}}}.
$$
6. The number of substeps and the signed substep,
$$
n=\operatorname{clip}\!\left[\max\!\left(\Big\lceil\frac{\lvert\Delta t\rvert}{\Delta t_v}\Big\rceil,\Big\lceil\frac{\lvert\Delta t\rvert}{\Delta t_a}\Big\rceil\right),1,50\right],\qquad \Delta t_s=\frac{\Delta t}{n}.
$$
   When the criteria ask for more than 50 substeps the limit stays at 50 and a `RuntimeWarning` is issued: the first time and then at every 100th occurrence for the object (the count is kept in `_substep_cap_hits`; Python's warning filter may suppress repeated identical messages in addition) **[run]**, **[test: `test_particle_nbody_baryons.py`]**. The particles then move with a coarser step than the criteria ask for.
7. Opening half drift: $\mathbf x\mathrel{+}=\mathbf v\,\Delta t_s/2$, wrap.
8. For $i=0,\dots,n-1$: force at the current positions, $\mathbf v\mathrel{+}=\mathbf F\,\Delta t_s$, then $\mathbf x\mathrel{+}=\mathbf v\,\Delta t_s$ (the last substep $\Delta t_s/2$), wrap.

The result is the sequence $D(\Delta t_s/2)\,K\,D\,K\,D\cdots K\,D(\Delta t_s/2)$: the drifts between two kicks are full substeps, the total drift and the total kick are both $\Delta t$ (drift–kick–drift leapfrog with $n$ substeps), and positions and velocities are both at $t+\Delta t$ at the end. A call needs $n+1$ force evaluations (the first one for the criteria): 2 for $n=1$, 10 for $n=9$, 51 for the capped case **[run]**. The two scalar reductions $v_\mathrm{max}$ and $a_\mathrm{max}$ are converted with `float(...)`, a device-to-host transfer each; the square root of $\Delta t_a$ is taken with NumPy on a host scalar, so there is no third transfer, and `float(dt)` is a transfer only if `dt` is a CuPy array **[unverified]** (counted from the code, not instrumented). `first_step` and `last_step` are accepted and not used: the result with both set is bitwise identical to the result without them (earlier revision **[run]**). The wrap is $x\to x_\mathrm{low}+\big((x-x_\mathrm{low})\bmod L\big)$ after every drift piece, so `positions` stay inside the box after a call.

The criteria are evaluated once per window, from the velocities and accelerations at the start; they bound the displacement $v\,\Delta t_s\le0.25\,\mathrm dx$ and the acceleration step only for those values. If a particle accelerates strongly during the window, or the cap of 50 is reached, the displacement per substep can exceed the bound; values that turn non-finite inside the window are detected only at the start of the next call. For $n=1$ the criteria do not act at all.

**Order in $\Delta t$.** With one substep per window the position error against an accurate integration in the same interpolated field falls as $h^2$ (order 2.00 at every halving, [example 2](nb-example-oscillator)); with the substep criteria active the number of substeps changes with $\Delta t$ and the error does not follow a power of $h$ ([example 2](nb-example-oscillator)).

**Negative `dt`.** The substep count is computed from $\lvert\Delta t\rvert$ and the integration keeps the sign: for the same state a window $+\Delta t$ and a window $-\Delta t$ use the same $n$ (10 force evaluations each for $\lvert\Delta t\rvert=0.2$ at $x=0.3$ in the field of example 2 **[run]**, **[test: `test_particle_nbody_baryons.py`]**). Because $n$ depends on the state at the start of each window and the backward window starts from the final state, the method is not exactly time reversible in general; in the oscillator of example 2 two windows of $h=T/20$ followed by two of $-h$ returned the particle to $x_0$ to $10^{-15}$ (relative) **[run]**, which is a statement about that case. The fix removes the asymmetry between the signs of $\Delta t$; it does not establish time reversibility or a higher order of convergence.

**Non-finite and invalid input.** Non-finite `dt`, velocities or accelerations (hence also positions) at the start of a window raise (`ValueError`, `FloatingPointError`) before any array is changed **[run]**; force grids of a wrong number or shape raise `ValueError`. Nothing checks the values inside the window.

(nb-kdk)=
## `integrate_leapfrog`

`integrate_leapfrog(force_computer, dt)` is a kick–drift–kick step: (1) `invalidate_density_cache()`; (2) `forces = force_computer()`, $\mathbf v\mathrel{+}=\mathbf F\,\Delta t/2$; (3) $\mathbf x\mathrel{+}=\mathbf v\,\Delta t$ and the periodic wrap of all three axes; (4) `invalidate_density_cache()` again, so that a force callback that deposits the density sees the moved particles; (5) `forces = force_computer()`, $\mathbf v\mathrel{+}=\mathbf F\,\Delta t/2$. The callback is responsible for returning the force of the current positions as an `(N, 3)` array; the method does not validate `dt` or the callback result, has no substeps and no time-step criteria. It is **not** the production integrator: `Evolution_Class` and the sinks call `drift` (DKD), and a search of `resources`, `tests`, `examples` and the root scripts finds `integrate_leapfrog` only in its own definition and in the regression test (other folders were not searched). The second density seen by the callback is that of the drifted positions **[test: `test_particle_nbody_baryons.py`]**.

(nb-evolution-calls)=
## How `Evolution_Class` calls `drift`

The force is built by `Evolution_Class` and passed as a tuple of three grids; the density that sources it is $\sum_i\lvert\psi_i\rvert^2$ plus the deposited density of all non-sink components, recomputed at each stage ([Time evolution](ev-order2)).

**Order 2.** Once per step, after the ψ kick and before the ψ drift: `drift(dt=h, potential_grid=forces_total, first_step=is_first, last_step=is_last)` (the arguments are ignored). The force is that of the density at the start of the step and is frozen over the whole window; the particles move by a complete step of the integrator above. With `sim.baryon_time_centered_force = True` (the default; `False` gives the frozen force) the force is replaced by the mean of the start force and a predicted end force: the particles take a trial `drift` with the start force, the ψ density is advanced (the real ψ drift), the gravity fields are rebuilt, the particles' `positions` and `velocities` are restored from copies, `invalidate_density_cache()` is called, and the real `drift` receives the mean ([time-centred force](ev-time-centred)). The orbit of a test particle in a time-varying source then converges as $h^2$ instead of $h$ **[test: `test_particle_time_centered_force.py`]** (historical result of the previous revision, see [Tests](nb-tests)).

**Orders 4 and 6.** At every kick stage of the ψ composition the particles receive `drift(dt=h*c, potential_grid=forces_total)`, a full integrator call of length $h\,c$ with $c$ the kick coefficient of that stage, while ψ drifts between the stages with different coefficients ([orders 4 and 6](ev-order46)). The coefficients are computed in `Evolution_Class._calculate_coefficients_and_propagators`: order 4 has five kick stages $c=0.5227,\,-0.2992,\,0.5529,\,-0.2992,\,0.5227$ (the sequence $v_2,v_1,v_0,v_1,v_2$ of the code), order 6 has seven stages with $c=0.7845,\,0.2356,\,-1.1777,\,1.3152,\,-1.1777,\,0.2356,\,0.7845$; each set sums to 1. Negative $c$ gives a negative `dt` (two of five and two of seven stages); such a window uses the same substep rule as a positive one. A composition of full DKD calls with these weights is not shown to have a higher order for the particles: the higher order of the ψ evolution is not shown to carry over to the particles, whose force is frozen within every call. The accuracy of the particles in these orders is not claimed (see [Simulation: order of evolution](sim-constructor)); these orders were not run for this page **[unverified]**.

(nb-conservation)=
## Conservation

| Quantity | Result |
|---|---|
| mass on the grid | exact in the CIC weights (they sum to 1), equal to $N m_\mathrm{particle}$ up to rounding; relative error 0 in the run of example 1 **[run]** |
| first moment (centre of mass) of the deposited density | equals that of the particles to $10^{-17}$ for particles away from the boundary **[run]** |
| energy of a particle in a static field | in the exact dynamics a particle in a static conservative field conserves $\tfrac12v^2+\Phi$ (its momentum changes); the fixed-step DKD leapfrog is second order and has a bounded energy error in a smooth conservative force: in the oscillator of [example 2](nb-example-oscillator) the largest relative change of $\tfrac12v^2+\Phi$ over one period is $2.5\times10^{-2},\,6.2\times10^{-3},\,1.5\times10^{-3},\,3.9\times10^{-4}$ for $h=T/20,\dots,T/160$ with one substep per window **[run]** |
| momentum of two self-gravitating particles | not conserved: $\lvert\mathbf v_1+\mathbf v_2\rvert/\lvert\mathbf v_1\rvert=0.131,\,0.069,\,0.036$ after $T=0.04$ Gyr for windows $h=2,1,0.5\times10^{-3}$ Gyr (two particles of $10^{6}$ Msun, force rebuilt from the deposited density before every window, $\lvert\mathbf v_1\rvert\approx0.07$ to $0.09$ kpc/Gyr); first order in $h$ **[run]** |
| angular momentum | not measured **[unverified]** |

The force acts on a particle from the grid, so a particle in an external field does not conserve its own momentum; the energy of the whole system is booked by `Diagnostics` ([Energy diagnostics](ev-energy-diagnostics)). The oscillator of example 2 is one-dimensional on a grid axis, where the interpolated force is the derivative of its own antiderivative, so the energy of the interpolated field is well defined. In three dimensions the componentwise interpolation of a gradient grid does not in general commute with the gradient,
$$
\mathcal I[-\nabla\Phi]\neq-\nabla\,\mathcal I[\Phi],
$$
so the interpolated force is in general not the gradient of an interpolated scalar potential: exact energy conservation, and symplecticity of the map, are not claimed for an arbitrary interpolated field or for three-dimensional trajectories. The symmetric DKD structure is that of a fixed-step leapfrog; with the substeps chosen from the state at the start of each window the map is state dependent and is not a fixed symplectic integrator. The momentum row measures the integrator, the interpolation and the frozen force of the window together, in the periodic box with the Poisson solver of the simulation; the share of the frozen force was not separated.

(nb-limitations)=
## Limitations

- **Frozen force.** Within a window the force is that of the start of the window: momentum is not conserved for self-gravitating particles (first order in $h$, above), and a particle feels the field of its own mass deposited at the start of the window at its displaced position ([self-force](nb-selfforce)). The time-centred force reduces the lag for a time-varying source; it is tested for one test particle in a breathing soliton only.
- **Self-gravitating populations.** The tests use test particles (1 Msun) or a pair; the dynamics of a population of many massive particles that dominate the potential, with ψ, was not validated.
- **Higher orders.** The coupled evolution of particles in orders 4 and 6 was not validated and is not claimed to be of higher order.
- **State-dependent substepping.** The substep count depends on the particle state at the start of a window and is capped at 50; the map is therefore not a fixed-step symplectic or exactly time-reversible integrator.
- **Initial conditions.** The profiles do not solve for equilibrium: the velocities are prescriptions (bulk velocity, noise, circulation law, flat rotation) that do not use the potential.
- **Extended profiles in a periodic box.** An untruncated Hernquist sphere or a disk extends beyond the box; the wrapped images overlap and the periodic Poisson solver sees the sum.
- **Interpolation.** Linear interpolation of the force grid is C0 and its error scales with $(k\,\mathrm dx)^2$ for a mode of wavenumber $k$; structure on the scale of a few nodes is represented poorly.
- **Deposit.** Atomic additions make the deposited density reproducible to rounding only.
