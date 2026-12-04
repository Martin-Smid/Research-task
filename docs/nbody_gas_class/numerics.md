(gas-numerics)=
# Numerical scheme

**Verified against:** branch `working_with_chat`, 2026-11-27, commit `12d53aa`; `NBodyGas.py` is identical to that commit. Status markers: **[run]** confirmed by a short run on the RTX 3070 notebook (conditions stated at each result), **[test: `name`]** covered by the named test, **[unverified]** only read in the code.

This page describes what `NBodyGas.drift` computes. The class is on [Gas](gas-class), the checked results on [Performance and validation](performance_and_validation.md).

(gas-equations)=
## Equations

The gas obeys the Euler equations with a gravitational acceleration $\mathbf g=-\nabla\Phi$ ($\Phi$ of all components, from the Poisson solver, see [Poisson solver and forces](prop-forces)):

$$
\partial_t\rho+\nabla\!\cdot(\rho\mathbf v)=0,\qquad
\partial_t(\rho\mathbf v)+\nabla\!\cdot(\rho\mathbf v\otimes\mathbf v+P\,\mathsf I)=\rho\,\mathbf g,\qquad
\partial_t E+\nabla\!\cdot\big((E+P)\mathbf v\big)=\rho\,\mathbf v\!\cdot\!\mathbf g-\Lambda,
$$

with $E=\rho e+\tfrac12\rho\lvert\mathbf v\rvert^2$, $P=(\gamma-1)\rho e$ and $\Lambda$ the optional cooling ([below](gas-cooling)). The domain is the periodic box of the simulation; the boundary condition is periodic (`cp.roll`) and cannot be changed.

(gas-drift)=
## One `drift` call

`Evolution_Class._evolve_order_2` calls `gas.drift(dt=h, potential_grid=forces_total, first_step=..., last_step=...)` once per step, after `_set_gas_potential(phi_total, total_density, phi_sink)` has set `gas.phi_total` (the potential $\Phi_n$ on the grid, with the sink and the static potential) and `gas.potential_update` (a function $\delta\rho\mapsto(\mathbf g_{n+1},\Phi_{n+1})$ that solves Poisson for `total_density + δρ`). Gas always receives `forces_total`, also with `baryon_time_centered_force` ([Time-centred force](ev-time-centred)). Orders 4 and 6 are refused for gas before the loop ([Orders 4 and 6](ev-order46)): their kicks pass negative and partial `dt`, and `drift` raises `ValueError` for a negative or non-finite `dt`.

`drift(dt, potential_grid, first_step=False, last_step=False)`:

1. `dt` must be finite and not negative (`ValueError` otherwise); `dt = 0` returns at once.
2. `_get_acceleration_grids(potential_grid)` gives $(a_x,a_y,a_z)$. A tuple or list is taken as the force grids (converted to `float64`; missing entries are zero arrays; Evolution passes a 3-tuple). An array is taken as a potential and differentiated by centred differences, $a_d=-(\Phi_{i+1}-\Phi_{i-1})/(2\,\mathrm dx_d)$, periodically, for the first three axes.
3. If both `potential_update` and `phi_total` are set (always in a run by `Evolution_Class`), the step is **kick – hydro – kick with a refreshed potential**:
   1. half kick over $\mathrm dt/2$ with $\mathbf g_n$ (`_gravity_kick`);
   2. hydro over the whole window in CFL substeps; each substep is `_hydro_step`, then `_apply_cooling`; the interface gravity work of the substeps is summed (`_face_work`);
   3. $\delta\rho=\rho-\rho_\mathrm{old}$; `potential_update(δρ)` gives $\mathbf g_{n+1}$ and $\Phi_{n+1}$;
   4. half kick over $\mathrm dt/2$ with $\mathbf g_{n+1}$;
   5. energy correction $E\mathrel{+}=W_\mathrm{face}-\tfrac12\,\delta\rho\,(\Phi_{n+1}-\Phi_n)-W_\mathrm{kick}$ through `_add_gravity_energy_correction` ([below](gas-gravity)).
4. Otherwise (a stand-alone call, as in the Sod tube) each CFL substep does a Strang sequence with the same force: half kick, hydro, cooling, half kick; if `_face_work` exists (when `phi_total` is set) the correction $W_\mathrm{face}-W_\mathrm{kick}$ is added.

The gravity coupling has a symmetric kick – hydro – kick form with a refreshed potential; the scheme as a whole is first order in time (the hydro update is one Euler stage per sweep and the sweeps are Lie-split, [below](gas-sweeps)), and a second order of the coupling alone has not been measured by a convergence test **[unverified]**. Without active floors, the interface work balances the change of the gravitational energy $W$: $(\Delta E_\mathrm{gas}+\Delta W)/\lvert W_\mathrm{gravity}\rvert=-1.2\times10^{-4}$ with the interface work against $+0.165$ with the cell-centred work (one disk drift, N = 32), and $+4\times10^{-15}$ against $-2.9\times10^{-2}$ for a window 200 times longer when the potential is refreshed **[test: `test_gas_gravity_work_conservation`]** (run for this page: same numbers). `first_step` and `last_step` do not change anything.

(gas-substeps)=
## CFL substeps

`_compute_cfl_timestep` returns
$$
\Delta t_\mathrm{CFL}=\mathrm{cfl}\,\frac{\min_d \mathrm dx_d}{\max(v_\mathrm{max},10^{-12})+c_{s,\max}},\qquad v_\mathrm{max}=\max\lvert\mathbf v\rvert\ (\text{Euclidean norm}),\quad c_{s,\max}=\max\sqrt{\gamma P/\max(\rho,\rho_\mathrm{floor})},
$$
from the current state (two reductions with a transfer to the host). `_substeps(dt_window)` re-evaluates it before **every** substep: with `remaining` time left it takes $n=\max(1,\lceil \text{remaining}/\Delta t_\mathrm{CFL}\rceil)$ and one substep of `remaining / n`, so a flow that accelerates inside the window is followed **[test: `test_gas_adaptive_substeps`]**. If the substeps used so far plus $n$ exceed `max_substeps` the call raises `FloatingPointError` ("CFL requires … substeps but max_substeps=…"); a non-finite $\Delta t_\mathrm{CFL}$ (NaN or inf in the state) raises `FloatingPointError` **[test: `test_gas_adaptive_substeps`]**. The count is per `drift` call, so it limits $h/\Delta t_\mathrm{CFL}$ of the step. $\Delta t_\mathrm{CFL}$ is built from cell-centred values; the interface states of the Rusanov flux and the state after each sweep of a multi-dimensional step are not checked against it again, so the Courant number of the faces is not guaranteed to stay below `cfl`.

(gas-sweeps)=
## Hydro step and sweeps

`_hydro_step_nd(dt)` builds $(\rho,\ m_i=\rho v_i,\ E)$ and applies one directional sweep for each axis in the fixed order $0,1,\dots,\mathrm{dim}-1$ (Lie splitting: **each sweep advances the full `dt`**, the sweep order does not alternate; the test checks the order of the axes and the full `dt` of every sweep **[test: `test_gas_multidim_timestep`]**). After every sweep `_reset_emptied_cells` is applied. At the end $\rho\ge\rho_\mathrm{floor}$, $\mathbf v=\mathbf m/\rho$, the named components are re-synchronised and the energy floor is applied ([floors](gas-floors)).

`_sweep_axis` (one axis, the axis is moved to the front, periodic neighbours by `cp.roll`):

1. **Slopes.** For every primitive variable $U\in\{\rho,v_i,P\}$ separately ($v_i=m_i/\max(\rho,\rho_\mathrm{floor})$, $P$ from the cell state with the floor): $s_i=\mathrm{minmod}(U_i-U_{i-1},\,U_{i+1}-U_i)$ with $\mathrm{minmod}(a,b)=\tfrac12(\operatorname{sgn}a+\operatorname{sgn}b)\min(\lvert a\rvert,\lvert b\rvert)$.
2. **Interface states** at $i+\tfrac12$: $U^L=U_i+\tfrac12 s_i$, $U^R=U_{i+1}-\tfrac12 s_{i+1}$ (piecewise-linear MUSCL on the primitive variables; reconstructing $E$ and $m$ with independent limiters made the face pressure a difference of large numbers, negative for cold supersonic flow).
3. **Near-vacuum fallback.** Where the face velocity $\lvert v^{L,R}_\mathrm{axis}\rvert$ exceeds $10\max(s_i,s_{i+1})$ with $s=\lvert v\rvert+c_s$ of the two adjacent cells, that face takes the cell-centred (first-order) states of both components **[test: `test_gas_vacuum_hole_between_flows`]**.
4. $\rho^{L,R}\ge\rho_\mathrm{floor}$ and $P^{L,R}\ge(\gamma-1)\rho^{L,R}e_\mathrm{floor}$ ([floors](gas-floors)); the face momenta and energy follow as $m=\rho v$, $E=P/(\gamma-1)+\tfrac12\rho\lvert v\rvert^2$.
5. **Flux** (Rusanov, local Lax–Friedrichs), with the sweep direction $k$:
$$
\mathbf F=\tfrac12(\mathbf F^L+\mathbf F^R)-\tfrac12\,s_{\max}(\mathbf U^R-\mathbf U^L),\qquad s_{\max}=\max\big(\lvert v_k^L\rvert+c^L,\ \lvert v_k^R\rvert+c^R\big),
$$
$\mathbf F^{L,R}=\big(m_k,\ m_i v_k+P\,\delta_{ik},\ (E+P)v_k\big)^{L,R}$.
6. **Update** (one forward-Euler stage): $U_i\leftarrow U_i-\dfrac{\mathrm dt}{\mathrm dx_k}\big(F_{i+1/2}-F_{i-1/2}\big)$.
7. If `phi_total` is set, the interface gravity work $-\tfrac12\frac{\mathrm dt}{\mathrm dx_k}\big(\Delta_i+\Delta_{i-1}\big)$ with $\Delta_i=F^\rho_{i+1/2}(\Phi_{i+1}-\Phi_i)$ is added to `_face_work` (shared equally by the two cells of an interface; summed over the cells it equals $-\mathrm d W$ exactly for the density change of the fluxes; the density change by `_reset_emptied_cells` and by the floors is not in `_face_work` but is in $\delta\rho$ of the correction, so the balance is exact only where no floor acts, [gravity](gas-gravity)).

Mass, momentum and total energy are conserved by the flux form to rounding when no floor and no gravity act: Sod tube (N = 100, 200, 400): relative change of mass $\le2.2\times10^{-16}$, of total energy $0$, total momentum $\le7\times10^{-18}$ in absolute value (the net momentum is zero by symmetry); a 2D (N = 48) and a 3D (N = 24) pulse with an antisymmetric velocity field: relative change of mass $\le2.2\times10^{-16}$, of energy $0$, absolute change of the total momentum $\le3.1\times10^{-20}$ **[run]** ([example](gas-example)). The scheme is second order in space for smooth data and first order in time (one Euler stage per sweep, no Runge–Kutta); for a smooth acoustic wave the amplitude is amplified in proportion to `cfl` (N = 64, half a period: $+0.2\,\%$, $+1.0\,\%$, $+2.5\,\%$, $+5.5\,\%$, $+9.2\,\%$ for `cfl` = 0.05, 0.1, 0.2, 0.4, 0.8) while the phase is correct to $7\times10^{-5}$ **[run]**.

(gas-gravity)=
## Gravity coupling

`_gravity_kick(ax, ay, az, dt)` changes $v_i\mathrel{+}=a_i\,\mathrm dt$ for the first $\min(\mathrm{dim},3)$ axes and adds the exact change of the kinetic energy to $E$, $\Delta E=\rho\,(v_i\,\delta v_i+\tfrac12\delta v_i^2)$, so that the internal energy is unchanged by a kick **[test: `test_gas_gravity_energy`]**. It returns the work added. Gravity acts on at most three axes; a longer force tuple is not used.

The cell-centred work $\rho\,\mathbf v\!\cdot\!\mathbf g$ of the kicks does not balance the change of $W$ of the mass flux. Where `phi_total` is set, the correction above replaces it: $W_\mathrm{face}$ is the interface work of step 7, and $-\tfrac12\delta\rho\,(\Phi_{n+1}-\Phi_n)$ completes the trapezoid rule for $\int\tfrac12(\Phi_n+\Phi_{n+1})\,\mathrm d\rho$. `_add_gravity_energy_correction(correction)` adds it to $E$ but not below the floor: $E\mathrel{+}=\max(\text{correction},\ \rho e_\mathrm{floor}-\rho e)$ cell by cell, and $\sum(\text{applied}-\text{correction})\,\mathrm dV$ is added to `E_guard_injected`. For cold gas falling in a steep potential the internal energy stays above its floor (no cell below it in the test disk, worst $(E-K-\text{floor})/\rho=-2.7\times10^{-13}$) **[test: `test_gas_internal_energy_positive`]**.

(gas-floors)=
## Floors and guards

Every floor changes the state only where it is active; none prints a message.

| Floor | Where it acts | Effect |
|---|---|---|
| `rho_floor` | CFL step, interface states, pressure | densities in the denominators are replaced by $\max(\rho,\rho_\mathrm{floor})$ |
| `rho_floor` | `_reset_emptied_cells`, after every sweep | a cell with $\rho<\rho_\mathrm{floor}$ gets $\rho=\rho_\mathrm{floor}$, zero momentum and $E=\rho_\mathrm{floor}\,e_\mathrm{floor}$; a cell emptied by the update does not keep its momentum **[test: `test_gas_vacuum_cell_velocity`]**. Clamping a negative or tiny density up to the floor adds mass |
| `rho_floor` | end of `_hydro_step_nd`, sink accretion | $\rho\ge\rho_\mathrm{floor}$ |
| `e_floor` | pressure, `internal_energy()`, cooling, end of `_hydro_step_nd` | specific internal energy $\ge e_\mathrm{floor}$; the end-of-step floor rewrites $E=\tfrac12\rho v^2+\max(E-\tfrac12\rho v^2,\rho e_\mathrm{floor})$ |
| `e_floor` | `_add_gravity_energy_correction` | guard described above, summed in `E_guard_injected` |

`E_guard_injected` is the energy that differs from exact conservation because of the guard; it is in no output file. The internal energy of cold gas in a gravitational potential that the grid does not resolve is not a reliable quantity (the sum $E-K$ absorbs the difference between the face and the cell work); in the collapse of the [example](gas-example) the guard injected $1.5\times10^{15}$ (N = 32) and $2.0\times10^{15}$ (N = 64) Msun kpc²/Gyr² by the end, to be compared with $GM^2/R=9.0\times10^{15}$ of the sphere **[run]**. Use the dynamical quantities (density, velocity, momentum) for such flows.

(gas-cooling)=
## Cooling

If `tcool` is not `None`, `_apply_cooling(dt)` runs after every hydro substep: $e\leftarrow\max(e,e_\mathrm{floor})\,e^{-\mathrm dt/t_\mathrm{cool}}$ cell by cell with the kinetic energy unchanged, and $\sum(e-e_\mathrm{new})\rho\,\mathrm dV$ is added to `E_radiated`. The cooling time is one constant for every cell and does not depend on density or temperature. Ten drifts of 0.01 with `tcool` = 0.1 gave $U/U_0=0.367879441$ against $e^{-1}=0.367879441$ and $E_\mathrm{radiated}+U=U_0$ to $10^{-16}$ **[run]**. `tcool` must be `None` or positive (`ValueError` in the constructor). The floor is applied to the energy before the cooling factor, not after it: a cell can end a cooling substep below $e_\mathrm{floor}$, and the end-of-step floor of the next hydro step raises it again without adding to `E_radiated` or `E_guard_injected`.

(gas-precision)=
## Precision and cost per call

All gas arrays and the floating-point temporaries are `float64` (the masks of the floors are boolean); inputs of other dtypes are converted. The cost is on [Performance and validation](performance_and_validation.md).
