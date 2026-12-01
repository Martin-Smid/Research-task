(nb-class)=
# Particles (NBody, Baryons)

{py:class}`NBody <resources.Classes.Nbody_classes.NBody.NBody>` (`resources/Classes/Nbody_classes/NBody.py`) is the base of the particle components: it stores positions and velocities of $N$ equal-mass particles on the GPU (CuPy `float64`), deposits them on the simulation grid, interpolates a force from the grid to the particles and advances them in time. {py:class}`Baryons <resources.Classes.Nbody_classes.Baryonic_N_body.Baryons>` (`resources/Classes/Nbody_classes/Baryonic_N_body.py`) is the particle component the user creates: it adds the initial profiles (Hernquist sphere, uniform, clumps, ring, disk, file) to the `NBody` mechanics. The particles form a collisionless particle-mesh component coupled gravitationally to the ULDM field and to the other simulated matter components: their mass is deposited on the grid and contributes to the gravitational potential, and each particle is accelerated by the grid force interpolated to its position. The method is particle-mesh, not a direct pairwise N-body solver: there is no particle–particle force below the grid scale. A particle is a test particle only when its mass is negligible against the other sources (the tests use $1$ Msun). The ULDM solver is the core of the code; the particles are a supporting component.

**Verified against:** branch `working_with_chat`, 2026-11-30, base commit `d613b14` **plus uncommitted changes** in `NBody.py`, `Baryonic_N_body.py` (and `tests/run_all.py`), and the new untracked test `tests/particle/test_particle_nbody_baryons.py`. The text describes the working tree; it is not verified against an identical committed version. `checkpointing.py`, `Evolution_Class.py`, `Simulation_Class.py` and `Sink_N_Body.py` are identical to `d613b14`. Status markers: **[run]** confirmed by a short run on the RTX 3070 notebook (conditions stated at each result), **[test: `name`]** covered by the named test, **[unverified]** only read in the code.

| Page | Content |
|---|---|
| this page | creation and ownership, constructor, initial profiles, state variables, cache, reproducibility, public methods, rotation curve, checkpoint and outputs, relation to sinks and gas |
| [Numerical scheme](numerics.md) | the grid convention, `deposit_to_grid`, the force interpolation, one `drift` call, the KDK method, how `Evolution_Class` calls it, conservation, limitations |
| [Performance and validation](performance_and_validation.md) | cost, four checked examples, tests, what is not verified |

See also: [Simulation](sim-add-baryons) (`add_baryons`, [legacy `baryonic_model`](sim-baryonic-model)), [Time evolution](ev-class) (who calls the particles, [one step](ev-order2), [time-centred force](ev-time-centred), [orders 4 and 6](ev-order46), [trajectory of one particle](ev-trajectory)), [Poisson solver and forces](prop-forces) (the force grids the particles receive), [Diagnostics](diag-class) (`K_baryons`, [rotation curves](diag-rotation)), [Rotation curves](../rotation_curves.md), [Gas](gas-class), [Sink formation](../sink_formation.md).

(nb-creation)=
## Creation and ownership

The user creates a `Baryons` object with the simulation as its first argument and registers it with `sim.add_baryons(particles)`; `add_baryons` accepts `Baryons`, `NBodyGas` and `SinkNBody` (any other type raises `TypeError`) and requires that the object was built with the same `Simulation_Class` instance (`ValueError` otherwise), see [Simulation](sim-add-baryons). The simulation keeps the object in the list `sim.baryonic_matter`; the object keeps a reference to the simulation (`particles.simulation`). Several `Baryons` objects can be attached; each is a separate component with its own `m_particle`. The legacy argument `Simulation_Class(baryonic_model="<profile>")` creates one `Baryons(self, N_particles=5000, total_mass=53090, init_profile=<profile>)` (the mass per particle is then 10.618 Msun **[run]**); it was run for all of `hernquist`, `uniform`, `cold_clump`, `ring` (a stationary ring, zero velocities), `spherical_clump` and `disk` **[run]**. `NBody` itself is not created by the user; `SinkNBody` is the other subclass ([below](nb-sinks)).

| User | What it does with the particles |
|---|---|
| `Evolution_Class._compute_total_density` | adds `deposit_to_grid()` of every non-sink component to the density that sources gravity |
| `_evolve_order_2`, `_evolve_order_4`, `_evolve_order_6` | build the force grids from that density and call `drift(dt, potential_grid, first_step, last_step)` ([how](nb-evolution-calls)) |
| `_time_centred_forces` | with `sim.baryon_time_centered_force` saves and restores `positions` and `velocities` around a trial `drift` and calls `invalidate_density_cache()` ([time-centred force](ev-time-centred)) |
| `Evolution_Class.evolve` | with exactly one component that has `N == 1`, logs `positions[0]` ([trajectory](ev-trajectory)); at every save step deposits all components into `baryons_snapshot_…` |
| `Diagnostics._compute_kinetic_energy` | `kinetic_energy()` of every component that has it goes to `K_baryons` ([Diagnostics](diag-kinetic)) |
| `Diagnostics.compute_rotation_curves` | `RotationCurves.baryon_data(component)` for every component that is neither gas nor sink and has `positions` and `m_particle` ([Diagnostics](diag-rotation)) |
| `Scribe`, `checkpointing` | `run_config.json` lists type, name and `N`; the checkpoint stores the arrays ([below](nb-checkpoint)) |
| `SinkNBody`, `Simulation_Class` | sink accretion reads and removes particles; the automatic sink threshold reads `N` and `velocities` ([Sink formation](../sink_formation.md)) |

`Evolution_Class` recognizes a sink by the class name starting with `sink` (and calls `SinkNBody.drift` through `isinstance`), a gas system by the class name `nbodygas`; the other components, `Baryons` among them, get the particle treatment of this page.

(nb-constructor)=
## Constructor

`Baryons(simulation, N_particles, total_mass, init_profile="hernquist", scale_radius=0.5, center=None, velocity=None, momenta=None, radius=None, truncation_radius=None, vel_sigma=0.0, pos_sigma=None, **kwargs)`

| Argument | Type, shape | Unit (default units) | Meaning and checks |
|---|---|---|---|
| `simulation` | `Simulation_Class` | | must have `dim == 3`, a positive integer `N` and `boundaries` of three finite pairs with high > low (`ValueError` otherwise); stored as `particles.simulation` |
| `N_particles` | int | 1 | number of particles $N\ge1$ (a `bool`, a float or a number below 1 raises `ValueError`); the arrays are `(N, 3)` |
| `total_mass` | float | Msun | finite and positive (`ValueError` otherwise); the mass of one particle is `m_particle = total_mass / N_particles` (all particles have the same mass) |
| `init_profile` | str | | one of the profiles [below](nb-profiles); any other string raises `ValueError` |
| `scale_radius` | float | kpc | Hernquist scale radius $a$, default 0.5; used (and checked to be positive) by `hernquist` only |
| `center` | 3 numbers or `None` | kpc | centre of the profile; `None`: the centre of the box, $(x_\mathrm{min}+x_\mathrm{max})/2$ per axis; three finite numbers, otherwise `ValueError` |
| `velocity` | 3 numbers; one number for `ring`; or `None` | kpc/Gyr | bulk velocity (tangential speed for `ring`); `None` is zero; non-finite values or a wrong shape raise `ValueError` |
| `momenta` | 3 numbers or `None` | Msun kpc/Gyr | momentum **per particle**, converted once, here, to `velocity = momenta / m_particle`; together with `velocity` it raises `ValueError`; not accepted for `ring` (`ValueError`) |
| `radius` | float or `None` | kpc | radius of `ring` and `spherical_clump`, scale radius of `disk` (positive, `ValueError` otherwise), truncation radius of `hernquist` when `truncation_radius` is `None` |
| `truncation_radius` | float or `None` | kpc | outer radius of the Hernquist sphere (positive); `None`: no truncation |
| `vel_sigma` | float | kpc/Gyr (km/s for `disk`) | one-sigma dispersion of random velocities, finite and non-negative, default 0; the components it acts on depend on the profile |
| `pos_sigma` | float or `None` | kpc | Gaussian width of the main clump of `cold_clump` (non-negative); `None`: $0.2\,\mathrm dx$ |
| `**kwargs` | | | profile-specific keywords (below); a keyword that no profile reads is accepted without a message **[run]** |

Default `radius` when `None`: `ring` 0.05, `spherical_clump` 0.1, `disk` 0.1 kpc (the profile initializer methods have their own defaults when called directly, see below). Units are those of the simulation ([Units](sim-units)): by default kpc, Gyr, Msun, so positions in kpc, velocities in kpc/Gyr ($1\ \mathrm{km/s}=1.0227\ \mathrm{kpc/Gyr}$), the density in Msun/kpc³. The constructor needs a 3D simulation (`dim` = 2 raises `ValueError`). The checks listed are the only ones; nothing checks the spelling of a keyword in `**kwargs` (`frac_man=0.5` was accepted **[run]**) or that a profile-specific argument such as `scale_radius` is meaningful for the chosen profile. **[test: `test_particle_nbody_baryons.py`]**.

A constructed component always has $N\ge1$. A component with $N=0$ (all particles removed by sink accretion) can exist during a run: `drift` returns without work, `deposit_to_grid()` returns a zero grid and `kinetic_energy()` is 0 **[run]**, **[test: `test_particle_nbody_baryons.py`]**.

The random numbers come from the global CuPy generator (`cp.random`); there is no seed argument ([Reproducibility](nb-reproducibility)). `ring` and `from_file` positions are deterministic.

(nb-profiles)=
## Initial profiles

Each profile fills `positions` and `velocities`, invalidates the density cache and does not change `m_particle` (except `from_file`). In all formulas $\mathbf c$ is `center`, $u$ a uniform random number in $[0,1)$ and $\mathbf v_0$ the bulk velocity. The velocity prescriptions are not equilibrium distribution functions: none of the profiles solves for the potential in which the particles will move, so a generated component is in general not in dynamical equilibrium.

| `init_profile` | Positions | Velocities | Keywords |
|---|---|---|---|
| `hernquist` | radius from the inverse cumulative mass, isotropic direction; $\mathbf c$ added; not wrapped into the box | $\mathbf v_0$, plus $\mathcal N(0,\sigma^2)$ per component if `vel_sigma` > 0; a rotation is added only by a direct call of `initialize_hernquist` | none |
| `uniform` | uniform in the box, independent per axis | $\mathbf v_0$ (default 0), plus $\mathcal N(0,\sigma^2)$ per component if `vel_sigma` > 0 | none |
| `cold_clump` | Gaussian of width `pos_sigma` around $\mathbf c$ for the first $N_\mathrm{main}$ particles, wrapped; uniform in the box for the rest | $\mathbf v_0$ plus $\mathcal N(0,\sigma^2)$ per component for **all** particles | `frac_main` (0.9), `as_momenta` (False) |
| `ring` | $N$ points on a circle of radius `radius`, equally spaced in angle; not wrapped | $v\,\hat{\mathbf t}$ with a scalar $v$ (default 0) plus $\mathcal N(0,\sigma^2)$ per component | `plane` (`"xy"`) |
| `spherical_clump` | uniform in a ball of radius `radius`; wrapped | $\mathbf v_0$ plus $\mathcal N(0,\sigma^2)$ in $x$ and $y$ only | none |
| `disk` | radial law $\propto R\,e^{-R/R_d}$, exponential height; $\mathbf c$ added; not wrapped | flat rotation, $\mathbf v_0$ added, vertical dispersion | none |
| `from_file` | read from a binary file, scaled, shifted by $\mathbf c$, wrapped | read from the file and scaled | `file_path`, `apply_center_offset`, `dist_factor`, `vel_factor` |

**`hernquist`.** The Hernquist cumulative mass $M(<r)/M=r^2/(r+a)^2$ is inverted: $r=a\sqrt u/(1-\sqrt u)$. With a truncation radius $r_\mathrm{max}$ the random number is drawn from $[0,\,r_\mathrm{max}^2/(r_\mathrm{max}+a)^2)$, which samples the Hernquist distribution conditioned on $r<r_\mathrm{max}$ (the normalized radial law inside the truncation radius); a final `minimum(r, r_max)` guards the rounding. `total_mass` is the mass of the generated component: with truncation it is the mass of the truncated sphere, not of the full Hernquist profile. The direction is isotropic ($\cos\theta$ and $\varphi$ uniform). Without truncation (the default) the radius is unbounded: for $N=2\times10^5$, $a=0.5$ the largest radius was $8.5\times10^{5}\,a$ and 55.5 % of the particles had $r>1$, the half-width of a box $[-1,1)^3$ (the exact fraction $1-(1/(1+a))^2$ is 55.6 %) **[run]**; the stored coordinates are not wrapped at initialization, they are wrapped into the box when the density is deposited or the force interpolated (without changing `positions`) and by `drift` (which does change them), so the box holds the periodic images of an extended profile. `radius` acts as `truncation_radius` when that is `None`; the default radius of this profile (1.0 in `_get_default_radius`) is not applied, so the default sphere is untruncated. A truncation radius larger than half the box width does not remove the overlap of periodic images.

*Rotation.* The constructor does not pass `angular_momentum` and `rotation_axis` on; they exist in `initialize_hernquist(center, velocity, vel_sigma=0.0, angular_momentum=None, rotation_axis=None)` for a direct call (the profile arguments `scale_radius` and `truncation_radius` are then read from the object). With $\mathbf n$ the unit rotation axis (any non-zero vector, normalized; default $z$) and $\mathbf r_\perp=\mathbf r-(\mathbf r\cdot\mathbf n)\mathbf n$ the position relative to $\mathbf c$ perpendicular to the axis, the added velocity is

$$
\mathbf v_\mathrm{rot}=j\,\frac{\mathbf n\times\mathbf r_\perp}{(\lvert\mathbf r_\perp\rvert+\epsilon)^2},\qquad \epsilon=10^{-10},
$$

so the speed is $j/\lvert\mathbf r_\perp\rvert$: `angular_momentum` $=j$ is the **specific** angular momentum about the axis (length²/time, angular momentum per unit mass) and the rotation is a circulation law, not solid-body rotation. $\epsilon$ only avoids the division by zero (a particle exactly on the axis gets zero velocity); it is not a physical softening, and the speed grows as $1/\lvert\mathbf r_\perp\rvert$ towards the axis: for $j=0.5$ and 1000 particles the nearest particle to the axis ($\lvert\mathbf r_\perp\rvert=0.0026$) had speed 193 **[run]**. The velocity is perpendicular to the axis (largest component along it $6\times10^{-15}$) and $(\mathbf r\times\mathbf v)\cdot\mathbf n$ equals $j$ **[run]**, **[test: `test_particle_nbody_baryons.py`]**. A zero or non-finite axis raises `ValueError` before any array is changed. The rotation is added to the bulk velocity, before the optional Gaussian noise.

**`uniform`.** Positions are uniform in the box; the velocities are $\mathbf v_0$ (zero by default) plus $\mathcal N(0,\sigma^2)$ with $\sigma=$ `vel_sigma` (zero by default: there is no implicit dispersion). With `momenta` the bulk velocity is `momenta / m_particle`. 20 000 particles created with `velocity=(1,0,0)`, `vel_sigma=0.3` had mean velocity $(1.003,0.002,0.004)$ and standard deviations $0.299,0.299,0.300$; the default gave zero velocities **[run]**, **[test: `test_particle_nbody_baryons.py`]**. `center` is not used.

**`cold_clump`.** $N_\mathrm{main}=\max\big(1,\mathrm{round}(\texttt{frac\_main}\cdot N)\big)$ with `frac_main` in $[0,1]$ (outside it `ValueError`): `frac_main = 1` leaves no background particle and `frac_main = 0` still gives one main-clump particle. The main clump is Gaussian with width `pos_sigma` (default $0.2\,\mathrm dx$, $\mathrm dx$ the spacing of the first axis), wrapped; the rest are uniform in the box. All particles get the bulk velocity plus the Gaussian noise. Momentum can be given in two ways: `momenta=p` (the constructor divides by `m_particle`) or `velocity=p` with `as_momenta=True` (the initializer divides by `m_particle`); combining `momenta` with `as_momenta=True` raises `ValueError`, so the conversion happens once **[test: `test_particle_nbody_baryons.py`]**.

(nb-ring)=
**`ring`.** $\theta_i=2\pi i/N$, $\mathbf x_i=\mathbf c+R\,\hat{\mathbf e}(\theta_i)$ with $R=$ `radius`; `plane="xy"`: $\hat{\mathbf e}=(\cos\theta,\sin\theta,0)$, `"xz"`: $(\cos\theta,0,\sin\theta)$, `"yz"`: $(0,\cos\theta,\sin\theta)$; any other value raises `ValueError`. The tangent is $\hat{\mathbf t}=d\hat{\mathbf e}/d\theta$, so $\hat{\mathbf e}\times\hat{\mathbf t}$ is $+\hat{\mathbf z}$ for `xy`, $-\hat{\mathbf y}$ for `xz` and $+\hat{\mathbf x}$ for `yz`: the angular momentum of a positive speed points along these axes **[test: `test_particle_nbody_baryons.py`]** (tangential velocity, radius and plane normal). The positions are deterministic. `velocity` is a **scalar** tangential speed $v$ of every particle (default 0; `None` is 0; a negative number reverses the direction); a tuple or array, and `momenta`, raise `ValueError`, and a non-finite $v$ too. The speed does not make the ring a circular equilibrium orbit: the code does not compute a circular speed (a ring with $v=0$ is a stationary starting configuration). With `vel_sigma` > 0 an isotropic Gaussian $\mathcal N(0,\sigma^2)$ is added to every component, so the velocities are stochastic while the positions stay deterministic: the standard deviation of the velocities of 20 000 particles with $v=0$ was within $0.002$ of $\sigma=0.05$ **[test: `test_particle_nbody_baryons.py`]**.

**`spherical_clump`.** Direction from a normalized Gaussian vector, radius $R\,u^{1/3}$ (uniform in the ball); `truncation_radius` is not used. `vel_sigma` is applied to $x$ and $y$ only, the $z$ noise is zero.

**`disk`.** `radius` is the scale radius $R_d$. The surface density is $\Sigma(R)\propto e^{-R/R_d}$, so the probability density of the cylindrical radius is

$$
p(R)=\frac{R}{R_d^2}\,e^{-R/R_d},\qquad P(<R)=1-e^{-R/R_d}\Big(1+\frac{R}{R_d}\Big),\qquad \langle R\rangle=2R_d,
$$

sampled as a Gamma distribution with shape 2 and scale $R_d$. The height is $z=\pm h\,E$ with $E$ exponential of unit mean and a random sign ($h=0.1$ kpc), $\varphi$ is uniform. The velocity is a flat rotation $v_\varphi=v_c\times1.0227$ with $v_c=200$ km/s, plus the bulk velocity, plus a vertical Gaussian with $\sigma=\texttt{vel\_sigma}\times1.0227$ (`vel_sigma` in km/s). The factor 1.0227 converts km/s to kpc/Gyr and is applied whatever the simulation units are. The spatial profile does not imply dynamical equilibrium: the speed is a fixed number that is not computed from the potential. The constructor passes only `radius` (default 0.1 kpc); `height` (0.1), `circular_velocity` (200) and a default radius of 1.0 belong to a direct call of `initialize_exponential_disk(center, velocity, radius=1.0, height=0.1, circular_velocity=200.0, vel_sigma=0.0)`. The centre is not wrapped: particles beyond the box are wrapped at deposition and by `drift`. For $2\times10^5$ particles and $R_d=0.2$: $\langle R\rangle/R_d=2.0035$ and a Kolmogorov–Smirnov distance to $P(<R)$ of $1.6\times10^{-3}$ (5 % critical value $3.0\times10^{-3}$), $\langle\lvert z\rvert\rangle=0.0998$, mean $v_\varphi=204.54$ **[run]** ([example 4](nb-example-disk)), **[test: `test_particle_nbody_baryons.py`]**.

**`from_file`.** The file is a raw `float64` binary (`numpy.fromfile`) of $1+6n$ numbers: the mass per particle, followed by six blocks of $n$ values in the order $x,y,z,v_x,v_y,v_z$. The first $N$ entries of each block are used. The positions are multiplied by `dist_factor` (positive) and the velocities by `vel_factor` (any finite number), independently; no other unit conversion exists: the numbers are taken as they are, in the units of the simulation (not a cosmological conversion). `m_particle` is **replaced** by the mass in the file, so `total_mass` is not the total mass (7.0 instead of $123/5$ **[run]**). The constructor default of `apply_center_offset` is `True` (`center` is added to the positions: the file coordinates are relative to the centre); the method `initialize_from_file(file_path, center, apply_center_offset=False, dist_factor=1.0, vel_factor=1.0)` called directly has `False`. Finally the positions are wrapped. Exceptions: `FileNotFoundError` if the file does not exist, `ValueError` for a missing `file_path`, a size that is not $1+6n$ (at least $n=1$), a non-positive or non-finite mass, fewer than $N$ particles in the file, non-finite particle data and an invalid factor; the check is done before the object is modified, so a rejected file leaves positions, velocities and `m_particle` unchanged **[test: `test_particle_nbody_baryons.py`]**. With $n>N$ the first $N$ particles are used without a message. Messages are printed. Velocities were 10 times the file values for `vel_factor=10`, `dist_factor=2` **[run]**.

(nb-state)=
## State variables and storage

| Attribute | Shape, type | Content |
|---|---|---|
| `positions` | `(N, 3)` CuPy `float64` | particle coordinates; `drift` wraps them into the box, the initializers wrap only some profiles ([profiles](nb-profiles)) |
| `velocities` | `(N, 3)` CuPy `float64` | particle velocities |
| `N` | int | number of particles (the sink code can reduce it together with the arrays, down to 0) |
| `m_particle` | float | mass of one particle, Msun |
| `name` | str | `"baryons"`; label for rotation curves, `run_config.json` and the checkpoint |
| `simulation` | `Simulation_Class` | the owner |
| `scale_radius`, `truncation_radius` | float, float or `None` | constructor values (`Baryons` only; the truncation radius is `radius` if `truncation_radius` was `None`) |
| `_density_cache`, `_density_cache_valid` | CuPy array or `None`, bool | the last deposited density and whether it may be reused ([below](nb-cache)) |

The arrays are created by the constructor and not shared with the arguments (the constructor takes numbers and tuples only). `positions` and `velocities` are plain attributes: a user may assign new arrays (as `examples/dwarf_sandbox.py` does after construction) and must then call `invalidate_density_cache()`. Assigned arrays are used as they are, without copy, shape or dtype check: after `drift` an array of `float32` stayed `float32` while `deposit_to_grid` returned `float64` **[run]**.

**Memory.** The persistent state is two `float64` arrays of $3N$ numbers, $48N$ bytes, plus the Python object and, while its reference is retained, the cached density of $8N_g^3$ bytes (one `float64` grid). Everything else is temporary and freed by the CuPy memory pool when the call ends: a deposit that misses the cache allocates the grid and a number of particle-sized arrays (wrapped coordinates, grid-unit coordinates, indices, weights, contributions); the force interpolation allocates particle-sized temporaries and the `(N, 3)` result and gathers eight corner values for each of the three components; the potential-array route additionally allocates grid-sized complex FFT arrays. The sizes scale with $N$ (particles) and $N_g^3$ (grid) separately; they were not measured.

(nb-cache)=
## Density cache

`deposit_to_grid` returns the cached density until `invalidate_density_cache()` is called. The cache is owned by the particle object and is returned itself, not as a defensive copy: an in-place change of the returned array changes the cache, and the same object is returned on every call while the cache is valid. The cache is invalidated by `drift` (at its start), by `integrate_leapfrog` (at its start and again after the drift, before the second force evaluation) and by every `initialize_*` method including a re-initialization of an existing object; sink accretion calls it for the component it removed particles from. Changing `positions`, `m_particle` or `N` by hand, or replacing the arrays, does not invalidate it: after moving the particles a second call returned the old array, and after `invalidate_density_cache()` a new array that is again the cache object **[run]**, **[test: `test_particle_nbody_baryons.py`]**. `deposit_to_grid` and the force interpolation wrap the coordinates internally and do not modify the stored `positions`.

(nb-reproducibility)=
## Reproducibility and compatibility

- **Statistical.** The sampled distributions follow the formulas above up to sampling noise (checked for Hernquist radii and the disk radius, [examples 3 and 4](nb-example-hernquist)).
- **Fixed seed.** After `cp.random.seed(s)` the same constructor call of the same implementation gives bitwise identical positions and velocities **[run]**. The streams of neighbouring seeds are not independent in the CuPy generator: the first gamma draws after `cp.random.seed(1)` and `cp.random.seed(2)` were the same numbers shifted by one position **[run]**, so use well-separated seeds for independent realizations. The sequence of random draws belongs to the implementation: a change of the order or of the kind of draws changes the particles generated by an old seed. The profiles `hernquist`, `uniform` and `disk` changed in this way in the present revision (no initial Gaussian velocity array, no implicit dispersion, a Gamma draw for the disk radius), so seeds do not reproduce the initial states of earlier revisions; the velocities of `uniform` and of `from_file` also differ in value (no implicit dispersion of 0.1, scaling by `vel_factor`).
- **CIC deposition.** `deposit_to_grid` is reproducible to rounding, not bit for bit: the eight `scatter_add` calls use atomic additions in an order that the GPU decides (identical arrays for 1 to 10 particles in repeated deposits, differences up to $3\times10^{-16}$ relative for $10^5$ particles **[run]**, [example 1](nb-example-deposit)). Anything computed from the density inherits this.
- **Checkpoint.** The checkpoint stores `positions` and `velocities` and the five metadata values; a restored component is bitwise equal to the stored one **[run]** ([below](nb-checkpoint)). An existing checkpoint is unaffected by the change of the initializers, since the initial conditions are stored as arrays; `checkpointing.py` is unchanged and so is the checkpoint format.
- **Drift of a positive window.** For a positive `dt` and finite inputs `drift` gives bitwise the same positions and velocities as the revision `d613b14` (random 2000-particle state in a random force field, three windows, with substeps) **[run]**; it differs for `dt` < 0 (substep count, [Numerical scheme](nb-drift)) and by raising errors for invalid input.

(nb-methods)=
## Public methods

| Method | Returns | Content |
|---|---|---|
| `deposit_to_grid()` | CuPy `float64` array `(N_grid,) * dim` | cloud-in-cell density in mass per volume ([scheme](nb-deposit)); the cache itself, not a copy |
| `invalidate_density_cache()` | `None` | marks the cached density as outdated |
| `interpolate_force_from_grid(potential_grid)` | `(N, 3)` array | force $-\nabla\Phi$ by FFT, trilinear interpolation to the particles ([scheme](nb-force)); the potential must have shape `(N_grid,) * 3` (`ValueError`) |
| `drift(dt, potential_grid, first_step=False, last_step=False)` | `None` | advances positions and velocities by `dt` ([scheme](nb-drift)); `first_step` and `last_step` are accepted and not used |
| `kinetic_energy()` | 0-dimensional CuPy array | $\tfrac12 m_\mathrm{particle}\sum_p\lvert\mathbf v_p\rvert^2$ (the type is a CuPy array, not a Python float **[run]**) |
| `compute_rotation_curve(nbins=40, center=None, zmax=None, rmax=None, axis=None, mass_fraction=0.5)` | four arrays | [rotation curve](nb-rotation) |
| `integrate_leapfrog(force_computer, dt)` | `None` | kick–drift–kick with a user callable `force_computer()` returning `(N, 3)` forces ([scheme](nb-kdk)); nothing in the production evolution calls it |

The remaining methods have underscore names: `_interpolate_force_trilinear(Fx_grid, Fy_grid, Fz_grid)` (the interpolation used by `drift`, takes three force grids), `_check_force_grids`, `_check_potential_grid` and `_warn_substep_cap` (validation and the warning of `drift`), `_get_default_radius` and `_rotation_velocity` (initial profiles). `SinkNBody` overrides `deposit_to_grid`, `_interpolate_force_trilinear` and `kinetic_energy` and wraps `drift` ([below](nb-sinks)).

(nb-rotation)=
## Rotation curve

`compute_rotation_curve` builds `RotationCurves(simulation)`, takes `rotation.baryon_data(self, center, axis)` and returns the first four values of `RotationCurves.calculate(data, nbins, rmax, zmax, mass_fraction)`: `R_centers`, `vphi_mean`, `vphi_std`, `weights`. `baryon_data` uses the positions, the velocities and `m_particle` for every particle as the weight. The frame (the centre of mass with periodic unwrapping, the bulk velocity subtracted, the axis from the total angular momentum unless `axis` is given) and the binning are those of `RotationCurves` ([Rotation curves](../rotation_curves.md)); particles with non-finite coordinates or velocities are dropped. `Diagnostics.compute_rotation_curves` does not call this method: it calls `baryon_data` and `calculate` itself with `zmax_stars` (default 2.0, while this method has `zmax=None`) and writes the result under `name` to `rotational_velocity.dat` ([Diagnostics](diag-rotation)). Two components with the same `name` get `_<index>` appended there.

(nb-checkpoint)=
## Checkpoint, run configuration and outputs

`checkpointing._save_component` writes `component_<i>_Baryons.npz` with the arrays `positions` and `velocities` and puts `N`, `m_particle`, `name`, `scale_radius` and `truncation_radius` into the manifest of the checkpoint. `_restore_component` creates the object with `Baryons.__new__` (no constructor call, no validation), sets `simulation`, `N`, `m_particle`, `positions`, `velocities`, `name`, `scale_radius` and `truncation_radius` and an empty density cache. Compared after a save and restore of a 200-particle Hernquist component named `"stars"` (working tree of this revision) **[run]**:

| Attribute | After restore |
|---|---|
| `positions`, `velocities` | identical bit for bit, `float64` |
| `N`, `m_particle`, `name`, `scale_radius`, `truncation_radius` | identical |
| `_density_cache_valid` | `False` (the original had `True` after a deposit) |
| set of attributes | the same as the original (none missing, none added) |

The profile, `center`, `velocity`, `vel_sigma` and the state of the random generator are not stored (the object does not keep them). The restore is read by `Simulation_Class.from_checkpoint` and by the resume ([Simulation: restart](sim-restart)); the legacy `baryonic_model` itself is not restored, its particles are. A complete resumed run with particles was not compared with an uninterrupted one on this page **[unverified]**.

`run_config.json` lists every component as `{"type": "Baryons", "name": ..., "count": N}`. The particles enter the outputs as follows: `K_baryons` in `energy.csv`, the deposited density in `baryons_snapshot_at_time_<t>.npy` and in `total_density_snapshot_…`, the rotation curve in `rotational_velocity.dat` and, for a single particle, `particle_trajectory.csv` ([Outputs](ev-output-files)). The trajectory is the wrapped position `positions[0]` at the start of each step and at the end; there is no output of individual velocities.

(nb-sinks)=
## Relation to sinks and gas

`SinkNBody` is a subclass of `NBody` (not of `Baryons`). It calls the `NBody` constructor with `total_mass=1.0` (so it inherits the validation: `N_sinks` ≥ 1, a 3D simulation), overrides `drift` (the environment force is smoothed first, then `NBody.drift` runs, with the validation and the substep rule of this page), `_interpolate_force_trilinear`, `deposit_to_grid` and `kinetic_energy` (variable masses), and has its own checkpoint entry; the physics of sinks is on [Sink formation](../sink_formation.md). Sinks read the particles during accretion (`accrete_from_baryons` removes the captured ones and sets `N` and the arrays) and sink formation consumes particles. `NBodyGas` is not related by inheritance: it stores continuous fields and has its own `drift` ([Gas](gas-class)); gas and particles add their densities to the same total density, and `Evolution_Class` gives the gas `forces_total` and the particles the same or the time-centred force.

```{toctree}
:hidden:

numerics
performance_and_validation
```
