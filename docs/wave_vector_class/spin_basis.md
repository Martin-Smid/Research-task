(wv-basis)=
# Spin basis and components

How `Wave_vector_class` builds the spin-$s$ polarization tensors and the $2s+1$ initial fields $\psi_m$. Names are those of `resources/Classes/Wave_vector_class.py`.

**Verified against:** branch `working_with_chat`, 2026-11-27, commit `037ee4f` plus uncommitted changes of `Wave_Packet_Class.py` (complex128 momentum factor, float64 profile table; commit hash to be filled in after the commit); `Wave_function_class.py`, `Wave_vector_class.py` and `Errors.py` are identical to `037ee4f`. Status markers: **[run]** confirmed by a short run on the RTX 3070 notebook (conditions stated at each result), **[test: `name`]** covered by the named test, **[unverified]** only read in the code.

## Polarization tensors

`generate_spin_basis(spin)` returns the list $e^{(-s)},\dots,e^{(+s)}$ of complex tensors of shape `(3,) * spin` (Cartesian indices $x,y,z$); for `spin=0` the list holds the number 1. For $s=1$ (`spin_one_basis`):

| $m$ | $e^{(m)}$ in $(x,y,z)$ |
|---|---|
| $-1$ | $(1,\,-i,\,0)/\sqrt2$ |
| $0$ | $(0,\,0,\,1)$ |
| $+1$ | $(-1,\,-i,\,0)/\sqrt2$ |

Higher spins are built by repeated coupling with spin 1 to the maximal total spin:

$$
e^{(J)}_M=\frac{1}{\mathcal N}\sum_{q=-1}^{1} c_q(J-1,\,M-q)\;e^{(J-1)}_{M-q}\otimes e^{(1)}_q,\qquad J=2,\dots,s,
$$

where the terms with $\lvert M-q\rvert>J-1$ are absent, $\mathcal N$ is the Frobenius norm of the sum, and $c_q(j,m)=\langle j,m;1,q\,\vert\,j+1,m+q\rangle$ is the Clebsch–Gordan coefficient of the stretched coupling (`_maximal_cg_coefficient`):

$$
c_{+1}=\sqrt{\frac{(j+m+1)(j+m+2)}{2(j+1)(2j+1)}},\qquad
c_{0}=\sqrt{\frac{(j-m+1)(j+m+1)}{(j+1)(2j+1)}},\qquad
c_{-1}=\sqrt{\frac{(j-m+1)(j-m+2)}{2(j+1)(2j+1)}} .
$$

The tensors are orthonormal: the matrix $G_{mm'}=\sum_{i_1\dots i_s}\overline{e^{(m)}_{i_1\dots i_s}}\,e^{(m')}_{i_1\dots i_s}$ equals the identity to $4\times10^{-16}$ for $s=0\dots3$ **[run]**. **[test: `tests/spin/test_spin_basis.py`]** checks for $s=0\dots4$ that they are orthonormal, symmetric, traceless, eigenstates of $J_z$ and $J^2$, and that $J_+$ acts with Condon–Shortley phases (pure NumPy). The matrices of $J_x,J_y,J_z$ in this basis are `spin_matrices` in `resources/Functions/spin_analysis.py`.

The basis has $3^s$ entries per tensor, and `polarization_bases` builds all $2s+1$ of them on its first read (the constructor does not, the components are made from the amplitudes only; the time of the build: 0.9 ms for $s=3$ and 79 ms for $s=10$ **[run]**).

(wv-components)=
## From one profile to $2s+1$ components

The blueprint is a `Wave_function` $\psi_0$ made from `packet_type`, `means`, `st_deviations`, `momenta`, `desired_soliton_mass` ([Wave function](wf-packets)); $M_0=\sum\lvert\psi_0\rvert^2\,dV$ is its mass on the grid, which for a profile file differs a little from `desired_soliton_mass` ([Soliton](wf-rescale)). Let $a_m$ be the normalized real amplitudes and $\varphi_m$ the phases ([constructor](wv-constructor)), and $f$ the momentum factor: $f=1$ for `packet_type="gaussian"` (the momentum is already in $\psi_0$) and the `complex128` array `packet_creator.momentum_propagator` $=e^{\,i\mathbf p\cdot\mathbf x/\tilde\hbar}$ for every other packet type.

**Default path** (`independent_fields=False`), `_create_polarization_wave_functions`:

$$
\psi_m = a_m\,e^{-i\varphi_m}\,\psi_0\,f,\qquad \sum_m a_m^2=1 .
$$

All components share the spatial profile of $\psi_0$. The mass of component $m$ is $a_m^2M_0$, the total mass is $M_0$ and $\sum_m\lvert\psi_m\rvert^2=\lvert\psi_0\rvert^2$, so the density is that of the scalar field (checked on the grid: relative deviation $8.7\times10^{-17}$; the reconstruction $a_m e^{-i\varphi_m}\psi_0 f$ of every component is exact, difference 0 **[run]**, spin 2, momentum $0.2$, profile file, N = 32). Different $a_m$ and $\varphi_m$ change only how the mass is shared and the relative phases; the amplitudes are random unless given, so the mass of one component is random unless `polarization_coefficients` is given. The default amplitudes are real, drawn uniformly in $[-1,1]$ per component and normalized; this is not a uniform distribution on the unit sphere of $\mathbb C^{2s+1}$.

**Several vectors of the same spin.** `Simulation_Class.add_wave_vector` adds their components, $\psi_m=\psi_m^{(A)}+\psi_m^{(B)}$ ([Simulation](sim-add-wave-vector)), so the density $\rho=\rho_A+\rho_B+2\,\mathrm{Re}\sum_m\overline{\psi_m^{(A)}}\psi_m^{(B)}$ contains interference terms and is not the sum of the two densities or masses. The attributes of the added vectors (`means`, `momenta`, `desired_soliton_mass`, the soliton numbers) are those of the first one and do not describe the sum.

(wv-independent)=
**Independent fields** (`independent_fields=True`), `_create_independent_wave_functions`: every component gets its own complex Gaussian random field $g_m$,

$$
u_m=\mathcal F^{-1}\!\big[\sqrt{P(\lvert\mathbf k\rvert)}\;\mathcal F[\,w_m\,]\big]\ \text{(or } u_m=w_m \text{ for } P=\text{const)},\qquad
g_m=u_m\sqrt{\frac{M_0}{dV\sum_i\lvert u_{m,i}\rvert^2}},\qquad
\psi_m=a_m\,e^{-i\varphi_m}\,g_m\,f,
$$

with $w_m=\xi+i\eta$ white noise ($\xi,\eta$ independent standard normal on every cell), $P$ = `power_spectrum` evaluated on $\lvert\mathbf k\rvert$ with $\mathbf k=2\pi\,\mathrm{fftfreq}(N,\Delta x)$, and each $g_m$ normalized to the mass $M_0$ of the blueprint, $\sum\lvert g_m\rvert^2dV=M_0$ (the normalization is applied to every realization, so the values of one $g_m$ are not strictly Gaussian; the effect is small when the field has many independent modes). $P$ must be real, finite, not negative, broadcastable to the grid shape and positive somewhere (otherwise `ValueError`), and a blueprint of zero mass gives zero fields. $P$ describes the field before the momentum factor: $f$ shifts the Fourier spectrum by $\mathbf p/\tilde\hbar$, and a $\mathbf p/\tilde\hbar$ that is not a multiple of the fundamental mode $2\pi/L$ is not a shift by whole Fourier modes. The spatial profile of the blueprint is not kept: its parameters (`means`, `st_deviations`, `desired_soliton_mass`, the profile file) enter only through its grid mass $M_0$ (for a Gaussian $(2\sqrt\pi\sigma)^{-3}$ when it fits in the box) and through the momentum factor; $f$ is the momentum propagator for every packet type, including `"gaussian"`. The component mass is $a_m^2M_0$ (ratio to $a_m^2M_0$ is 1 to $2\times10^{-16}$ for all three components of a spin-1 vector, **[run]**), the total is $M_0$, and the phases $\varphi_m$ (zero by default) are a global phase per component. Two components are uncorrelated at the noise level: $\lvert\langle g_0,g_1\rangle\rvert/(\lVert g_0\rVert\lVert g_1\rVert)=0.0060$ against $N^{-3/2}=0.0055$ **[run]**. **[test: `tests/spin/test_spin_independent_fields.py`]**: the density statistics of $n=2s+1$ equal-mass independent components agree with the $\Gamma(n,1/n)$ distribution within the finite-grid statistical uncertainty at $t=0$ and after free evolution, unequal mass fractions give the variance $\sum_m f_m^2$, the momentum factor is applied once, and the default path is unchanged.

(wv-seeds)=
## Random numbers and seeds

| Mode | `random_seed` | Generator | Recorded in `sim.wave_vector_seeds` |
|---|---|---|---|
| default | integer | `numpy.random.default_rng(seed)`: draws the amplitudes first, then the phases (those not given) | the integer |
| default | `None` | the global NumPy generator (`numpy.random.uniform`); `np.random.seed(s)` before the call makes the vector reproducible **[run]** | `None` |
| `independent_fields` | integer | `default_rng(seed)` draws the real and imaginary parts of every field, component after component | the integer |
| `independent_fields` | `None` | the seed is drawn first with `int(np.random.randint(2**32, dtype=np.uint64))` from the global generator, then as above | the drawn seed |

With the same integer seed and the same arguments two vectors are bitwise identical, with another seed they differ, in both modes **[run]**. The record is made by `Simulation_Class.add_wave_vector`, one `{"spin": s, "seed": seed}` per added vector; `Scribe.save_run_config` writes the list as `random_seeds.wave_vectors` and checkpoints store and restore it. A vector made with `random_seed=None` in the default mode is not reproducible from this record. The record holds only `spin` and `seed`: neither `independent_fields` nor `power_spectrum` (a callable) is written to `run_config.json`, so the initial state is recreated from the script, while a restart does not need it (the fields come back from the checkpoint, [bitwise identical](wv-runs)). Before 2026-11-25 the `randint(2**32)` call raised `ValueError: high is out of bounds for int32` on Windows (32-bit default integer); with `dtype=np.uint64` an unseeded `independent_fields=True` vector works and stores the seed in `.random_seed` **[test: `test_wave_vector_fixes.py`]**.

The random numbers are drawn at construction, before the simulation exists as a run: they do not depend on the time step or on the order of `add_wave_vector` calls, but with `random_seed=None` they depend on every earlier use of the global generator.
