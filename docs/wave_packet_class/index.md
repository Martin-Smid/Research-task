(wp-class)=
# Wave packet

{py:class}`Packet <resources.Classes.Wave_Packet_Class.Packet>` (`resources/Classes/Wave_Packet_Class.py`) builds the initial field $\psi_0$ on the simulation grid from a packet description or a profile file, and the momentum factor that
`Wave_vector_class` applies to the components. It is a helper of {py:class}`Wave_function <resources.Classes.Wave_function_class.Wave_function>` ([Wave function](../wave_function_class/index.md)): every `Wave_function` creates one `Packet` and keeps it as `packet_creator`. Users do not create it directly. It is a stand-alone class (it does not inherit from `Wave_function`).

**Verified against:** branch `working_with_chat`, 2026-11-25, commit `cf76772` plus uncommitted changes of `Wave_Packet_Class.py` and the new `tests/other/test_wave_packet_fixes.py` (commit hash to be filled in after the commit); `Schrodinger_eq_functions.py` (the LHO function) is identical to the commit. Status markers: **[run]** confirmed by a short run on the RTX 3070 notebook (conditions stated at each result), **[test: `name`]** covered by the named test, **[unverified]** only read in the code.

| Page | Content |
|---|---|
| this page | creation, constructor, packet types and formulas, the momentum factor, methods, input checks |
| [Performance and validation](performance_and_validation.md) | a runnable checked example, tests, what is not verified |

See also: [Wave function](wf-class) (creator; [profile file and rescaling](wf-rescale)), [Wave vector](wv-components) (uses `momentum_propagator`), [Simulation](sim-constructor) (grids, units).

(wp-creation)=
## Creation and ownership

`Wave_function.__init__` calls `Packet(packet_type, momenta, means, st_deviations, grids, dx, h_bar_tilde, mass, omega, dim)` with the values of the simulation and then `create_psi_0()`; the result becomes `wf.psi`. The `Packet` object stays as `wf.packet_creator` (it is `None` after a restart from a checkpoint). Later uses of it:

| User | What it reads |
|---|---|
| `Wave_function.calculate_soliton_mass_from_spherical_data`, `_rescale_psi_to_new_scale_based_on_mass` | `read_ground_state_data(packet_type)` (the profile table) |
| `Wave_vector_class` (default path, any `packet_type` other than `"gaussian"`; `independent_fields` for every type) | `momentum_propagator` |
| nobody in the library | `compute_original_soliton_mass`, `return_blank` is used only inside `create_psi_0` |

(wp-constructor)=
## Constructor

`Packet(packet_type="gaussian", h_bar_tilde=1, dim=1, boundaries=None, potential=None, means=None, st_deviations=None, grids=None, dx=None, mass=1, omega=1, momenta=None, *args, **kwargs)`

| Argument | Meaning |
|---|---|
| `packet_type` | `"gaussian"`, `"blank"`, `"LHO"`, or the path of a profile file ([types](wp-types)) |
| `dim` | number of dimensions |
| `grids` | list of `dim` coordinate arrays (CuPy, shape `(N,) * dim`); required: `None` or a list of another length raises `ValueError` ("Grids must be provided for each dimension.") **[test: `test_wave_packet_fixes`]** |
| `dx` | list of cell sizes, used by the LHO normalization |
| `h_bar_tilde` | $\tilde\hbar$ of the simulation, divides the momenta |
| `means`, `st_deviations` | per-axis lists or NumPy arrays. `None` gives `[0] * dim` and `[0.1] * dim`; an empty list is kept and rejected by the length check **[test: `test_wave_packet_fixes`]** |
| `momenta` | per-axis momenta; `None` gives a new `[0] * dim`. A length other than `dim` raises `InitWaveParamsError` (tag `momenta`) **[test: `test_wave_packet_fixes`]** |
| `omega` | used by `"LHO"` only when a standard deviation is not positive |
| `boundaries`, `potential`, `mass`, `*args`, `**kwargs` | accepted; `potential` is stored as an attribute that nothing reads, the others are not stored |

The constructor checks `grids` and then the lengths of `means`, `st_deviations` and `momenta` (in this order, `InitWaveParamsError`; `create_psi_0()` repeats the length check), and then computes `momentum_propagator` ([below](wp-momentum)). Attributes: `dim`, `momenta`, `packet_type`, `means`, `st_deviations`, `grids`, `potential`, `dx`, `h_bar_tilde`, `omega`, `momentum_propagator`.

(wp-types)=
## Packet types and formulas

`create_psi_0()` first repeats the length check of `means`, `st_deviations` and `momenta` (`InitWaveParamsError`, tag `means`, `st_deviations` or `momenta`), then decides:

1. the type is a **file** if it is a `pathlib.Path` (converted with `os.fspath`), if `os.path.isfile(packet_type)` is true, or if the string ends in `.txt`, `.dat`, `.csv` or `.npy`; a file that does not exist raises `FileNotFoundError` **[test: `test_wave_packet_fixes`]** (the reader handles only the text format of [Wave function](wf-profile-file), whatever the extension);
2. otherwise `"blank"`, `"gaussian"` or `"LHO"`; any other string raises `IncorrectPacketTypeError` **[test: `test_wave_packet_fixes`]**. For `"gaussian"` every `st_deviations` entry must be finite and positive.

| Type | Result | Array | Momentum factor applied |
|---|---|---|---|
| `"gaussian"` | $\psi_0(\mathbf x)=\prod_d \dfrac{e^{-(x_d-\mu_d)^2/2\sigma_d^2}}{\sqrt{2\pi}\,\sigma_d}\;e^{\,i\sum_d p_dx_d/\tilde\hbar}$; not normalized to unit mass: $\int\lvert\psi_0\rvert^2dV=\prod_d(2\sqrt\pi\,\sigma_d)^{-1}$ | NumPy `complex128` | yes (inside `create_psi_0`) |
| `"blank"` | zeros | NumPy `complex128` | no |
| `"LHO"` | $\psi_0=C\prod_d e^{-(x_d-\mu_d)^2/2\sigma_d^2}$ for the ground state of the oscillator (all quantum numbers 0 and no way to change them), with $C$ chosen so that $\int\lvert\psi_0\rvert^2dV=1$; $\sigma_d$ is `st_deviations` if positive, else $\sqrt{\tilde\hbar/\omega}$ | NumPy `complex128` | no |
| file | the radial profile $\phi(r)$ of the file, linearly interpolated at $r=\lvert\mathbf x-\boldsymbol\mu\rvert$ (`scipy.interpolate.interp1d`, zero outside the tabulated interval); the result has no factor $\tilde\hbar/\sqrt G$ (`Wave_function` applies it in the rescaling) | NumPy `complex128` | no |

The Gaussian and the LHO ground state have the same shape for equal $\sigma$ (the ratio of their moduli is constant to $7\times10^{-16}$, N = 32 **[run]**) and differ in the normalization (the Gaussian has mass $0.0224$ for $\sigma=1$ in 3D, the LHO mass 1). With `st_deviations` equal to 0 in the LHO the oscillator frequency decides the width and the mass is 1 **[test: `test_wave_packet_fixes`]**. `Wave_vector_class(packet_type="LHO", ...)` is constructed (its components get the momentum factor, as for a profile file, [Wave vector](wv-components)) and `sim.evolution.evolve` runs 3 steps with it (N = 16) **[test: `test_wave_packet_fixes`]**.
`means` are coordinates of the box (length units of the run). For the Gaussian and the file the distance has no periodic images ([Wave function](wf-packets)). The momenta enter the Gaussian through the absolute coordinate $x_d$, so the phase at the packet centre is $\mathbf p\cdot\boldsymbol\mu/\tilde\hbar$ (checked for $\mu=3$, $p=0.3$ **[run]**).

(wp-momentum)=
## Momentum factor

$$
f(\mathbf x)=\exp\!\Big(i\sum_d \frac{p_d}{\tilde\hbar}\,x_d\Big),
$$

computed in `compute_momentum_propagator` in the constructor, for every packet type, from the NumPy copies of the grids, and stored as `momentum_propagator`: a **`complex64`** array of shape `(N,) * dim`. The argument is evaluated in single precision, so $\lvert f\rvert$ differs from 1 by up to $1.2\times10^{-7}$ and the phase error grows with the phase (N = 32, box $L=19.2$ **[run]**):

| $p$ | largest phase (rad) | $\max\lvert f-f_{64}\rvert$ against the same formula in `float64` | $\max\big\lvert\lvert f\rvert-1\big\rvert$ |
|---|---|---|---|
| 0.2 | 0.2 | $2.9\times10^{-8}$ | $1.2\times10^{-7}$ |
| 5 | 6.1 | $2.4\times10^{-7}$ | $1.2\times10^{-7}$ |
| 50 | 61 | $1.8\times10^{-6}$ | $6.0\times10^{-8}$ |

For zero momenta $f=1$ exactly (checked by `tests/spin/test_spin_independent_fields.py`). $p/\tilde\hbar$ is the wavenumber; the factor is periodic in the box only if $p\,L/\tilde\hbar$ is a multiple of $2\pi$, which is not checked.

(wp-methods)=
## Methods

| Method | Content |
|---|---|
| `create_psi_0()` | the initial field, see the table above |
| `compute_momentum_propagator()` | the factor $f$ |
| `return_blank()` | `np.zeros(grids[0].shape, complex128)` |
| `_create_gaussian_packet()`, `_create_LHO_packet()`, `_create_ground_state(file_path)` | the three constructions; the LHO one calls `lin_harmonic_oscillator(self)` (`resources/Functions/Schrodinger_eq_functions.py`), the Gaussian one `gaussian_packet` of the same module |
| `read_ground_state_data(file_path)` | the profile table as a `float32` array of shape `(rows, 2)` ([file format](wf-profile-file)); a file without a line of three or more columns raises `ValueError` |
| `compute_original_soliton_mass(file_path)` | $4\pi\int\phi^2r^2dr$ (trapezoidal rule, no unit factor); $\tilde\hbar^2/G$ times it equals $M_\mathrm{file}$ of `Wave_function` to $10^{-8}$ (3.8827653 and $5.309007\times10^{7}$ for `GroundState(1).dat` **[run]**) |

(wp-validation)=
## Input checks (what happens)

| Input | Result **[test: `test_wave_packet_fixes`]** |
|---|---|
| `grids` is `None` or has not `dim` entries | `ValueError` ("Grids must be provided for each dimension."), in the constructor |
| `means`, `st_deviations` or `momenta` of a length other than `dim`, or an empty list | `InitWaveParamsError` (tag `means`, `st_deviations`, `momenta`; reported in this order), in the constructor and again in `create_psi_0` |
| `means`, `st_deviations` as NumPy arrays | accepted, same field as the lists |
| `st_deviations` zero, negative, NaN or infinite with `"gaussian"` | `InitWaveParamsError` (tag `st_deviations`); the other types do not check the value (`"LHO"`: not positive means "use `omega`") |
| unknown `packet_type` string | `IncorrectPacketTypeError` |
| file (`str` with a profile extension, or `pathlib.Path`) that does not exist | `FileNotFoundError` |
| a line of a profile file with a non-numeric value in the first two columns | `ValueError` with the file name and the line number |
| a profile file without a line of three columns (only comments, or two columns) | `ValueError` (message `no data rows with at least 3 columns in '<file>'`) |
| profile rows not sorted in $r$, tab-separated columns | accepted (`interp1d` sorts) |
| a profile with a single row | no error; the field contains NaN (0/0 in the `interp1d` slope) |

```{toctree}
:hidden:

performance_and_validation
```
