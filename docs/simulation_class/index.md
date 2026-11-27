(sim-class)=
# Simulation class

`Simulation_Class` (`resources/Classes/Simulation_Class.py`) configures the computational domain, the grid, physical units, time
integration and the enabled physics. It owns every other component: ULDM wave functions, baryonic particles, gas, sinks, the propagator
and the evolution engine (which in turn owns output and diagnostics).

See also: [User guide](../user_guide.md) (workflow), [API reference](../api.md) (autodoc), [Sink formation](../sink_formation.md),
[Evolution](../evolution_class/index.md).

How the claims on these pages were checked (short runs, tests, unverified items) is collected in [Validation](validation.md);
none of the runs is evidence of convergence at production resolution.

## Simulation lifecycle

1. **Construct.** Spatial and Fourier grids, units and the (optional) sponge are created immediately, on the GPU.
2. **Attach components.** Wave vectors, baryonic systems, optional external density. Set the [additional switches](sim-switches)
   and add gas **now**: automatic sink thresholds are resolved during initialization.
3. **`evolve()`.** Calls `initialize_simulation()` (collect wave functions, build propagator and evolution engine, check the time step,
   resolve sink thresholds), integrates and writes output.
4. **Inspect** the returned wave functions and the output folder. Continue with `resume()` (interrupted run) or `start_new_segment()`
   (finished run); see [Restart and continuation](sim-restart).

`evolve()` calls `initialize_simulation()` only when it is needed: when no evolution exists yet or the previous run on this object has
finished. After an explicit `initialize_simulation()`, `evolve()` uses the objects that call built, so changes you made on `sim.evolution`
(for example `scribe.output_root`) take effect. A second `evolve()` builds a new propagator, evolution engine and run folder; see
[`initialize_simulation()`](sim-initialize).

## Quick start

Run from the repository root; CuPy and a CUDA GPU are required. On Windows, call
`examples/_runtime.py:configure_cuda_on_windows()` before CuPy is imported.

```python
from resources.Classes.Simulation_Class import Simulation_Class
from resources.Classes.Wave_vector_class import Wave_vector_class
from resources.Classes.Nbody_classes.Baryonic_N_body import Baryons

# 1) box, grid, time. Grids are allocated on the GPU now; nothing is evolved yet.
sim = Simulation_Class(
    dim=3,
    boundaries=[(-10.0, 10.0)] * 3,   # must be a list, not a tuple
    N=32,
    total_time=0.02,
    h=0.001,
)

# 2) ULDM: a soliton profile from a file, rescaled to the requested mass [Msun]
sim.add_wave_vector(Wave_vector_class(
    simulation=sim,
    packet_type="resources/solitons/GroundState(1).dat",
    means=[0, 0, 0], st_deviations=[0.5] * 3,
    momenta=[0, 0, 0], mass=1, omega=1, spin=0,
    desired_soliton_mass=5.0e7, random_seed=42,
))

# 3) baryons: N-body particles. Must be created with THIS simulation.
sim.add_baryons(Baryons(
    simulation=sim, N_particles=2000, total_mass=1.0e6,
    init_profile="hernquist", scale_radius=1.0,
))

# 4) run
final_waves = sim.evolve(save_every=10)  # list of Wave_function objects (here 1)
print(sim.snapshot_directory)           # output folder
print(sim.accessible_times)             # [0, 0.01, 0.02]
```

Default units are kpc, Gyr, Msun. The grid is small and meant to demonstrate the API, not to be a converged model. Omit
`add_baryons()` for a pure ULDM run. More complete runs: [Recipes](sim-recipes).

## Contents

```{toctree}
:maxdepth: 2

configuration
physics
api
restart_and_recipes
validation
```

| Page | Contents |
|---|---|
| [Configuration](configuration.md) | constructor, units, switches, grid memory, time-step restriction |
| [Physical models](physics.md) | static potential, sponge, self-interaction, sinks, legacy `baryonic_model` |
| [Public API](api.md) | methods and state / output attributes |
| [Restart and recipes](restart_and_recipes.md) | checkpoints, `from_checkpoint`, `resume`, `start_new_segment`, recipes |
| [Validation](validation.md) | evidence behind the claims, unverified items, source pointers |
