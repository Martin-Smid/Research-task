"""Run the small regression checks without pytest."""

import os
import sys
from pathlib import Path

# tests use paths relative to the project root (e.g. resources/solitons/...), whatever the launch directory is
os.chdir(Path(__file__).resolve().parent.parent)

# tests live in subfolders (gas, particle, sink, other); the spin tests are run separately
for _d in sorted(Path(__file__).resolve().parent.iterdir()):
    if _d.is_dir() and _d.name != "spin":
        sys.path.insert(0, str(_d))

from test_diagnostics_gas_internal_energy_once import main as test_diagnostics_gas_internal_energy_once
from test_gas_adaptive_substeps import main as test_gas_adaptive_substeps
from test_gas_constructor_inputs import main as test_gas_constructor_inputs
from test_gas_free_fall_collapse import main as test_gas_free_fall_collapse
from test_gas_gravity_energy import main as test_gas_gravity_energy
from test_gas_gravity_work_conservation import main as test_gas_gravity_work_conservation
from test_gas_internal_energy_positive import main as test_gas_internal_energy_positive
from test_gas_jeans_instability import main as test_gas_jeans_instability
from test_gas_multidim_timestep import main as test_gas_multidim_timestep
from test_gas_vacuum_cell_velocity import main as test_gas_vacuum_cell_velocity
from test_gas_vacuum_hole_between_flows import main as test_gas_vacuum_hole_between_flows
from test_gas_sod_shock_tube import main as test_gas_sod_shock_tube
from test_particle_breathing_soliton import main as test_particle_breathing_soliton
from test_particle_kepler_orbit import main as test_particle_kepler_orbit
from test_particle_time_centered_force import main as test_particle_time_centered_force
from test_sink_gas_accretion_energy import main as test_sink_gas_accretion_energy
from test_sink_force_vs_analytic import main as test_sink_force_vs_analytic
from test_sink_oscillation_in_soliton import main as test_sink_oscillation_in_soliton
from test_sink_binary_kepler import main as test_sink_binary_kepler
from test_sink_merging import main as test_sink_merging
from test_sink_formation import main as test_sink_formation
from test_boss_bodenheimer import main as test_boss_bodenheimer
from test_sink_bondi_local import main as test_sink_bondi_local
from test_sink_force_smoothing import main as test_sink_force_smoothing
from test_sink_pair_smoothed import main as test_sink_pair_smoothed
from test_max_values_during_run import main as test_max_values_during_run
from test_time_step_strict import main as test_time_step_strict
from test_self_int_default import main as test_self_int_default
from test_output_root import main as test_output_root
from test_checkpoint_snapshot_reuse import main as test_checkpoint_snapshot_reuse
from test_sim_class_inputs import main as test_sim_class_inputs
from test_sim_class_validation import main as test_sim_class_validation
from test_sponge_energy import main as test_sponge_energy
from test_static_potential_baryons import main as test_static_potential_baryons
from test_checkpoint_switches import main as test_checkpoint_switches
from test_checkpoint_extras import main as test_checkpoint_extras
from test_sink_config_validation import main as test_sink_config_validation
from test_time_step_gravity import main as test_time_step_gravity
from test_sink_gravity_single_count import main as test_sink_gravity_single_count
from test_sink_potential_position import main as test_sink_potential_position
from test_evolution_output_files import main as test_evolution_output_files


def main():
    checks = [
        ("gas internal energy counted once", test_diagnostics_gas_internal_energy_once),
        ("gas gravity energy", test_gas_gravity_energy),
        ("gas gravity work balances dW", test_gas_gravity_work_conservation),
        ("gas internal energy stays positive", test_gas_internal_energy_positive),
        ("multidimensional gas timestep", test_gas_multidim_timestep),
        ("emptied cells keep no momentum", test_gas_vacuum_cell_velocity),
        ("vacuum hole between diverging flows", test_gas_vacuum_hole_between_flows),
        ("gas substeps follow the CFL estimate", test_gas_adaptive_substeps),
        ("NBodyGas constructor: input copies, validation, isinstance, rotation-curve signature", test_gas_constructor_inputs),
        ("Sod shock tube vs exact solution", test_gas_sod_shock_tube),
        ("cold sphere free-fall collapse", test_gas_free_fall_collapse),
        ("Jeans instability vs linear theory", test_gas_jeans_instability),
        ("single-count sink gravity", test_sink_gravity_single_count),
        ("sink potential centred on the sink", test_sink_potential_position),
        ("accretion removes energy with mass", test_sink_gas_accretion_energy),
        ("particle integrator on a circular orbit around a sink", test_particle_kepler_orbit),
        ("sink force on the grid vs analytic formula", test_sink_force_vs_analytic),
        ("particle in a breathing soliton converges in h (frozen force)", test_particle_breathing_soliton),
        ("time-centred force: second order in h in a breathing soliton", test_particle_time_centered_force),
        ("sink oscillates through a soliton", test_sink_oscillation_in_soliton),
        ("two sinks attract each other (circular binary)", test_sink_binary_kepler),
        ("sink merging (periodic edge, softened bound check, energy, flag)", test_sink_merging),
        ("automatic sink formation (particles and gas)", test_sink_formation),
        ("Boss & Bodenheimer: m = 2 collapse forms two sinks", test_boss_bodenheimer),
        ("Bondi-Hoyle accretion with local cs and v_rel", test_sink_bondi_local),
        ("sink force smoothing gives action = reaction with psi", test_sink_force_smoothing),
        ("smoothed sinks attract with s^2 = 2 eps^2 (force and energy)", test_sink_pair_smoothed),
        ("max_values.csv is written during the run", test_max_values_during_run),
        ("strict_time_step raises above the stability limit", test_time_step_strict),
        ("self_int is off by default", test_self_int_default),
        ("output_root, checkpoint, resume, new segment", test_output_root),
        ("checkpoint refers to the psi snapshot (no second copy)", test_checkpoint_snapshot_reuse),
        ("Simulation_Class inputs: errors, int params, num_steps, sponge default, CuPy grids, gaussian", test_sim_class_inputs),
        ("Simulation_Class validation: positive parameters, boundaries, units, current_time", test_sim_class_validation),
        ("sponge energy is booked in E_diss (E_tot_cons holds, resume keeps it)", test_sponge_energy),
        ("static_potential acts on particles, sinks, gas and is stored in checkpoints", test_static_potential_baryons),
        ("class-level switches are stored in checkpoints", test_checkpoint_switches),
        ("static_potential stored once per run, E_diss_uldm_total stored", test_checkpoint_extras),
        ("sink_formation keys are validated, missing threshold warns", test_sink_config_validation),
        ("time-step check includes gravity of the initial state", test_time_step_gravity),
        ("evolve output files: trajectory, max_locations, headers after resume, profile centre", test_evolution_output_files),
    ]

    for name, check in checks:
        print(f"\n--- {name} ---")
        check()

    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    main()
