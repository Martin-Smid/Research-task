import matplotlib.pyplot as plt
from resources.Classes.Wave_function_class import *
from resources.Functions.system_fucntions import *
from matplotlib.colors import LogNorm
from resources.Classes.Simulation_Class import Simulation_Class
from resources.Classes.Wave_vector_class import Wave_vector_class
from resources.Classes.Nbody_classes.NBodyGas import NBodyGas
from datetime import datetime
import os
import cupy as cp
import numpy as np



sim = Simulation_Class(
    dim=3,                             # 2D simulation
    boundaries=[(-20, 20),(-20,20),(-20,20)], # Spatial boundaries
    N=128,                             # Grid resolution
    total_time=15,              # Total simulation time
    h=0.002,                            # Time step
    order_of_evolution=2,
    use_gravity=True ,
    static_potential=None,
    save_max_vals=True,
    a_s=-1e-80,
    self_int=False,
    use_sponge=True

)

print("podemnou")
print(sim.h_bar_tilde)
def generate_random_position(boundary):
    low, high = boundary
    return [np.random.uniform(low, high), np.random.uniform(low, high), 0.0]

def is_far_enough(new_pos, existing_positions, min_dist):
    for pos in existing_positions:
        if np.linalg.norm(np.array(new_pos) - np.array(pos)) < min_dist:
            return False
    return True

waves = []
positions = []
min_separation =5 # Adjust based on soliton radius
boundary = [-15,15]  # Same for all dimensions

Mgas_target = 5e7  # Msun
rho = cp.ones_like(sim.grids[0]) * (Mgas_target / (sim.dV * sim.N**sim.dim))

gas = NBodyGas(
    simulation=sim,
    rho=rho,
    cs=0.05,
    gamma=5/3,
    tcool=0.05,
    e_floor=0.0,
    cfl=0.4,
    max_substeps=200
)

#sim.add_baryons(gas)

for i in range(10):
    while True:
        means = generate_random_position(boundary)
        if is_far_enough(means, positions, min_separation):
            positions.append(means)
            break

    print(f"Wave {i+1} position: {means}")

    vlna = Wave_vector_class(
        packet_type="resources/solitons/GroundState(1).dat",
        means=means,
        st_deviations=[0.5, 0.5, 0.5],
        simulation=sim,
        mass=1,
        omega=1,
        momenta=[0.0, 0.0, 0.0],
        spin=0,
        desired_soliton_mass=5.3090068e7,
    )
    sim.add_wave_vector(wave_vector=vlna)
    vlna.cleanup_wave_vector()
    del vlna







sim.evolve(save_every=100)






current_date = datetime.now().strftime("%y_%d_%H")
x_index = (sim.grids[0].shape[0] // 2)
y_index = (sim.grids[1].shape[0] //2)
z_index = (sim.grids[2].shape[0] //2)
# For the YZ plane plotting
y_mesh_2d, z_mesh_2d = np.meshgrid(cp.asnumpy(sim.grids[1][0,:,0]), cp.asnumpy(sim.grids[2][0,0,:]))
x_mesh_2d, z_mesh_2d = np.meshgrid(cp.asnumpy(sim.grids[0][:,0,0]), cp.asnumpy(sim.grids[2][0,0,:]))
plt.figure(figsize=(8, 6))
x_mesh_2d, y_mesh_2d = np.meshgrid(cp.asnumpy(sim.grids[0][:,0,0]), cp.asnumpy(sim.grids[1][0,:,0]))
save_dir = f"resources/data/sim_N{sim.N}_{current_date}"
if not os.path.exists(save_dir):
    os.makedirs(save_dir)  # This will create all intermediate directories as needed

for time in sim.accessible_times:
    wave_values = cp.asnumpy(abs(sim.get_wave_function_at_time(time)) ** 2)
    # Take the middle x-slice
    wave_slice = wave_values[:, :, z_index]
    levels = np.logspace(np.log10(wave_values[wave_values > 0].min()), np.log10(wave_values.max()), 64)
    plt.contourf(x_mesh_2d, y_mesh_2d, cp.asnumpy(wave_slice).T,
                 origin="lower", levels=levels, cmap="inferno",norm=LogNorm())
    plt.colorbar(label="|ψ|²", format="%.2e")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid()
    plt.savefig(f"{save_dir}/timestep_{time}.jpg")
    plt.show()
    plt.close()