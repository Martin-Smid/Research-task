import cupy as cp
import numpy as np
#np.random.seed(1)
from astropy import units, constants


class Propagator_Class:
    """
    Class to handle the creation and management of different types of propagators
    used in the Schrödinger equation evolution.
    """

    def __init__(self, simulation):
        """
        Initialize the propagator with references to the simulation parameters.

        Parameters:
            simulation: Simulation_Class instance containing necessary parameters
        """
        self.simulation = simulation
        self.dim = simulation.dim
        self.h = simulation.h  # Time step
        self.dx = simulation.dx
        self.N = simulation.N
        self.grids = simulation.grids
        self.k_space = simulation.k_space
        self.G = simulation.G
        self.h_bar = simulation.h_bar
        self.h_bar_tilde = self.simulation.h_bar_tilde
        # Placeholders for propagators
        self.kinetic_propagator = None
        self.static_potential_propagator = self.simulation.static_potential if self.simulation.static_potential is not None else None
        self.gravity_propagator = None
        self.gravity_potential=None
        self._a_s_code = None  # (a_s in cm, a_s in code length units)
        # Fixed grid: retain the original division order in every Poisson solve.
        k_squared = sum(k ** 2 for k in self.k_space)
        self._poisson_zero = k_squared == 0
        k_squared[self._poisson_zero] = 1.0
        self._poisson_denominator = k_squared.astype(cp.complex128)
        if not self.simulation.use_units:
            self.h_bar_tilde = 1
            self.h_bar = 1
            self.G = 1

    def compute_kinetic_propagator(self,time_factor=1):
        """
        Compute the kinetic propagator based on Fourier space components.
        Uses the split-step Fourier method formulation.

        Returns:
            cp.ndarray: The kinetic propagator in k-space
        """
        # Calculate k_squared_sum for the Laplacian operator
        k_squared_sum = cp.zeros_like(self.k_space[0], dtype=cp.float64)
        for k in self.k_space:
            k_squared_sum += k ** 2


        self.kinetic_propagator = cp.exp(((-1j * ((self.h*time_factor) / 2) * k_squared_sum )*(self.h_bar_tilde)), dtype=cp.complex128)

        return self.kinetic_propagator


    def compute_static_potential_propagator(self, potential_function,time_factor=1):
        """
        Compute the static potential propagator.

        Parameters:
            potential_function: Function that takes the simulation as input and returns potential values

        Returns:
            cp.ndarray: The potential propagator in real space
        """

        if potential_function is not None:
            potential_values = potential_function(self.simulation)
            exponent = -1j * self.h * time_factor * cp.asarray(potential_values) / self.h_bar_tilde
            self.static_potential_propagator = cp.exp(exponent, dtype=cp.complex128)
        else:
            self.static_potential_propagator = cp.ones(self.simulation.grids[0].shape, dtype=cp.complex128)

        return self.static_potential_propagator


    def get_self_int_potential(self, density, psi,a_s):
        lambda_param =  (32*cp.pi*a_s*self.simulation.c)/self.simulation.h_bar

        #print(lambda_param)
        psi_squared = psi * psi  # Ψ·Ψ
        #psi_conj_squared = cp.conj(psi) * cp.conj(psi)  # Ψ†·Ψ†
        my_prefactor = lambda_param*self.simulation.h_bar_tilde**2 / (4*self.simulation.c)



        potential =  my_prefactor * (psi_squared+2*density*psi)

        return potential


    def compute_gravity_potential(self, density):
        """Compute gravitational potential only (no propagator)."""
        if not self.simulation.use_gravity:
            return cp.zeros_like(density, dtype=cp.float64)

        return self.solve_poisson(density)

    def compute_self_interaction_potential(self, density, psi):
        """Compute self-interaction potential only."""
        if not self.simulation.use_self_int:
            return cp.zeros_like(psi, dtype=cp.float64)

        if self._a_s_code is None or self._a_s_code[0] != self.simulation.a_s:
            a_s = (self.simulation.a_s * units.cm).to(f"{self.simulation.dUnits}").value
            self._a_s_code = (self.simulation.a_s, a_s)
        return self.get_self_int_potential(density, psi, self._a_s_code[1])

    def compute_sponge_potential(self):
        """Get sponge potential - computed in simulation class ."""
        if self.simulation.sponge_potential is not None:
            return self.simulation.sponge_potential
        return cp.zeros_like(self.grids[0], dtype=cp.complex128)

    def compute_total_potential(self, psi, density, include_static=False,
                                extra_potential=None, gravity_potential=None):
        """
        Combine all dynamic potentials into one.
        Static potential is handled separately via pre-computed propagators.

        Parameters:
            psi: Wave function
            density: Total density
            include_static: Deprecated - static potential handled separately
            gravity_potential: Optional precomputed shared gravity potential

        Returns:
            Total potential (real for gravity/self-int, complex if sponge included)
        """
        V_grav = (
            self.compute_gravity_potential(density)
            if gravity_potential is None
            else gravity_potential
        )

        if extra_potential is not None:
            V_grav = V_grav + extra_potential

        V_total = V_grav
        if psi is not None and self.simulation.use_self_int:
            V_total = V_total + self.compute_self_interaction_potential(density, psi)
        if self.simulation.sponge_potential is not None:
            V_total = V_total + self.compute_sponge_potential()
        self.total_potential = V_total
        return V_total

    def compute_total_propagator(self, density, psi=None, first_step=False,
                                 last_step=False, time_factor=1,
                                 extra_potential=None, gravity_potential=None):
        """
        Compute propagator from total DYNAMIC potential only.
        Static potential is applied separately via pre-computed propagators.

        Returns:
            Propagator exp(-i * dt * V_dynamic / hbar)
        """
        # Only compute dynamic potentials (gravity, self-int, sponge)
        # Static potential is handled separately
        V_total = self.compute_total_potential(
            psi,
            density,
            include_static=False,
            extra_potential=extra_potential,
            gravity_potential=gravity_potential,
        )

        if first_step or last_step:
            dt = (self.h * time_factor) / 2
        else:
            dt = self.h * time_factor

        propagator = cp.exp((-1j * dt * V_total) / self.simulation.h_bar_tilde, dtype=cp.complex128)
        return propagator

    def solve_poisson(self, density):
        if self.simulation.overwrite_density:
            density = self.simulation.external_density

        density_k = cp.fft.fftn((density - cp.mean(density)).astype(cp.complex128))
        potential_k = (-4 * cp.pi * self.G * density_k) / self._poisson_denominator
        potential_k[self._poisson_zero] = 0.0

        potential = cp.fft.ifftn(potential_k).real.astype(cp.float64)
        return potential

    def compute_force_grids_from_potential(self, potential):
        """
        Compute acceleration grids a = -∇Phi on the simulation grid.
        Returns force components as cp.float64 grids, handling arbitrary dimensions.
        
        Returns:
            tuple: (Fx, Fy, Fz) where missing dimensions are zero arrays
        """
        Phi_k = cp.fft.fftn(potential.astype(cp.complex128))
        
        # Create zero arrays for all three spatial dimensions
        shape = potential.shape
        Fx = cp.zeros(shape, dtype=cp.float64)
        Fy = cp.zeros(shape, dtype=cp.float64)
        Fz = cp.zeros(shape, dtype=cp.float64)
        
        # Only compute forces for dimensions that exist
        if self.dim >= 1:
            Fx = cp.fft.ifftn((-1j) * self.k_space[0] * Phi_k).real.astype(cp.float64)
        
        if self.dim >= 2:
            Fy = cp.fft.ifftn((-1j) * self.k_space[1] * Phi_k).real.astype(cp.float64)
        
        if self.dim >= 3:
            Fz = cp.fft.ifftn((-1j) * self.k_space[2] * Phi_k).real.astype(cp.float64)
        
        return Fx, Fy, Fz
