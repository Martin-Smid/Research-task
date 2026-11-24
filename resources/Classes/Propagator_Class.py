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
        self._a_s_code = None  # (a_s in cm, a_s in code length units)
        # Real FFTs: only the half spectrum (last axis N // 2 + 1) is stored and transformed.
        half = self.N // 2 + 1
        k_half = [k[..., :half] for k in self.k_space]
        k_squared = sum(k ** 2 for k in k_half)
        self._poisson_zero = k_squared == 0
        k_squared[self._poisson_zero] = 1.0
        self._poisson_denominator = k_squared.astype(cp.complex128)
        # -1j k_j of the half spectrum for the force grids; the Nyquist wavenumber of the derivative axis is zero (even N),
        # as the real part of the full complex transform has it
        self._force_k = []
        for j in range(self.dim):
            minus_i_k = (-1j) * k_half[j]
            if self.N % 2 == 0:
                index = [slice(None)] * self.dim
                index[j] = self.N // 2
                minus_i_k[tuple(index)] = 0.0
            self._force_k.append(minus_i_k)
        if not self.simulation.use_units:
            self.h_bar_tilde = 1
            self.h_bar = 1
            self.G = 1

    def compute_kinetic_propagator(self,time_factor=1):
        """
        Kinetic propagator exp(-i * h_bar_tilde * (h * time_factor / 2) * k^2) in k-space (split-step Fourier method).

        Parameters:
            time_factor: coefficient of the time step h (1 for order 2)

        Returns:
            cp.ndarray: complex128, shape (N,)*dim
        """
        # Calculate k_squared_sum for the Laplacian operator
        k_squared_sum = cp.zeros_like(self.k_space[0], dtype=cp.float64)
        for k in self.k_space:
            k_squared_sum += k ** 2


        return cp.exp(((-1j * ((self.h*time_factor) / 2) * k_squared_sum )*(self.h_bar_tilde)), dtype=cp.complex128)


    def compute_static_potential_propagator(self, potential_function,time_factor=1):
        """
        Static potential propagator exp(-i * h * time_factor * V / h_bar_tilde) in real space.

        Parameters:
            potential_function: function of the simulation returning V (array broadcastable to the grid, may be complex),
                or None (the result is then an array of ones)
            time_factor: coefficient of the time step h (includes the edge factor 0.5 of a half kick)

        Returns:
            cp.ndarray: complex128, shape of the grid
        """

        if potential_function is not None:
            potential_values = potential_function(self.simulation)
            exponent = -1j * self.h * time_factor * cp.asarray(potential_values) / self.h_bar_tilde
            return cp.exp(exponent, dtype=cp.complex128)
        return cp.ones(self.simulation.grids[0].shape, dtype=cp.complex128)


    def get_self_int_potential(self, density, psi,a_s):
        lambda_param =  (32*cp.pi*a_s*self.simulation.c)/self.simulation.h_bar

        #print(lambda_param)
        psi_squared = psi * psi  # Ψ·Ψ
        #psi_conj_squared = cp.conj(psi) * cp.conj(psi)  # Ψ†·Ψ†
        my_prefactor = lambda_param*self.simulation.h_bar_tilde**2 / (4*self.simulation.c)



        potential =  my_prefactor * (psi_squared+2*density*psi)

        return potential


    def compute_gravity_potential(self, density, use_external=True):
        """Compute gravitational potential only (no propagator). use_external: see solve_poisson."""
        if not self.simulation.use_gravity:
            return cp.zeros_like(density, dtype=cp.float64)

        return self.solve_poisson(density, use_external)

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
            include_static: ignored (the static potential is handled separately)
            extra_potential: optional field added to the gravity potential
            gravity_potential: Optional precomputed shared gravity potential

        Returns:
            Total potential: float64 for gravity only (the same array object as gravity_potential when that is given),
            complex128 as soon as the self-interaction or the sponge is added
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

    def solve_poisson(self, density, use_external=True):
        """
        Periodic Poisson solver (real FFT): Phi_k = -4 pi G (rho - mean)_k / k^2, zero mode set to 0 (Phi has zero mean).

        Returns:
            cp.ndarray: float64, same shape as density. With overwrite_density (add_external_density) the argument is
            ignored and sim.external_density is used instead, unless use_external=False (then the argument is used).
        """
        if use_external and self.simulation.overwrite_density:
            density = self.simulation.external_density

        density_k = cp.fft.rfftn((density - cp.mean(density)).astype(cp.float64))
        potential_k = (-4 * cp.pi * self.G * density_k) / self._poisson_denominator
        potential_k[self._poisson_zero] = 0.0

        return cp.fft.irfftn(potential_k, s=density.shape)

    def compute_force_grids_from_potential(self, potential):
        """
        Compute acceleration grids a = -∇Phi on the simulation grid by spectral differentiation.

        Returns:
            tuple: (Fx, Fy, Fz) float64 grids; components with index >= dim are zero arrays
        """
        Phi_k = cp.fft.rfftn(potential.astype(cp.float64))

        # Differentiate along the axes that exist; the remaining components are zero arrays
        forces = [cp.fft.irfftn(minus_i_k * Phi_k, s=potential.shape) for minus_i_k in self._force_k]
        forces += [cp.zeros(potential.shape, dtype=cp.float64) for _ in range(3 - len(forces))]
        return tuple(forces)
