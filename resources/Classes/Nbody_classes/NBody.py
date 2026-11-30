import warnings

import cupy as cp
import numpy as np


class NBody:
    """
    Generic N-body base class: stores particle data and provides
    deposition, interpolation and leapfrog integration on the simulation grid.
    """

    def __init__(self, simulation, N_particles, total_mass):
        """
        Parameters
        ----------
        simulation : Simulation object
            The main simulation object containing grid info and boundaries.
        N_particles : int
            Number of particles to simulate.
        total_mass : float
            Total mass of all particles.
        """
        if isinstance(N_particles, (bool, np.bool_)) or not isinstance(N_particles, (int, np.integer)) or N_particles < 1:
            raise ValueError(f"N_particles must be a positive integer, got {N_particles!r}")
        if isinstance(total_mass, (bool, np.bool_)) or not np.isscalar(total_mass) or not np.isfinite(total_mass) \
                or total_mass <= 0:
            raise ValueError(f"total_mass must be a finite positive number, got {total_mass!r}")
        if getattr(simulation, "dim", None) != 3:
            raise ValueError(f"NBody supports 3D simulations only, got dim = {getattr(simulation, 'dim', None)!r}")
        sim_N = getattr(simulation, "N", None)
        if isinstance(sim_N, (bool, np.bool_)) or not isinstance(sim_N, (int, np.integer)) or sim_N < 1:
            raise ValueError(f"simulation.N must be a positive integer, got {sim_N!r}")
        boundaries = getattr(simulation, "boundaries", None)
        if boundaries is None or len(boundaries) != 3 or any(
                len(b) != 2 or not np.isfinite(b[0]) or not np.isfinite(b[1]) or not b[1] > b[0] for b in boundaries):
            raise ValueError(f"simulation.boundaries must be three finite (low, high) pairs with high > low, got {boundaries!r}")

        self.simulation = simulation
        self.N = int(N_particles)
        self.m_particle = total_mass / self.N

        # Particle data (N_particles, 3) - stored on GPU with CuPy
        self.positions = cp.zeros((self.N, 3), dtype=cp.float64)
        self.velocities = cp.zeros((self.N, 3), dtype=cp.float64)
        self.name = "baryons"
        self._density_cache = None
        self._density_cache_valid = False

    def invalidate_density_cache(self):
        """Mark the deposited particle density for recomputation."""
        self._density_cache_valid = False



    def _check_potential_grid(self, potential_grid):
        """The potential must be an array of shape (N, N, N), the grid the indices of the interpolation refer to."""
        expected = (self.simulation.N,) * 3
        shape = getattr(potential_grid, "shape", None)
        if shape is None or tuple(shape) != expected:
            raise ValueError(f"potential grid must be an array of shape {expected}, got "
                             f"{type(potential_grid).__name__} with shape {shape}")

    def _check_force_grids(self, force_grids):
        """Three force arrays Fx, Fy, Fz, each of shape (N, N, N). Without the check CuPy advanced indexing would silently
        wrap indices that are out of range for a wrongly sized grid. Only shapes are inspected (no data transfer)."""
        expected = (self.simulation.N,) * 3
        if len(force_grids) != 3:
            raise ValueError(f"force grids must be a tuple/list of exactly 3 arrays (Fx, Fy, Fz), got {len(force_grids)}")
        for name, grid in zip("xyz", force_grids):
            shape = getattr(grid, "shape", None)
            if shape is None or tuple(shape) != expected:
                raise ValueError(f"force grid F{name} must have shape {expected}, got {shape}")

    def _warn_substep_cap(self, requested, window, cap):
        """Rate-limited warning: the first time and then every 100th time the criteria ask for more than `cap` substeps."""
        count = getattr(self, "_substep_cap_hits", 0)
        self._substep_cap_hits = count + 1
        if count % 100 == 0:
            warnings.warn(f"{self.name}: the time-step criteria ask for {requested:.0f} substeps in a window of {window:g}, "
                          f"limited to {cap}; the particles are advanced with a coarser step than requested "
                          f"(occurrence {count + 1}, repeated warnings are suppressed).", RuntimeWarning, stacklevel=3)

    def interpolate_force_from_grid(self, potential_grid):
        """
        Compute forces from a potential grid via FFT, then interpolate them
        to particle positions using trilinear interpolation (CIC style),
        in the same coordinate convention as deposit_to_grid.
        """
        sim = self.simulation
        self._check_potential_grid(potential_grid)
        Nx, Ny, Nz = potential_grid.shape

        (x_min, x_max) = sim.boundaries[0]
        (y_min, y_max) = sim.boundaries[1]
        (z_min, z_max) = sim.boundaries[2]

        dx = (x_max - x_min) / Nx
        dy = (y_max - y_min) / Ny
        dz = (z_max - z_min) / Nz

        # k-vectors (FFT frequencies) – double precision
        kx = 2 * cp.pi * cp.fft.fftfreq(Nx, d=dx)
        ky = 2 * cp.pi * cp.fft.fftfreq(Ny, d=dy)
        kz = 2 * cp.pi * cp.fft.fftfreq(Nz, d=dz)

        # FFT of potential (cast to complex128 for better phase accuracy)
        Phi_k = cp.fft.fftn(potential_grid.astype(cp.complex128))

        fx_k = -1j * kx[:, None, None] * Phi_k
        fy_k = -1j * ky[None, :, None] * Phi_k
        fz_k = -1j * kz[None, None, :] * Phi_k

        Fx_grid = cp.real(cp.fft.ifftn(fx_k)).astype(cp.float64)
        Fy_grid = cp.real(cp.fft.ifftn(fy_k)).astype(cp.float64)
        Fz_grid = cp.real(cp.fft.ifftn(fz_k)).astype(cp.float64)

        # Trilinear interpolate the three components
        return self._interpolate_force_trilinear(Fx_grid, Fy_grid, Fz_grid)

    def integrate_leapfrog(self, force_computer, dt):
        """
        Leapfrog integration with proper force evaluation.

        Parameters:
            force_computer: callable that returns forces (N_particles, 3)
            dt: time step
        """
        self.invalidate_density_cache()

        # Half kick with current forces
        forces = force_computer()
        self.velocities += forces * (dt / 2)

        # Full drift
        self.positions += self.velocities * dt

        # Apply periodic boundary conditions
        for dim in range(3):
            low, high = self.simulation.boundaries[dim]
            width = high - low
            self.positions[:, dim] = ((self.positions[:, dim] - low) % width) + low

        # The positions changed: a density deposited by the first force evaluation is stale now
        self.invalidate_density_cache()

        # Half kick with NEW forces after drift
        forces = force_computer()
        self.velocities += forces * (dt / 2)

    def drift(self, dt, potential_grid, first_step=False, last_step=False):
        """
        Advance the particles over the window dt (a Python scalar or a 0-d CuPy array, may be negative) with DKD
        (Drift-Kick-Drift) substeps and one force evaluation per substep. The force is frozen on the grid for the whole window.

        potential_grid: tuple/list (Fx, Fy, Fz) of force grids of shape (N, N, N), or a potential array of shape (N, N, N).
        The number of substeps follows from the velocity and acceleration criteria evaluated once at the start of the window
        (state dependent, so it is not exactly time reversible), at most 50 (a RuntimeWarning is issued, rate limited,
        when more are requested). Non-finite dt, velocities or accelerations at the start of the window raise;
        values that turn non-finite inside the window are caught at the start of the next one (no reduction per substep).
        """
        dt = float(dt)
        if not np.isfinite(dt):
            raise ValueError(f"drift: dt must be finite, got {dt}")
        window = abs(dt)
        self.invalidate_density_cache()

        if isinstance(potential_grid, (tuple, list)):
            self._check_force_grids(potential_grid)
            Fx_grid, Fy_grid, Fz_grid = potential_grid

            def force_computer():
                return self._interpolate_force_trilinear(Fx_grid, Fy_grid, Fz_grid)
        else:
            self._check_potential_grid(potential_grid)

            def force_computer():
                return self.interpolate_force_from_grid(potential_grid)

        # nothing to do: no time elapses, or the component is empty (e.g. all particles were accreted by sinks)
        if dt == 0.0 or self.positions.shape[0] == 0:
            return

        dx = np.asarray(self.simulation.dx, dtype=np.float64)
        if dx.shape != (3,) or not np.all(np.isfinite(dx)) or np.any(dx <= 0.0):
            raise ValueError(f"drift: invalid grid spacing {self.simulation.dx}")
        min_dx = float(dx.min())

        # --- velocity-based criterion ---
        v_max = float(cp.sqrt(cp.max(cp.sum(self.velocities ** 2, axis=1))))
        if not np.isfinite(v_max):
            raise FloatingPointError(f"drift ({self.name}): non-finite particle velocity at the start of the window")
        v_max = max(v_max, 1e-10)
        dt_vel = 0.25 * (min_dx / v_max)

        # --- acceleration-based criterion ---
        forces = force_computer()
        a_max = float(cp.sqrt(cp.max(cp.sum(forces ** 2, axis=1))))
        if not np.isfinite(a_max):
            raise FloatingPointError(f"drift ({self.name}): non-finite particle acceleration at the start of the window")
        if a_max < 1e-15:
            dt_acc = window                                    # very weak acceleration: it does not limit the step
        else:
            dt_acc = 0.20 * np.sqrt(min_dx / a_max)

        # --- number of substeps (positive window, signed dt_sub) ---
        max_substeps = 50
        requested = max(np.ceil(window / dt_vel), np.ceil(window / dt_acc))
        if requested > max_substeps:
            self._warn_substep_cap(requested, window, max_substeps)
        num_substeps = max(1, int(min(requested, max_substeps)))
        dt_sub = dt / num_substeps

        # --- 6. DKD substep loop: ONLY ONE FORCE EVALUATION PER SUBSTEP ---
        for step_i in range(num_substeps):

            # SPECIAL CASE: First substep needs initial half-drift
            if step_i == 0:
                # Initial half-drift
                self.positions += self.velocities * (dt_sub / 2.0)

                # Periodic wrap
                for dim in range(3):
                    low, high = self.simulation.boundaries[dim]
                    width = high - low
                    self.positions[:, dim] = ((self.positions[:, dim] - low) % width) + low

            # C. Full kick with forces at current position
            forces = force_computer()
            self.velocities += forces * dt_sub

            # D. Full drift (except last substep does half-drift)
            drift_time = dt_sub if step_i < num_substeps - 1 else (dt_sub / 2.0)
            self.positions += self.velocities * drift_time

            # Periodic wrap
            for dim in range(3):
                low, high = self.simulation.boundaries[dim]
                width = high - low
                self.positions[:, dim] = ((self.positions[:, dim] - low) % width) + low

    def deposit_to_grid(self):
        """Deposit with atomic operations via cupyx.scatter_add"""
        import cupyx

        # reuse the CIC density until the particle positions change (users of the cache must invalidate it)
        if self._density_cache_valid and self._density_cache is not None:
            return self._density_cache

        sim = self.simulation
        N = sim.N
        dim = sim.dim

        # 1. Allocate density grid
        shape = (N,) * dim
        rho_grid = cp.zeros(shape, dtype=cp.float64)

        # 2. Boundaries and box sizes
        (x_min, x_max) = sim.boundaries[0]
        (y_min, y_max) = sim.boundaries[1]
        (z_min, z_max) = sim.boundaries[2]

        Lx = x_max - x_min
        Ly = y_max - y_min
        Lz = z_max - z_min

        # 3. Periodic-wrap particle positions into [x_min, x_max), etc.
        px = x_min + cp.mod(self.positions[:, 0] - x_min, Lx)
        py = y_min + cp.mod(self.positions[:, 1] - y_min, Ly)
        pz = z_min + cp.mod(self.positions[:, 2] - z_min, Lz)


        #    rx = (x / BoxSize) * N  → here BoxSize = Lx, but shifted by x_min
        rx = (px - x_min) / Lx * N
        ry = (py - y_min) / Ly * N
        rz = (pz - z_min) / Lz * N

        i0 = cp.floor(rx).astype(cp.int32)
        j0 = cp.floor(ry).astype(cp.int32)
        k0 = cp.floor(rz).astype(cp.int32)

        # fractional offsets inside the cell
        tx = rx - i0
        ty = ry - j0
        tz = rz - k0

        # CIC weights (same as your original code, just expressed like the C++)
        wx0, wx1 = 1.0 - tx, tx
        wy0, wy1 = 1.0 - ty, ty
        wz0, wz1 = 1.0 - tz, tz

        # periodic neighbour indices
        i1 = (i0 + 1) % N
        j1 = (j0 + 1) % N
        k1 = (k0 + 1) % N

        i0 = i0 % N
        j0 = j0 % N
        k0 = k0 % N

        # 5. Mass per volume
        cell_volume = sim.dV
        mass_val = self.m_particle / cell_volume

        # 6. 8 corners and their weights
        corners_weights = [
            (wx0 * wy0 * wz0, i0, j0, k0),
            (wx1 * wy0 * wz0, i1, j0, k0),
            (wx0 * wy1 * wz0, i0, j1, k0),
            (wx1 * wy1 * wz0, i1, j1, k0),
            (wx0 * wy0 * wz1, i0, j0, k1),
            (wx1 * wy0 * wz1, i1, j0, k1),
            (wx0 * wy1 * wz1, i0, j1, k1),
            (wx1 * wy1 * wz1, i1, j1, k1),
        ]

        N_sq = N * N
        rho_flat = rho_grid.ravel()

        # 7. Thread-safe scatter-add onto flattened grid
        for w, ii, jj, kk in corners_weights:
            flat_indices = ii * N_sq + jj * N + kk
            contribution = mass_val * w
            cupyx.scatter_add(rho_flat, flat_indices, contribution)

        self._density_cache = rho_grid
        self._density_cache_valid = True
        return self._density_cache

    def _interpolate_force_trilinear(self, Fx_grid, Fy_grid, Fz_grid):
        """
        Interpolate forces using CIC (matching the deposition scheme).
        """
        sim = self.simulation
        N = sim.N

        (x_min, x_max) = sim.boundaries[0]
        (y_min, y_max) = sim.boundaries[1]
        (z_min, z_max) = sim.boundaries[2]

        Lx = x_max - x_min
        Ly = y_max - y_min
        Lz = z_max - z_min

        # Periodic wrap of particle positions
        px = x_min + cp.mod(self.positions[:, 0] - x_min, Lx)
        py = y_min + cp.mod(self.positions[:, 1] - y_min, Ly)
        pz = z_min + cp.mod(self.positions[:, 2] - z_min, Lz)

        # Normalize to grid units (0..N) as for deposition
        rx = (px - x_min) / Lx * N
        ry = (py - y_min) / Ly * N
        rz = (pz - z_min) / Lz * N

        i0 = cp.floor(rx).astype(cp.int32)
        j0 = cp.floor(ry).astype(cp.int32)
        k0 = cp.floor(rz).astype(cp.int32)

        tx = rx - i0
        ty = ry - j0
        tz = rz - k0

        wx0, wx1 = 1.0 - tx, tx
        wy0, wy1 = 1.0 - ty, ty
        wz0, wz1 = 1.0 - tz, tz

        i1 = (i0 + 1) % N
        j1 = (j0 + 1) % N
        k1 = (k0 + 1) % N

        i0 = i0 % N
        j0 = j0 % N
        k0 = k0 % N

        # Helper to gather values at corners
        def gather(grid, ii, jj, kk):
            return grid[ii, jj, kk]

        # 8 corners for each component
        # Fx
        Fx000 = gather(Fx_grid, i0, j0, k0)
        Fx100 = gather(Fx_grid, i1, j0, k0)
        Fx010 = gather(Fx_grid, i0, j1, k0)
        Fx110 = gather(Fx_grid, i1, j1, k0)
        Fx001 = gather(Fx_grid, i0, j0, k1)
        Fx101 = gather(Fx_grid, i1, j0, k1)
        Fx011 = gather(Fx_grid, i0, j1, k1)
        Fx111 = gather(Fx_grid, i1, j1, k1)

        # Fy
        Fy000 = gather(Fy_grid, i0, j0, k0)
        Fy100 = gather(Fy_grid, i1, j0, k0)
        Fy010 = gather(Fy_grid, i0, j1, k0)
        Fy110 = gather(Fy_grid, i1, j1, k0)
        Fy001 = gather(Fy_grid, i0, j0, k1)
        Fy101 = gather(Fy_grid, i1, j0, k1)
        Fy011 = gather(Fy_grid, i0, j1, k1)
        Fy111 = gather(Fy_grid, i1, j1, k1)

        # Fz
        Fz000 = gather(Fz_grid, i0, j0, k0)
        Fz100 = gather(Fz_grid, i1, j0, k0)
        Fz010 = gather(Fz_grid, i0, j1, k0)
        Fz110 = gather(Fz_grid, i1, j1, k0)
        Fz001 = gather(Fz_grid, i0, j0, k1)
        Fz101 = gather(Fz_grid, i1, j0, k1)
        Fz011 = gather(Fz_grid, i0, j1, k1)
        Fz111 = gather(Fz_grid, i1, j1, k1)

        # Now trilinear interpolation for each component:
        # combine x, then y, then z as in the C++ code
        def trilinear(c000, c100, c010, c110, c001, c101, c011, c111):
            c00 = c000 * (1.0 - tx) + c100 * tx
            c01 = c001 * (1.0 - tx) + c101 * tx
            c10 = c010 * (1.0 - tx) + c110 * tx
            c11 = c011 * (1.0 - tx) + c111 * tx

            c0 = c00 * (1.0 - ty) + c10 * ty
            c1 = c01 * (1.0 - ty) + c11 * ty

            return c0 * (1.0 - tz) + c1 * tz

        Fx_part = trilinear(Fx000, Fx100, Fx010, Fx110, Fx001, Fx101, Fx011, Fx111)
        Fy_part = trilinear(Fy000, Fy100, Fy010, Fy110, Fy001, Fy101, Fy011, Fy111)
        Fz_part = trilinear(Fz000, Fz100, Fz010, Fz110, Fz001, Fz101, Fz011, Fz111)

        forces = cp.zeros((self.N, 3), dtype=cp.float64)
        forces[:, 0] = Fx_part
        forces[:, 1] = Fy_part
        forces[:, 2] = Fz_part

        return forces

    def kinetic_energy(self):
        """
        Default: constant per-particle mass (Baryons-style).
        Override in subclasses with variable particle masses.
        """
        v2 = (self.velocities ** 2).sum(axis=1)  # |v|^2 per particle
        return 0.5 * self.m_particle * v2.sum()

    def compute_rotation_curve(self, nbins=40, center=None, zmax=None, rmax=None,
                               axis=None, mass_fraction=0.5):
        """Return a curve in the component's own frame; weights are masses by default."""
        from resources.Classes.Rotation_Curve_Class import RotationCurves
        rotation = RotationCurves(self.simulation)
        data = rotation.baryon_data(self, center, axis)
        return rotation.calculate(data, nbins, rmax, zmax, mass_fraction)[:4]
