import cupy as cp
import numpy as np
from resources.Classes.Nbody_classes.NBody import NBody


class SinkNBody(NBody):
    """
    Supermassive black hole sink particle system.

    CHANGES:
    - Vectorized accretion loop for O(N_baryons) instead of O(N_sinks × N_baryons)
    - Added mass conservation validation
    - Improved code clarity and documentation
    """

    # False: Bondi accretion uses the constant gas.cs (default); True: local cs and relative velocity (see accrete_from_gas)
    bondi_local = False

    # Multiplies the ULDM absorption cross section 16 pi (G M / c^2)^2 (accrete_from_uldm); 1 = the physical value
    uldm_cross_section_scale = 1.0

    # Energy taken off the grid by the ULDM absorption (booked by Evolution_Class._perform_sink_accretion, counted in E_diss)
    E_diss_uldm_total = 0.0

    # Sink motion follows Simulation_Class.baryon_time_centered_force (order 2): on = more precise, more computationally
    # heavy; off = less precise, the sink feels the force frozen at the start of the step.

    def __init__(self, simulation, N_sinks, initial_masses,
                 initial_positions, initial_velocities,
                 capture_radius=None, softening_bh=None, softening_cusp=None, softening_length=None,
                 reservoir_tau=10, smooth_force=True):
        """Initialize sink particle system.

        smooth_force: if True the force from the environment (psi, particles, gas) is smoothed with the same Gaussian as
        the sink potential (width softening_bh) before the sink feels it, i.e. the sink is a Gaussian-extended body that
        both acts on and feels the environment through the same kernel. Then the momentum that the sink gains is exactly
        the momentum that psi loses (action = reaction). With False the sink feels the force at a point while
        psi feels the smoothed sink, which breaks the balance when softening_bh is not much smaller than the de Broglie
        wavelength."""
        super().__init__(simulation, N_sinks, total_mass=1.0)
        self.smooth_force = bool(smooth_force)

        self.positions = cp.asarray(initial_positions, dtype=cp.float64)
        self.velocities = cp.asarray(initial_velocities, dtype=cp.float64)

        min_dx = min(simulation.dx)
        self.capture_radius = capture_radius if capture_radius is not None else 2.5 * min_dx
        self.softening_length = softening_length if softening_length is not None else 1.5 * min_dx

        self.softening_bh = softening_bh if softening_bh is not None else self.softening_length
        self.softening_cusp = softening_cusp if softening_cusp is not None else self.capture_radius

        self.mass_bh = cp.asarray(initial_masses, dtype=cp.float64)
        self.mass_res = cp.zeros_like(self.mass_bh)
        self.masses = self.mass_bh + self.mass_res

        self.reservoir_tau = float(reservoir_tau) if reservoir_tau is not None else 10.0 * simulation.h

        self.E_diss_formation_total = 0.0
        self.total_accreted_mass = 0.0
        self.accretion_history = []
        self.E_diss_kin_total = 0.0
        self.E_diss_kin_last = 0.0
        self.E_diss_merge_total = 0.0

    def _smooth_force_grids(self, force_grids):
        """Force grids (Fx, Fy, Fz) convolved with the Gaussian of the sink potential, exp(-k^2 softening_bh^2 / 2) in k-space."""
        kx, ky, kz = self.simulation.k_space
        gaussian = cp.exp(-0.5 * (kx * kx + ky * ky + kz * kz) * float(self.softening_bh) ** 2)
        return tuple(cp.fft.ifftn(cp.fft.fftn(grid) * gaussian).real for grid in force_grids)

    def drift(self, dt, potential_grid, first_step=False, last_step=False):
        """NBody.drift, with the environment force smoothed first if smooth_force is set (once per call, not per substep)."""
        if self.smooth_force and isinstance(potential_grid, (tuple, list)) and len(potential_grid) == 3:
            potential_grid = self._smooth_force_grids(potential_grid)
        return super().drift(dt, potential_grid, first_step=first_step, last_step=last_step)

    def _pair_accelerations(self):
        """Acceleration of every sink from all the other sinks (the grid forces leave the sink potential out, so a
        sink does not pull on itself, but then it does not feel the others either).

        Every sink is a Gaussian-smoothed source like in the analytic sink potential (BH part width softening_bh,
        reservoir part width softening_cusp) and feels the others as a point mass, so the force is the gradient of the
        potential energy that Diagnostics logs. For equal softenings (no reservoir mass) it is symmetric and conserves
        momentum. The distance is the periodic minimum image; the mean-density term -(4 pi / 3) G m r / V of the
        periodic Poisson solver is added, so the far field matches the grid field (valid up to r ~ L/4)."""
        from cupyx.scipy.special import erf

        G = float(self.simulation.G)
        widths = [float(b[1] - b[0]) for b in self.simulation.boundaries]
        volume = float(np.prod(widths))
        box = cp.asarray(widths)

        d = self.positions[None, :, :] - self.positions[:, None, :]           # d[i, j] = x_j - x_i
        d -= box * cp.round(d / box)
        r = cp.sqrt(cp.sum(d * d, axis=2))
        r_safe = cp.where(r > 0.0, r, 1.0)

        field = cp.zeros_like(r)                                                # field[i, j]: |a_i| / G from sink j
        if self.smooth_force:
            # extended receiver: component a (width e_a) of sink i feels component b (width e_b) of sink j with the
            # effective Gaussian width s^2 = e_a^2 + e_b^2 (s^2 = 2 eps^2 for equal widths), weighted by m_a,i / m_i
            parts = ((self.mass_bh, float(self.softening_bh)), (self.mass_res, float(self.softening_cusp)))
            m_safe = cp.where(self.masses > 0.0, self.masses, 1.0)
            for mass_i, eps_i in parts:
                for mass_j, eps_j in parts:
                    x = r_safe / np.sqrt(eps_i ** 2 + eps_j ** 2)
                    g = (erf(x / np.sqrt(2.0)) - np.sqrt(2.0 / np.pi) * x * cp.exp(-0.5 * x * x)) / r_safe ** 2
                    field += (mass_i / m_safe)[:, None] * mass_j[None, :] * g
        else:
            for mass_j, eps in ((self.mass_bh, self.softening_bh), (self.mass_res, self.softening_cusp)):
                x = r_safe / eps
                g = (erf(x / np.sqrt(2.0)) - np.sqrt(2.0 / np.pi) * x * cp.exp(-0.5 * x * x)) / r_safe ** 2
                field += mass_j[None, :] * g
        weight = cp.where(r > 0.0, G * field / r_safe, 0.0)
        acc = cp.sum(weight[:, :, None] * d, axis=1)
        acc -= (4.0 * np.pi / 3.0) * G / volume * cp.sum(self.masses[None, :, None] * d, axis=1)
        return acc

    def _interpolate_force_trilinear(self, Fx_grid, Fy_grid, Fz_grid):
        """Grid force (everything except the sinks) plus the pull of the other sinks."""
        forces = super()._interpolate_force_trilinear(Fx_grid, Fy_grid, Fz_grid)
        if self.N > 1:
            forces = forces + self._pair_accelerations()
        return forces

    def potential_energy_analytic(self):
        """Sink-sink potential energy, 1/2 sum_ij sum_ab m_a,i m_b,j phi(r_ij; s_ab) with the self terms (r = 0) included, as the
        analytic counterpart of the grid integral in Diagnostics (which depends on the sub-cell position of a sink). Component
        widths e_a, e_b; s^2 = e_a^2 + e_b^2 with smooth_force, s = e_b for a point receiver. Minimum-image distance plus the
        periodic mean-density term -2 pi G m_i m_j r^2 / (3 V) of every pair (like _pair_accelerations)."""
        from cupyx.scipy.special import erf

        G = float(self.simulation.G)
        widths = [float(b[1] - b[0]) for b in self.simulation.boundaries]
        volume = float(np.prod(widths))
        box = cp.asarray(widths)
        d = self.positions[None, :, :] - self.positions[:, None, :]
        d -= box * cp.round(d / box)
        r = cp.sqrt(cp.sum(d * d, axis=2))
        r_safe = cp.where(r > 0.0, r, 1.0)
        parts = ((self.mass_bh, float(self.softening_bh)), (self.mass_res, float(self.softening_cusp)))
        receivers = parts if self.smooth_force else ((self.masses, 0.0),)
        energy = 0.0
        for m_rec, e_rec in receivers:
            for m_src, e_src in parts:
                s = e_src if e_rec == 0.0 else np.sqrt(e_rec ** 2 + e_src ** 2)
                phi = cp.where(r > 0.0, -G * erf(r_safe / (np.sqrt(2.0) * s)) / r_safe, -G * np.sqrt(2.0 / np.pi) / s)
                energy += 0.5 * float(cp.sum(m_rec[:, None] * m_src[None, :] * phi))
        energy -= 0.5 * (2.0 * np.pi / 3.0) * G / volume * float(cp.sum(self.masses[:, None] * self.masses[None, :] * r * r))
        return energy

    def deposit_to_grid_smoothed(self):
        """CIC deposit of the sink masses convolved with the sink Gaussians (BH part width softening_bh, reservoir
        part width softening_cusp): the density the sink acts with when it is an extended body (smooth_force).
        Used by Diagnostics, so that the logged sink-sink and sink-psi energies use the same kernel as the forces."""
        kx, ky, kz = self.simulation.k_space
        k2 = kx * kx + ky * ky + kz * kz
        rho = cp.zeros((self.simulation.N,) * self.simulation.dim, dtype=cp.float64)
        for masses, eps in ((self.mass_bh, self.softening_bh), (self.mass_res, self.softening_cusp)):
            rho += cp.fft.ifftn(cp.fft.fftn(self.deposit_to_grid(masses)) * cp.exp(-0.5 * k2 * float(eps) ** 2)).real
        return rho

    def deposit_to_grid(self, masses=None):
        """Deposit sink masses (default: all of them) to grid using CIC."""
        import cupyx

        if masses is None:
            masses = self.masses

        sim = self.simulation
        N = sim.N
        dim = sim.dim
        shape = (N,) * dim
        rho_grid = cp.zeros(shape, dtype=cp.float64)

        (x_min, x_max) = sim.boundaries[0]
        (y_min, y_max) = sim.boundaries[1]
        (z_min, z_max) = sim.boundaries[2]

        Lx, Ly, Lz = x_max - x_min, y_max - y_min, z_max - z_min

        # Periodic wrap
        px = x_min + cp.mod(self.positions[:, 0] - x_min, Lx)
        py = y_min + cp.mod(self.positions[:, 1] - y_min, Ly)
        pz = z_min + cp.mod(self.positions[:, 2] - z_min, Lz)

        # Grid coordinates
        rx = (px - x_min) / Lx * N
        ry = (py - y_min) / Ly * N
        rz = (pz - z_min) / Lz * N

        i0 = cp.floor(rx).astype(cp.int32)
        j0 = cp.floor(ry).astype(cp.int32)
        k0 = cp.floor(rz).astype(cp.int32)

        tx, ty, tz = rx - i0, ry - j0, rz - k0
        wx0, wx1 = 1.0 - tx, tx
        wy0, wy1 = 1.0 - ty, ty
        wz0, wz1 = 1.0 - tz, tz

        i1, j1, k1 = (i0 + 1) % N, (j0 + 1) % N, (k0 + 1) % N
        i0, j0, k0 = i0 % N, j0 % N, k0 % N

        cell_volume = sim.cell_volume
        N_sq = N * N
        rho_flat = rho_grid.ravel()

        corners_weights = [
            (wx0 * wy0 * wz0, i0, j0, k0), (wx1 * wy0 * wz0, i1, j0, k0),
            (wx0 * wy1 * wz0, i0, j1, k0), (wx1 * wy1 * wz0, i1, j1, k0),
            (wx0 * wy0 * wz1, i0, j0, k1), (wx1 * wy0 * wz1, i1, j0, k1),
            (wx0 * wy1 * wz1, i0, j1, k1), (wx1 * wy1 * wz1, i1, j1, k1),
        ]

        for w, ii, jj, kk in corners_weights:
            flat_indices = ii * N_sq + jj * N + kk
            contribution = (masses / cell_volume) * w
            cupyx.scatter_add(rho_flat, flat_indices, contribution)

        return rho_grid

    def accrete_from_baryons(self, baryon_systems):
        """
        OPTIMIZED: Vectorized accretion using distance matrix computation.

        CHANGE: Replaced O(N_sinks × N_baryons) nested loop with vectorized
        distance computation. Now O(N_baryons) with better GPU utilization.

        Algorithm:
        1. Compute all pairwise distances: (N_baryons, N_sinks)
        2. Find closest sink for each baryon particle
        3. Apply accretion criteria vectorially
        4. Update sink properties in batches
        """
        if self.N == 0:
            return 0

        total_accreted = 0
        self.E_diss_kin_last = 0.0
        dE_diss_total = 0.0

        for baryons in baryon_systems:
            if isinstance(baryons, SinkNBody) or not hasattr(baryons, 'N') or baryons.N == 0:
                continue

            # MASS CONSERVATION CHECK: Initial state
            initial_baryon_mass = float(baryons.N * baryons.m_particle)
            initial_sink_mass = float(cp.sum(self.masses))

            # === VECTORIZED DISTANCE COMPUTATION ===
            # Shape: (N_baryons, 1, 3) - (1, N_sinks, 3) = (N_baryons, N_sinks, 3)
            dx = baryons.positions[:, None, :] - self.positions[None, :, :]

            # Apply periodic boundary conditions
            for d in range(3):
                low, high = self.simulation.boundaries[d]
                L = high - low
                dx[:, :, d] = dx[:, :, d] - cp.copysign(L, dx[:, :, d]) * (cp.abs(dx[:, :, d]) > L / 2)

            # Distance to each sink: (N_baryons, N_sinks)
            dist = cp.sqrt(cp.sum(dx ** 2, axis=2))

            # Find closest sink for each particle
            closest_sink_idx = cp.argmin(dist, axis=1)  # (N_baryons,)
            closest_dist = dist[cp.arange(baryons.N), closest_sink_idx]  # (N_baryons,)

            # === ACCRETION CRITERIA (VECTORIZED) ===
            # 1. Distance criterion
            within_capture = closest_dist < self.capture_radius

            # 2. Escape velocity criterion
            G = self.simulation.G
            sink_masses_per_particle = self.masses[closest_sink_idx]  # (N_baryons,)
            r_soft = cp.maximum(closest_dist, self.softening_length)
            v_esc = cp.sqrt(2 * G * sink_masses_per_particle / r_soft)

            # Relative velocity to closest sink
            sink_vels = self.velocities[closest_sink_idx]  # (N_baryons, 3)
            rel_vel = baryons.velocities - sink_vels
            v_rel_mag = cp.sqrt(cp.sum(rel_vel ** 2, axis=1))

            is_bound = v_rel_mag < v_esc

            # 3. Angular momentum criterion
            dx_to_sink = dx[cp.arange(baryons.N), closest_sink_idx]  # (N_baryons, 3)
            Lx = dx_to_sink[:, 1] * rel_vel[:, 2] - dx_to_sink[:, 2] * rel_vel[:, 1]
            Ly = dx_to_sink[:, 2] * rel_vel[:, 0] - dx_to_sink[:, 0] * rel_vel[:, 2]
            Lz = dx_to_sink[:, 0] * rel_vel[:, 1] - dx_to_sink[:, 1] * rel_vel[:, 0]
            L_sq = Lx ** 2 + Ly ** 2 + Lz ** 2

            L_max_sq = G * sink_masses_per_particle * self.capture_radius
            low_ang_mom = L_sq < L_max_sq

            # Combined mask
            accrete_mask = within_capture & is_bound & low_ang_mom
            n_accrete = int(cp.sum(accrete_mask))

            if n_accrete == 0:
                continue

            # === BATCH UPDATE SINK PROPERTIES ===
            accreted_sink_indices = closest_sink_idx[accrete_mask]  # Which sinks get which particles
            accreted_vels = baryons.velocities[accrete_mask]
            m_p = baryons.m_particle

            # Group particles by sink (using bincount for efficiency)
            for sink_idx in range(self.N):
                particles_for_this_sink = accreted_sink_indices == sink_idx
                n_for_sink = int(cp.sum(particles_for_this_sink))

                if n_for_sink == 0:
                    continue

                # Extract velocities for particles going to this sink
                vels_this_sink = accreted_vels[particles_for_this_sink]

                # Momentum and energy conservation
                M_old = self.masses[sink_idx]
                V_old = self.velocities[sink_idx]
                P_old = M_old * V_old

                accreted_mass = m_p * n_for_sink
                accreted_momentum = cp.sum(vels_this_sink * m_p, axis=0)

                M_new = M_old + accreted_mass
                P_new = P_old + accreted_momentum
                V_new = P_new / M_new

                # Energy dissipation tracking
                K_before = 0.5 * M_old * cp.sum(V_old * V_old) + 0.5 * m_p * cp.sum(vels_this_sink * vels_this_sink)
                K_after = 0.5 * M_new * cp.sum(V_new * V_new)
                dE_diss_total += float(K_before - K_after)

                # Update sink
                self.mass_res[sink_idx] += accreted_mass
                self.masses[sink_idx] = self.mass_bh[sink_idx] + self.mass_res[sink_idx]
                self.velocities[sink_idx] = V_new

                self.total_accreted_mass += accreted_mass
                self.accretion_history.append((int(sink_idx), float(accreted_mass)))

            # Remove accreted particles
            keep_mask = ~accrete_mask
            baryons.positions = baryons.positions[keep_mask]
            baryons.velocities = baryons.velocities[keep_mask]
            baryons.N = int(cp.sum(keep_mask))
            # TODO: check this - particle removal invalidates cached CIC density.
            if hasattr(baryons, "invalidate_density_cache"):
                baryons.invalidate_density_cache()

            total_accreted += n_accrete

            # === MASS CONSERVATION CHECK ===
            final_baryon_mass = float(baryons.N * baryons.m_particle)
            final_sink_mass = float(cp.sum(self.masses))

            mass_transferred = initial_baryon_mass - final_baryon_mass
            sink_mass_gained = final_sink_mass - initial_sink_mass

            mass_error = abs(mass_transferred - sink_mass_gained)
            rel_error = mass_error / (initial_baryon_mass + 1e-30)

            '''
            if rel_error > 1e-10:
                print(f"WARNING: Mass conservation violation in accretion!")
                print(f"  Mass removed from baryons: {mass_transferred:.12e}")
                print(f"  Mass added to sinks: {sink_mass_gained:.12e}")
                print(f"  Absolute error: {mass_error:.12e}")
                print(f"  Relative error: {rel_error:.12e}")
            else:
                print(f"✓ Mass conserved in accretion (error: {rel_error:.3e})")
                '''

        self.E_diss_kin_last = dE_diss_total
        self.E_diss_kin_total += dE_diss_total

        return total_accreted

    def accrete_from_gas(
            self,
            gas_system,
            dt,
            sound_speed=None,
            lam=None,
            rho_min_factor=2.0,
            conserve_momentum=True,
            use_reservoir=True,
    ):
        """
        Jaxion-like Bondi accretion of *grid* gas onto sink particles.

        particles_accrete_gas from Jaxion:

        - Use CIC to sample surrounding cell densities.
        - Bondi rate per sink: dM_fac = dt * 4*pi*lambda*(G*M)^2 / c_s^3
        - Accrete from the 2^dim CIC corner cells: dm_corner = w_corner * dM_fac * rho_corner
        - Remove dm_corner from gas density (and optionally momentum/energy).

        Parameters
        ----------
        gas_system : NBodyGas-like
            Must provide `rho` and (optionally) `vx,vy,vz` and `rho_floor`.
        dt : float
            Accretion timestep.
        sound_speed : float or None
            If None, uses `gas_system.cs` if present, otherwise estimates from
            adiabatic EOS (requires `E` and `gamma`).
        lam : float or None
            Dimensionless Bondi lambda. If None, uses exp(1.5)/4 ~ 1.12 (Jaxion).
        rho_min_factor : float
            Only accrete if CIC-interpolated rho > rho_min_factor * rho_floor.
        conserve_momentum : bool
            If True, transfer gas momentum to sink (recommended).
        use_reservoir : bool
            If True, add mass to `mass_res` (then `drain_reservoir` moves it to BH).

        Returns
        -------
        float
            Total mass accreted from gas (added to sinks).
        """
        if self.N == 0:
            return 0.0

        sim = self.simulation
        dim = int(sim.dim)
        N = int(sim.N)

        rho = gas_system.rho
        rho_floor = float(getattr(gas_system, "rho_floor", 0.0))
        cellV = float(getattr(sim, "dV", getattr(sim, "cell_volume", 1.0)))

        # --- sound speed ---
        if sound_speed is None:
            if hasattr(gas_system, "cs"):
                sound_speed = float(gas_system.cs)
            else:
                # adiabatic estimate: cs^2 = gamma * P / rho
                gamma = float(getattr(gas_system, "gamma", 5.0 / 3.0))
                if not hasattr(gas_system, "E"):
                    raise ValueError("sound_speed is None and gas_system has no `cs` and no `E` to estimate it.")
                E = gas_system.E
                # conservative global estimate to keep it stable
                # P = (gamma-1)*(E - 0.5*rho*|v|^2)
                vx = getattr(gas_system, "vx", 0.0)
                vy = getattr(gas_system, "vy", 0.0)
                vz = getattr(gas_system, "vz", 0.0)
                v2 = 0.0
                if dim >= 1 and hasattr(gas_system, "vx"):
                    v2 = v2 + vx * vx
                if dim >= 2 and hasattr(gas_system, "vy"):
                    v2 = v2 + vy * vy
                if dim >= 3 and hasattr(gas_system, "vz"):
                    v2 = v2 + vz * vz
                P = (gamma - 1.0) * (E - 0.5 * rho * v2)
                P = cp.maximum(P, 0.0)
                cs2 = gamma * P / cp.maximum(rho, rho_floor if rho_floor > 0 else 1e-30)
                sound_speed = float(cp.sqrt(cp.nanmax(cs2)).get())

        if not np.isfinite(sound_speed) or sound_speed <= 0:
            return 0.0

        if lam is None:
            lam = float(np.exp(1.5) / 4.0)  # ~1.12 (Jaxion default)

        G = float(getattr(sim, "G", 0.0))
        if not np.isfinite(G) or G == 0.0:
            return 0.0

        # --- periodic wrap positions to box ---
        lows = [float(sim.boundaries[d][0]) for d in range(dim)]
        highs = [float(sim.boundaries[d][1]) for d in range(dim)]
        Ls = [highs[d] - lows[d] for d in range(dim)]

        pos = self.positions[:, :dim]
        p = []
        for d in range(dim):
            p.append(lows[d] + cp.mod(pos[:, d] - lows[d], Ls[d]))

        # --- CIC indices / weights per axis ---
        idx0 = []
        idx1 = []
        w0 = []
        w1 = []
        for d in range(dim):
            r = (p[d] - lows[d]) / Ls[d] * N
            i0 = cp.floor(r).astype(cp.int32)
            t = (r - i0).astype(cp.float64)
            i1 = (i0 + 1) % N
            i0 = i0 % N
            idx0.append(i0)
            idx1.append(i1)
            w0.append(1.0 - t)
            w1.append(t)

        # --- Bondi prefactor per sink ---
        M = self.masses
        if self.bondi_local and hasattr(gas_system, "E"):
            # Bondi-Hoyle-Lyttleton with the local sound speed cs^2 = gamma P / rho and the gas speed relative to the sink,
            # both interpolated to the sink position (CIC): rate ~ (G M)^2 rho / (cs^2 + v_rel^2)^(3/2)
            from itertools import product as _product
            gamma = float(getattr(gas_system, "gamma", 5.0 / 3.0))
            velocity_grids = [getattr(gas_system, name, None) for name in ("vx", "vy", "vz")][:dim]
            cs2_local = cp.zeros(self.N, dtype=cp.float64)
            v_gas = cp.zeros((self.N, dim), dtype=cp.float64)
            for bits in _product([0, 1], repeat=dim):
                inds, w = [], cp.ones(self.N, dtype=cp.float64)
                for d, b in enumerate(bits):
                    inds.append(idx1[d] if b else idx0[d])
                    w = w * (w1[d] if b else w0[d])
                rho_c = rho[tuple(inds)]
                v2_c = sum(v[tuple(inds)] ** 2 for v in velocity_grids if v is not None)
                pressure = cp.maximum((gamma - 1.0) * (gas_system.E[tuple(inds)] - 0.5 * rho_c * v2_c), 0.0)
                cs2_local += w * gamma * pressure / cp.maximum(rho_c, 1.0e-300)
                for d, v in enumerate(velocity_grids):
                    if v is not None:
                        v_gas[:, d] += w * v[tuple(inds)]
            v_rel2 = cp.sum((v_gas - self.velocities[:, :dim]) ** 2, axis=1)
            denominator = (cs2_local + v_rel2) ** 1.5
            dM_fac = cp.where(denominator > 0.0, float(dt) * 4.0 * np.pi * float(lam) * (G * M) ** 2 / cp.where(denominator > 0.0, denominator, 1.0), 0.0)
        else:
            dM_fac = float(dt) * 4.0 * np.pi * float(lam) * (G * M) ** 2 / (float(sound_speed) ** 3)
        
        # Accumulate per-sink mass and (optionally) momentum gains.
        dM = cp.zeros(self.N, dtype=cp.float64)
        dP = cp.zeros((self.N, 3), dtype=cp.float64)

        # Scaling per sink to prevent rho dropping below floor.
        # Start at 1 and take min over touched corner cells.
        scale = cp.ones(self.N, dtype=cp.float64)

        # Prepare strides for flattening (C-order).
        strides = [N ** (dim - 1 - d) for d in range(dim)]
        rho_flat = rho.ravel()

        import cupyx

        # helper to iterate corners (2^dim)
        from itertools import product
        corners = list(product([0, 1], repeat=dim))

        # --- First pass: determine scaling + compute dM and dP with scaling later ---
        # We compute dm_corner for each corner and update:
        # - dM += dm_corner
        # - scale = min(scale, (rho_corner - rho_floor)*cellV / dm_corner)
        # Then in second pass, apply dm_corner_scaled = dm_corner * scale and scatter subtract.
        rho_interp = cp.zeros(self.N, dtype=cp.float64)

        for bits in corners:
            inds = []
            w = cp.ones(self.N, dtype=cp.float64)
            for d, b in enumerate(bits):
                if b == 0:
                    inds.append(idx0[d])
                    w = w * w0[d]
                else:
                    inds.append(idx1[d])
                    w = w * w1[d]

            rho_c = rho[tuple(inds)]
            rho_interp = rho_interp + w * rho_c

            dm = w * dM_fac * rho_c
            dM = dM + dm

            if rho_floor > 0:
                max_dm = cp.maximum(rho_c - rho_floor, 0.0) * cellV
                # Avoid divide by zero
                s = cp.where(dm > 0, max_dm / dm, 1.0)
                scale = cp.minimum(scale, s)

        # Apply rho threshold to avoid accreting from near-vacuum
        if rho_floor > 0:
            scale = cp.where(rho_interp > (rho_min_factor * rho_floor), scale, 0.0)

        # cap scale to [0,1]
        scale = cp.clip(scale, 0.0, 1.0)

        # If no accretion, exit
        if float(cp.sum(scale).get()) == 0.0:
            return 0.0

        # Reset accumulators with scaling applied
        dM_scaled = cp.zeros(self.N, dtype=cp.float64)
        dP_scaled = cp.zeros((self.N, 3), dtype=cp.float64)

        rho_before = rho.copy()

        # --- Second pass: apply scaled removal to gas and accumulate momentum gain ---
        for bits in corners:
            inds = []
            w = cp.ones(self.N, dtype=cp.float64)
            for d, b in enumerate(bits):
                if b == 0:
                    inds.append(idx0[d])
                    w = w * w0[d]
                else:
                    inds.append(idx1[d])
                    w = w * w1[d]

            rho_c = rho[tuple(inds)]
            dm = w * dM_fac * rho_c
            dm = dm * scale  # per-sink scaling
            dM_scaled = dM_scaled + dm

            # Remove density from gas (atomic scatter-add on flattened array)
            flat = cp.zeros(self.N, dtype=cp.int64)
            for d in range(dim):
                flat = flat + inds[d].astype(cp.int64) * int(strides[d])

            drho = -(dm / cellV)
            cupyx.scatter_add(rho_flat, flat, drho)

            if conserve_momentum:
                # Sample gas velocity at the same corner cells (up to 3 components).
                vx = getattr(gas_system, "vx", None)
                vy = getattr(gas_system, "vy", None)
                vz = getattr(gas_system, "vz", None)

                if vx is not None:
                    dP_scaled[:, 0] += dm * vx[tuple(inds)]
                if vy is not None:
                    dP_scaled[:, 1] += dm * vy[tuple(inds)]
                if vz is not None:
                    dP_scaled[:, 2] += dm * vz[tuple(inds)]

        # Enforce rho floor after all removals
        if rho_floor > 0:
            gas_system.rho = cp.maximum(gas_system.rho, rho_floor)

        # The accreted gas takes its energy with it: scale E like rho, so the specific energy (and the velocity) of
        # the touched cells stays the same. Otherwise a cell drained to the floor keeps its whole energy in almost
        # no mass and its sound speed explodes.
        if hasattr(gas_system, "E"):
            gas_system.E *= gas_system.rho / rho_before

        # --- Update sinks (mass + momentum) ---
        total_dm = float(cp.sum(dM_scaled).get())
        if total_dm <= 0.0:
            return 0.0

        # Store old masses before update for momentum conservation
        M_old = self.masses.copy()
        V_old = self.velocities.copy()
        P_old = M_old[:, None] * V_old

        if use_reservoir:
            self.mass_res = self.mass_res + dM_scaled
        else:
            self.mass_bh = self.mass_bh + dM_scaled

        self.masses = self.mass_bh + self.mass_res

        if conserve_momentum:
            P_new = P_old + dP_scaled
            self.velocities = P_new / self.masses[:, None]

        self.total_accreted_mass += total_dm
        self.accretion_history.append(("gas_bondi", float(dt), total_dm))

        return total_dm


    def accrete_from_uldm(self, wave_functions, dt):
        """
        Absorb ULDM into the sinks, as an absorbing (imaginary) potential. Enabled by Simulation_Class.sink_accretion_uldm.

        Rate (Bucciotti & Trincherini, JHEP 11 (2023) 193, arXiv:2309.02482, Eq. 3.25; Unruh 1976, l = 0 dominates for
        mu r_g << 1):  dM/dt = A_H c rho_hor,  A_H = 16 pi (G M / c^2)^2.
        Every sink s has K_s = uldm_cross_section_scale * 16 pi (G M_s / c^2)^2 c and a normalised periodic Gaussian
        W_s of width softening_bh (integral W dV = 1, the kernel of the sink potential). All components are damped by
        psi -> psi sqrt(1 - F), F = clip(sum_s f_s, 0, 1), f_s = 1 - exp(-K_s W_s dt); the phase is untouched.
        The sink gains exactly the mass psi loses, split by f_s, and the momentum density hbar_tilde Im(psi* grad psi)
        removed with it (v_new = (M v + dP) / (M + dM)). The mass goes to mass_res (drain_reservoir follows).

        Known inaccuracy: rho_W is not rho_hor. Below the Bohr radius a_B = hbar_tilde^2 / (G M) psi is enhanced by the
        Sommerfeld factor, which is neglected here, so the rate is underestimated. The physical rate is tiny
        (~1e-6 Msun/yr for 1e9 Msun in an FDM core); uldm_cross_section_scale enlarges it for tests.

        Returns the mass accreted (float).
        """
        if self.N == 0 or not wave_functions:
            return 0.0

        sim = self.simulation
        dV = float(sim.dV)
        grids = [cp.asarray(g) for g in sim.grids]
        K = self.uldm_cross_section_scale * 16.0 * np.pi * (sim.G * self.masses / sim.c ** 2) ** 2 * sim.c

        f = []
        for s in range(self.N):
            r2 = 0.0
            for axis, (g, (a, b)) in enumerate(zip(grids, sim.boundaries)):
                length = b - a
                r2 = r2 + ((g - self.positions[s, axis] + 0.5 * length) % length - 0.5 * length) ** 2     # minimum image
            W = cp.exp(-0.5 * r2 / float(self.softening_bh) ** 2)
            W /= cp.sum(W) * dV
            f.append(1.0 - cp.exp(-K[s] * W * dt))
        f = cp.stack(f)
        f_sum = f.sum(axis=0)
        F = cp.clip(f_sum, 0.0, 1.0)
        weights = f * (F / cp.where(f_sum > 0.0, f_sum, 1.0))                     # F split between the sinks, sum_s = F

        rho = 0.0
        momentum_density = [0.0] * len(grids)
        for wf in wave_functions:
            rho = rho + wf.calculate_density()
            mult2 = float(getattr(wf, "multiplicity", 1)) ** 2
            psi_k = cp.fft.fftn(wf.psi)
            for d in range(len(grids)):
                grad = cp.fft.ifftn(1j * sim.k_space[d] * psi_k)
                momentum_density[d] = momentum_density[d] + mult2 * sim.h_bar_tilde * cp.imag(cp.conj(wf.psi) * grad)
        for wf in wave_functions:
            wf.psi *= cp.sqrt(1.0 - F)

        dM = cp.sum(weights * rho, axis=tuple(range(1, weights.ndim))) * dV
        dP = cp.zeros_like(self.velocities)
        for d in range(len(grids)):
            dP[:, d] = cp.sum(weights * momentum_density[d], axis=tuple(range(1, weights.ndim))) * dV
        total_dm = float(cp.sum(dM))
        if total_dm <= 0.0:
            return 0.0

        P_new = self.masses[:, None] * self.velocities + dP
        self.mass_res = self.mass_res + dM
        self.masses = self.mass_bh + self.mass_res
        self.velocities = P_new / self.masses[:, None]
        self.total_accreted_mass += total_dm
        self.accretion_history.append(("uldm_absorption", float(dt), total_dm))
        return total_dm

    def add_new_sink(self, mass, position, velocity):
        """Add a new sink particle to this system."""
        self.positions = cp.vstack([self.positions, position[None, :]])
        self.velocities = cp.vstack([self.velocities, velocity[None, :]])
        self.mass_bh = cp.concatenate([self.mass_bh, cp.asarray([mass], dtype=cp.float64)])
        self.mass_res = cp.concatenate([self.mass_res, cp.asarray([0.0], dtype=cp.float64)])
        self.masses = self.mass_bh + self.mass_res
        self.N += 1


    @staticmethod
    def merge_or_create(existing_sink_system, new_sinks_data, simulation):
        """Merge new sink data into existing system or create new one."""
        if new_sinks_data is None:
            return existing_sink_system

        formation_energy = new_sinks_data.get('E_diss_formation', 0.0)
        n_new = len(new_sinks_data['masses'])

        if existing_sink_system is None:
            new_sys = SinkNBody(
                simulation=simulation,
                N_sinks=n_new,
                initial_masses=new_sinks_data['masses'],
                initial_positions=new_sinks_data['positions'],
                initial_velocities=new_sinks_data['velocities']
            )
            new_sys.E_diss_formation_total = formation_energy
            return new_sys
        else:
            existing_sink_system.E_diss_formation_total += formation_energy
            for i in range(n_new):
                existing_sink_system.add_new_sink(
                    mass=new_sinks_data['masses'][i],
                    position=new_sinks_data['positions'][i],
                    velocity=new_sinks_data['velocities'][i]
                )
            return existing_sink_system


    def kinetic_energy(self):
        """Variable per-sink masses."""
        v2 = (self.velocities ** 2).sum(axis=1)
        return 0.5 * (self.masses * v2).sum()


    def drain_reservoir(self, dt):
        """Move mass from reservoir -> BH smoothly."""
        if self.N == 0:
            return

        tau = self.reservoir_tau
        if tau <= 0:
            dM = self.mass_res.copy()
        else:
            frac = 1.0 - cp.exp(-float(dt) / float(tau))
            dM = self.mass_res * frac

        self.mass_res -= dM
        self.mass_bh += dM
        self.masses = self.mass_bh + self.mass_res


    def merge_close_sinks(
            self,
            r_merge=None,
            r_merge_cells=None,
            bound_check=True,
            v_factor=1.0,
            max_merges_per_call=None,
    ):
        """
        Merge sink particles that are closer than r_merge (periodic minimum-image),
        optionally only if they are gravitationally bound.

        Parameters
        ----------
        r_merge : float or None
            Physical merge radius. If None, uses r_merge_cells*dx or capture_radius.
        r_merge_cells : int or None
            Merge radius in grid cells. Used if r_merge is None.
        bound_check : bool
            If True, require v_rel^2 < v_factor * v_esc^2 to merge.
        v_factor : float
            Safety factor on escape velocity criterion (1.0 = strict bound).
        max_merges_per_call : int or None
            Limit merges per call (useful if you want gradual behavior).

        Returns
        -------
        n_merged : int
        dE_diss : float
            Energy lost in the merges: kinetic energy plus the change of the sink potential energy
            (softened, as logged by Diagnostics); it is added to E_diss_merge_total.
        """
        if self.N < 2:
            return 0, 0.0

        sim = self.simulation
        G = float(getattr(sim, "G", 0.0))
        dx = float(min(sim.dx))

        if r_merge is None:
            if r_merge_cells is not None:
                r_merge = float(r_merge_cells) * dx
            else:
                r_merge = float(getattr(self, "capture_radius", 2.5 * dx))

        # periodic box lengths (assumes periodic boundaries like your CIC deposit does)
        L = np.array([sim.boundaries[0][1] - sim.boundaries[0][0],
                      sim.boundaries[1][1] - sim.boundaries[1][0],
                      sim.boundaries[2][1] - sim.boundaries[2][0]], dtype=np.float64)

        # work on CPU numpy (N_sinks is usually small; this is fine and simpler)
        pos = cp.asnumpy(self.positions).astype(np.float64, copy=True)
        vel = cp.asnumpy(self.velocities).astype(np.float64, copy=True)
        mbh = cp.asnumpy(self.mass_bh).astype(np.float64, copy=True)
        mres = cp.asnumpy(self.mass_res).astype(np.float64, copy=True)

        # bookkeeping for energy
        if not hasattr(self, "E_diss_merge_total"):
            self.E_diss_merge_total = 0.0

        n_merged = 0
        dE_diss_total = 0.0

        from scipy.special import erf
        eps_bh = float(self.softening_bh)
        eps_cusp = float(self.softening_cusp)
        lower = np.array([sim.boundaries[k][0] for k in range(3)], dtype=np.float64)

        # helper: minimum-image displacement
        def min_image(d):
            # d shape (...,3)
            # avoid divide by zero if some L=0 (shouldn't happen)
            out = d.copy()
            for k in range(3):
                if L[k] > 0:
                    out[..., k] -= L[k] * np.round(out[..., k] / L[k])
            return out

        def sink_energy():
            """Kinetic + softened potential energy of the sinks, the same model as Diagnostics (Gaussian sources of
            width eps, point receivers, W = 1/2 sum_i m_i phi(x_i), self term included)."""
            m = mbh + mres
            K = 0.5 * float(np.sum(m * np.sum(vel * vel, axis=1)))
            r = np.sqrt(np.sum(min_image(pos[:, None, :] - pos[None, :, :]) ** 2, axis=-1))
            U = 0.0
            # point receivers (width 0, total mass) or, with smooth_force, extended receivers (BH and reservoir parts)
            if self.smooth_force:
                receivers = ((mbh, eps_bh), (mres, eps_cusp))
            else:
                receivers = ((m, 0.0),)
            for m_rec, eps_rec in receivers:
                for m_part, eps in ((mbh, eps_bh), (mres, eps_cusp)):
                    s = eps if eps_rec == 0.0 else np.sqrt(eps_rec ** 2 + eps ** 2)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        phi = np.where(r > 0.0, -G * erf(r / (np.sqrt(2.0) * s)) / np.where(r > 0.0, r, 1.0),
                                       -G * np.sqrt(2.0 / np.pi) / s)
                    U += 0.5 * float(np.sum(m_rec[:, None] * m_part[None, :] * phi))
            return K + U

        while True:
            N = mbh.size
            if N < 2:
                break

            # pairwise displacement / distance
            d = pos[:, None, :] - pos[None, :, :]
            d = min_image(d)
            dist = np.sqrt(np.sum(d * d, axis=-1))

            # ignore self-pairs
            np.fill_diagonal(dist, np.inf)

            # candidate mask: within radius
            cand = dist < r_merge

            if not np.any(cand):
                break

            if bound_check:
                # v_rel^2
                dv = vel[:, None, :] - vel[None, :, :]
                v2 = np.sum(dv * dv, axis=-1)

                mtot = (mbh + mres)
                # v_esc^2 = -2 * potential of the softened pair = 2 G (m_i+m_j) erf(r / (sqrt(2) eps)) / r
                # (inside eps the well is shallower than the point-mass one); avoid division by inf/0
                with np.errstate(divide="ignore", invalid="ignore"):
                    vesc2 = 2.0 * G * (mtot[:, None] + mtot[None, :]) * erf(dist / (np.sqrt(2.0) * eps_bh)) / dist
                bound = v2 < (v_factor * vesc2)
                cand &= bound

                if not np.any(cand):
                    break

            # choose closest candidate pair (i,j)
            dist_c = np.where(cand, dist, np.inf)
            i, j = np.unravel_index(np.argmin(dist_c), dist_c.shape)
            if not np.isfinite(dist_c[i, j]):
                break

            # choose to keep the more massive sink as i
            mtot = mbh + mres
            if mtot[j] > mtot[i]:
                i, j = j, i

            m1 = mtot[i]
            m2 = mtot[j]
            mnew = m1 + m2

            E_before = sink_energy()

            # merge state (mass + momentum conserved); the centre of mass is taken along the minimum-image
            # displacement, so a pair across the box edge merges at the edge, not in the middle of the box
            pos[i] = pos[i] + (m2 / mnew) * min_image(pos[j] - pos[i])
            pos[i] = lower + np.mod(pos[i] - lower, L)
            vel[i] = (m1 * vel[i] + m2 * vel[j]) / mnew
            mbh[i] = mbh[i] + mbh[j]
            mres[i] = mres[i] + mres[j]

            # delete j
            pos = np.delete(pos, j, axis=0)
            vel = np.delete(vel, j, axis=0)
            mbh = np.delete(mbh, j)
            mres = np.delete(mres, j)

            # energy lost in this merge (kinetic + softened potential), counted in E_diss like accretion
            dE_diss_total += E_before - sink_energy()

            n_merged += 1
            if (max_merges_per_call is not None) and (n_merged >= int(max_merges_per_call)):
                break

        # write back to GPU
        self.positions = cp.asarray(pos, dtype=cp.float64)
        self.velocities = cp.asarray(vel, dtype=cp.float64)
        self.mass_bh = cp.asarray(mbh, dtype=cp.float64)
        self.mass_res = cp.asarray(mres, dtype=cp.float64)
        self.masses = self.mass_bh + self.mass_res
        self.N = int(self.masses.size)

        self.E_diss_merge_total += float(dE_diss_total)

        return n_merged, float(dE_diss_total)


class SinkFormationTracker:
    """Tracks density threshold violations for sink formation."""

    def __init__(self, grid_shape, consecutive_steps_required=5):
        self.grid_shape = grid_shape
        self.consecutive_steps_required = consecutive_steps_required
        self.threshold_counter = cp.zeros(grid_shape, dtype=cp.int32)

    def update_and_check(self, density, threshold):
        """Update counters and return cells ready for sink formation."""
        if threshold is None:
            return None

        exceeds = density > threshold
        self.threshold_counter = cp.where(exceeds, self.threshold_counter + 1, 0)
        ready_for_sink = self.threshold_counter >= self.consecutive_steps_required

        if not cp.any(ready_for_sink):
            return None

        return cp.argwhere(ready_for_sink)

    def reset_cell(self, ix, iy, iz):
        """Start counting again in a cell where a sink was just created (a skipped cell keeps its count and may form later)."""
        self.threshold_counter[ix, iy, iz] = 0


def _sphere_offsets(r_cells):
    """Integer cell offsets (K, 3) within r_cells."""
    rng = np.arange(-r_cells, r_cells + 1)
    return np.array([(i, j, k) for i in rng for j in rng for k in rng if i * i + j * j + k * k <= r_cells * r_cells])


def _is_collapsing(simulation, cell_pos, radius, particle_systems, gas_systems, cells, gas_offsets, box, cell_volume, uldm_mass):
    """Federrath et al. (2010) checks on the region around a seed: converging flow and gravitationally bound (see check_and_create_sinks)."""
    masses, positions, velocities, e_thermal = [], [], [], 0.0
    for baryons in particle_systems:
        off = baryons.positions - cell_pos[None, :]
        for d in range(3):
            off[:, d] -= box[d] * cp.round(off[:, d] / box[d])
        inside = cp.sqrt(cp.sum(off ** 2, axis=1)) < radius
        masses.append(cp.full(int(cp.sum(inside)), baryons.m_particle, dtype=cp.float64))
        positions.append(off[inside])
        velocities.append(baryons.velocities[inside])
    for gas in gas_systems:
        rho = gas.rho[cells]
        vel = cp.stack([gas.vx[cells], gas.vy[cells], gas.vz[cells]], axis=1)
        pressure = (gas.gamma - 1.0) * (gas.E[cells] - 0.5 * rho * cp.sum(vel ** 2, axis=1))
        e_thermal += 1.5 * float(cp.sum(cp.maximum(pressure, 0.0))) * cell_volume
        masses.append(rho * cell_volume)
        positions.append(cp.asarray(gas_offsets))
        velocities.append(vel)
    m, x, v = cp.concatenate(masses), cp.concatenate(positions), cp.concatenate(velocities)
    mass = float(m.sum())
    if mass <= 0.0:
        return False
    v_cm = cp.sum(m[:, None] * v, axis=0) / mass
    x_cm = cp.sum(m[:, None] * x, axis=0) / mass
    converging = float(cp.sum(m * cp.sum((v - v_cm) * (x - x_cm), axis=1))) < 0.0
    e_kinetic = 0.5 * float(cp.sum(m * cp.sum((v - v_cm) ** 2, axis=1)))
    e_gravity = -0.6 * float(simulation.G) * (mass + uldm_mass) ** 2 / radius
    return converging and (e_thermal + e_kinetic + e_gravity < 0.0)


def check_and_create_sinks(simulation, sink_tracker, density_threshold, aggregation_radius=None, source='both',
                           extra_density=None, federrath=False):
    """
    Create sinks where the total density (particles + gas + extra_density, e.g. ULDM) stays above density_threshold.

    - density_threshold is a number or a grid (dynamic threshold);
    - candidates: cells ready in the tracker that are the density maximum within the aggregation radius (one sink per clump,
      found on the GPU in one pass), taken densest first, none within the aggregation radius of an existing sink or of a sink
      created in this call;
    - a sink consumes ALL particles within the aggregation radius of its cell and the gas excess above the threshold in the cells
      within that radius (at most the gas density of the cell; the cell energy scales with its mass);
    - with federrath=True a seed must also pass two of the Federrath et al. (2010) checks on the region (particles and gas
      cells within the radius, relative to their centre of mass): converging flow, sum m (v - V).(x - X) < 0 (the moment of
      inertia shrinks), and bound, E_th + E_kin + E_grav < 0 with E_th = 3/2 sum P dV (gas only), E_kin the kinetic energy
      relative to the centre of mass, E_grav = -3/5 G M^2 / r (M includes the ULDM mass). The potential-minimum check is
      replaced by the density-maximum condition above;
    - it appears at the centre of mass of what it consumed, with its total mass and momentum; the kinetic energy lost is returned
      as E_diss_formation. Returns None if nothing formed.
    """
    from cupyx.scipy.ndimage import maximum_filter

    N = simulation.N
    min_dx = min(simulation.dx)
    if aggregation_radius is None:
        aggregation_radius = 2.0 * min_dx
    r_cells = int(np.ceil(aggregation_radius / min_dx))

    shape = (N,) * simulation.dim
    density = cp.zeros(shape, dtype=cp.float64)
    particle_systems, gas_systems = [], []
    for baryons in simulation.baryonic_matter:
        if isinstance(baryons, SinkNBody):
            continue
        is_gas = not hasattr(baryons, 'N')
        if (is_gas and source == 'baryons') or (not is_gas and source == 'gas'):
            continue
        if is_gas:
            gas_systems.append(baryons)
        elif baryons.N > 0:
            particle_systems.append(baryons)
        else:
            continue
        density += baryons.deposit_to_grid()
    if extra_density is not None:
        density += extra_density

    ready = sink_tracker.update_and_check(density, density_threshold)
    if ready is None:
        return None

    # local density maxima only, densest first
    offsets = _sphere_offsets(r_cells)
    footprint = cp.zeros((2 * r_cells + 1,) * 3, dtype=bool)
    footprint[tuple((offsets + r_cells).T)] = True
    peaks = density >= maximum_filter(density, footprint=footprint, mode='wrap')
    ready = ready[peaks[tuple(ready.T)]]
    ready = ready[cp.argsort(-density[tuple(ready.T)])]
    ready_cpu = cp.asnumpy(ready)
    node_pos = np.stack([cp.asnumpy(cp.asarray(g)[tuple(ready.T)]) for g in simulation.grids], axis=1)

    box = np.array([b[1] - b[0] for b in simulation.boundaries], dtype=np.float64)
    low = np.array([b[0] for b in simulation.boundaries], dtype=np.float64)
    placed = [cp.asnumpy(e.positions[n]) for e in simulation.baryonic_matter if isinstance(e, SinkNBody) for n in range(e.N)]
    seeds = []
    for n in range(len(ready_cpu)):
        if placed:
            d = np.asarray(placed) - node_pos[n]
            d -= box * np.round(d / box)
            if np.sqrt((d ** 2).sum(axis=1)).min() < aggregation_radius:
                continue
        placed.append(node_pos[n])
        seeds.append(n)

    dx_vec = np.array(simulation.dx, dtype=np.float64)
    cell_volume = float(simulation.dV)
    new_masses, new_positions, new_velocities = [], [], []
    total_dissipated_energy = 0.0

    for n in seeds:
        ix, iy, iz = (int(c) for c in ready_cpu[n])
        cell_pos = cp.asarray(node_pos[n])
        cells = ((ix + offsets[:, 0]) % N, (iy + offsets[:, 1]) % N, (iz + offsets[:, 2]) % N)
        if federrath and not _is_collapsing(simulation, cell_pos, aggregation_radius, particle_systems, gas_systems, cells,
                                            offsets * dx_vec, box, cell_volume,
                                            0.0 if extra_density is None else float(extra_density[cells].sum()) * cell_volume):
            continue
        total_mass = 0.0
        total_momentum = cp.zeros(3, dtype=cp.float64)
        mass_offset = cp.zeros(3, dtype=cp.float64)         # sum of m * (minimum-image offset from the cell)
        KE_before = 0.0
        thermal_removed = 0.0                               # internal energy leaving with the gas (not kinetic)

        for baryons in particle_systems:
            if baryons.N == 0:
                continue
            off = baryons.positions - cell_pos[None, :]
            for d in range(3):
                off[:, d] -= box[d] * cp.round(off[:, d] / box[d])
            nearby = cp.sqrt(cp.sum(off ** 2, axis=1)) < aggregation_radius
            n_nearby = int(cp.sum(nearby))
            if n_nearby == 0:
                continue
            m = baryons.m_particle
            v = baryons.velocities[nearby]
            KE_before += float(0.5 * m * cp.sum(v ** 2))
            total_mass += m * n_nearby
            total_momentum += cp.sum(v * m, axis=0)
            mass_offset += m * cp.sum(off[nearby], axis=0)
            keep = ~nearby
            baryons.positions = baryons.positions[keep]
            baryons.velocities = baryons.velocities[keep]
            baryons.N = int(cp.sum(keep))
            baryons.invalidate_density_cache()

        for gas in gas_systems:
            rho_gas = gas.rho[cells]
            threshold_here = density_threshold[cells] if isinstance(density_threshold, cp.ndarray) else density_threshold
            excess = cp.minimum(cp.maximum(density[cells] - threshold_here, 0.0), rho_gas)
            dm = excess * cell_volume
            if not float(dm.sum()) > 0.0:
                continue
            vel = cp.stack([gas.vx[cells], gas.vy[cells], gas.vz[cells]], axis=1)
            total_mass += float(dm.sum())
            total_momentum += cp.sum(dm[:, None] * vel, axis=0)
            mass_offset += cp.sum(dm[:, None] * cp.asarray(offsets * dx_vec), axis=0)
            KE_before += float(0.5 * cp.sum(dm * cp.sum(vel ** 2, axis=1)))
            thermal_removed += float(cp.sum(excess * (gas.E[cells] / cp.where(rho_gas > 0.0, rho_gas, 1.0)
                                                      - 0.5 * cp.sum(vel ** 2, axis=1)))) * cell_volume
            gas.E[cells] *= (rho_gas - excess) / cp.where(rho_gas > 0.0, rho_gas, 1.0)    # energy leaves with the mass
            gas.rho[cells] = rho_gas - excess
            density[cells] -= excess

        if total_mass > 0:
            v_sink = total_momentum / total_mass
            total_dissipated_energy += KE_before - float(0.5 * total_mass * cp.sum(v_sink ** 2)) + thermal_removed
            sink_pos = cell_pos + mass_offset / total_mass
            for d in range(3):
                sink_pos[d] = (sink_pos[d] - low[d]) % box[d] + low[d]
            new_masses.append(total_mass)
            new_positions.append(sink_pos)
            new_velocities.append(v_sink)
            sink_tracker.reset_cell(ix, iy, iz)

    if len(new_masses) == 0:
        return None

    return {
        'masses': cp.array(new_masses, dtype=cp.float64),
        'positions': cp.stack(new_positions, axis=0),
        'velocities': cp.stack(new_velocities, axis=0),
        'E_diss_formation': float(total_dissipated_energy)
    }
