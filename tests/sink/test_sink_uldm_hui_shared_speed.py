"""Test: the "hui" ULDM absorption uses ONE effective speed per sink for all wave functions.

v_eff^2 = sum_f n_f^2 int W |hbar grad psi_f - i V psi_f|^2 dV / sum_f n_f^2 int W |psi_f|^2 dV  (n = multiplicity).
a) a unitary rotation of the field basis (mixing the fields) does not change the total absorbed mass; with a separate v_eff
   per field the rate depends on the basis (fails before the change).
b) two plane waves of different wavenumber, sink at rest: dM = scale K0 S(xi) sum_f n_f^2 rho_f dt with the shared
   v_eff^2 = sum n^2 rho v_f^2 / sum n^2 rho.
c) one field: the value of the per-field implementation (reference recorded before the change).
d) the minimum-speed regularisation is applied once per sink, not once per field."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for path in (PROJECT_ROOT, Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import cupy as cp
import numpy as np

from test_sink_uldm_absorption_model import (DT, Field, M_BH, RHO0, k0_of, make_sim, make_sink, plane_wave, scale_for)
from resources.Classes.Nbody_classes.Sink_N_Body import hui_enhancement

SIGMA = 1.0
ONE_FIELD_REFERENCE = 7949.179196460822      # per-field implementation before the change; blob below, N = 16, RTX 3070 / venv


def hui_sink(sim, scale, **attrs):
    return make_sink(sim, uldm_cross_section_scale=scale, uldm_kernel_sigma=SIGMA, uldm_model="hui", **attrs)


def check_basis_rotation():
    sim = make_sim()
    k1, psi1 = plane_wave(sim, mode=1, amplitude=np.sqrt(RHO0))
    k2, psi2 = plane_wave(sim, mode=3, amplitude=np.sqrt(0.3 * RHO0))
    scale = scale_for(sim, M_BH, 1.0e-4, SIGMA) / hui_enhancement(2.0 * np.pi * sim.G * M_BH / (sim.h_bar_tilde * 0.5))
    plain = hui_sink(sim, scale).accrete_from_uldm([Field(psi1.copy()), Field(psi2.copy())], DT)
    c, s = np.cos(0.7), np.sin(0.7)                                       # a unitary mixing of the two fields
    a, b = (c * psi1 + s * psi2), (-s * psi1 + c * psi2)
    mixed = hui_sink(sim, scale).accrete_from_uldm([Field(a.copy()), Field(b.copy())], DT)
    print(f"a) basis rotation: dM {plain:.8e} -> {mixed:.8e}, relative change {abs(mixed / plain - 1.0):.1e}")
    assert abs(mixed / plain - 1.0) < 1.0e-8, "the total Hui rate depends on the choice of the field basis"


def check_shared_speed_formula():
    sim = make_sim()
    k1, psi1 = plane_wave(sim, mode=1, amplitude=np.sqrt(RHO0))
    k2, psi2 = plane_wave(sim, mode=3, amplitude=np.sqrt(0.25 * RHO0))
    n1, n2 = 2, 1
    w1, w2 = n1 ** 2 * RHO0, n2 ** 2 * 0.25 * RHO0
    hb = sim.h_bar_tilde
    v_eff = np.sqrt((w1 * (hb * k1) ** 2 + w2 * (hb * k2) ** 2) / (w1 + w2))
    scale = scale_for(sim, M_BH, 1.0e-4, SIGMA) / hui_enhancement(2.0 * np.pi * sim.G * M_BH / (hb * v_eff))
    dM = hui_sink(sim, scale).accrete_from_uldm([Field(psi1.copy(), n1), Field(psi2.copy(), n2)], DT)
    expected = scale * k0_of(sim, M_BH) * hui_enhancement(2.0 * np.pi * sim.G * M_BH / (hb * v_eff)) * (w1 + w2) * DT
    print(f"b) shared v_eff = {v_eff:.4e}: dM {dM:.6e}, formula {expected:.6e}, ratio - 1 = {dM / expected - 1.0:.1e}")
    assert abs(dM / expected - 1.0) < 2.0e-3


def check_one_field():
    sim = make_sim(16)
    x, y, z = [cp.asarray(g) for g in sim.grids]
    blob = (cp.sqrt(RHO0) * cp.exp(-((x - 0.5) ** 2 + (y - 0.3) ** 2 + z ** 2) / (4.0 * 1.5 ** 2)) * cp.exp(1j * 0.4 * x)).astype(cp.complex128)
    sink = make_sink(sim, positions=[(0.3, -0.2, 0.1)], velocities=[[0.3, 0.0, 0.0]],
                     uldm_cross_section_scale=scale_for(sim, M_BH, 1.0e-4, SIGMA), uldm_kernel_sigma=SIGMA, uldm_model="hui")
    dM = sink.accrete_from_uldm([Field(blob.copy())], DT)
    print(f"c) one field: dM {dM!r}, reference {ONE_FIELD_REFERENCE!r}, relative difference {abs(dM / ONE_FIELD_REFERENCE - 1.0):.1e}")
    assert abs(dM / ONE_FIELD_REFERENCE - 1.0) < 1.0e-10


def check_regularisation_once_per_sink():
    sim = make_sim()
    k1, psi1 = plane_wave(sim, mode=1)
    v = sim.h_bar_tilde * k1
    sink = hui_sink(sim, scale_for(sim, M_BH, 1.0e-6, SIGMA), velocities=[[v, 0.0, 0.0]], uldm_min_speed=0.5 * v)
    sink.accrete_from_uldm([Field(psi1.copy()), Field(0.5 * psi1)], DT)         # both fields comove with the sink: v_eff = 0
    print(f"d) regularised evaluations with two fields: {sink.uldm_regularized_count}")
    assert sink.uldm_regularized_count == 1 and sink.uldm_last_report["regularized_evaluations"] == 1


def main():
    check_basis_rotation()
    check_shared_speed_formula()
    check_one_field()
    check_regularisation_once_per_sink()
    print("PASS: Hui absorption with a shared effective speed (basis independent, one field unchanged)")


if __name__ == "__main__":
    main()
