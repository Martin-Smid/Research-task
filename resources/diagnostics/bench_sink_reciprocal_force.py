"""Benchmark: cost of the reciprocal sink-wave force (SinkNBody._prepare_force_spectra + _reciprocal_environment_acceleration).

One "force evaluation" = what one drift window costs: 3 forward FFTs of the environment force grids (independent of the number of
sinks) + the receiver of every sink (an N^3 phase factor and 3 (6 with a reservoir) dot products per sink).
"old (emulated)" is the former smoothing path rebuilt in this script (3 FFT + Gaussian filter + 3 inverse FFT of the force grids,
then trilinear interpolation, NOT the reciprocal receiver): it is NOT the original code and it does not give the same force; it is
the cost reference of the same structure. Usage: python resources/diagnostics/bench_sink_reciprocal_force.py [N ...]"""

import contextlib
import io
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import numpy as np

from resources.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from resources.Classes.Simulation_Class import Simulation_Class

WARMUP, REPEATS = 3, 10


class FftCounter:
    """Counts cp.fft.fftn / ifftn calls and total FFT points."""

    def __init__(self):
        self.count = 0
        self._orig = (cp.fft.fftn, cp.fft.ifftn)

    def __enter__(self):
        def wrap(f):
            def inner(*a, **k):
                self.count += 1
                return f(*a, **k)
            return inner
        cp.fft.fftn, cp.fft.ifftn = wrap(self._orig[0]), wrap(self._orig[1])
        return self

    def __exit__(self, *exc):
        cp.fft.fftn, cp.fft.ifftn = self._orig


def timed(function):
    for _ in range(WARMUP):
        function()
    cp.cuda.Stream.null.synchronize()
    times = []
    for _ in range(REPEATS):
        start, end = cp.cuda.Event(), cp.cuda.Event()
        start.record()
        function()
        end.record()
        end.synchronize()
        times.append(cp.cuda.get_elapsed_time(start, end))
    return float(np.mean(times)), float(np.std(times))


def make(n, n_sinks, with_reservoir):
    with contextlib.redirect_stdout(io.StringIO()):
        sim = Simulation_Class(dim=3, boundaries=[(-8.0, 8.0)] * 3, N=n, total_time=1.0e-3, h=1.0e-3, use_gravity=True,
                               use_units=True, use_sponge=False, self_int=False)
    rng = np.random.default_rng(1)
    sink = SinkNBody(simulation=sim, N_sinks=n_sinks, initial_masses=[1.0e9] * n_sinks,
                     initial_positions=rng.uniform(-6.0, 6.0, size=(n_sinks, 3)), initial_velocities=np.zeros((n_sinks, 3)))
    if with_reservoir:
        sink.mass_res = cp.full(n_sinks, 5.0e8)
        sink.masses = sink.mass_bh + sink.mass_res
    grids = tuple(cp.asarray(rng.normal(size=(n,) * 3)) for _ in range(3))
    return sim, sink, grids


def old_emulated(sim, sink, grids):
    kx, ky, kz = sim.k_space
    k2 = kx * kx + ky * ky + kz * kz
    g = cp.exp(-0.5 * k2 * float(sink.softening_bh) ** 2)
    smoothed = tuple(cp.real(cp.fft.ifftn(cp.fft.fftn(f) * g)) for f in grids)
    if bool(cp.any(sink.mass_res > 0.0)) and float(sink.softening_cusp) != float(sink.softening_bh):
        g2 = cp.exp(-0.5 * k2 * float(sink.softening_cusp) ** 2)
        smoothed += tuple(cp.real(cp.fft.ifftn(cp.fft.fftn(f) * g2)) for f in grids)
    return super(SinkNBody, sink)._interpolate_force_trilinear(*smoothed[:3])


def main():
    sizes = [int(a) for a in sys.argv[1:]] or [128, 256]
    print(f"GPU: {cp.cuda.runtime.getDeviceProperties(0)['name'].decode()}, {WARMUP} warm-up + {REPEATS} timed repetitions, float64")
    print(f"{'N':>4} {'sinks':>5} {'res':>4} {'new ms':>10} {'+-':>6} {'FFTs':>5} {'pool MB':>8} | {'old(emul) ms':>12} {'FFTs':>5}")
    for n in sizes:
        for with_reservoir in (False, True):
            for n_sinks in (1, 2, 4, 8):
                cp.get_default_memory_pool().free_all_blocks()
                sim, sink, grids = make(n, n_sinks, with_reservoir)

                def new():
                    sink._prepare_force_spectra(grids)
                    return sink._reciprocal_environment_acceleration()

                t0 = time.perf_counter()
                new()                                                        # first call: kernels / FFT plans / allocation
                cp.cuda.Stream.null.synchronize()
                first = (time.perf_counter() - t0) * 1.0e3
                with FftCounter() as counter:
                    new()
                n_fft = counter.count
                mean, std = timed(new)
                pool_mb = cp.get_default_memory_pool().total_bytes() / 2 ** 20
                sink._force_spectra = None
                with FftCounter() as counter:
                    old_emulated(sim, sink, grids)
                old_fft = counter.count
                old_mean, _ = timed(lambda: old_emulated(sim, sink, grids))
                print(f"{n:>4} {n_sinks:>5} {'yes' if with_reservoir else 'no':>4} {mean:>10.2f} {std:>6.2f} {n_fft:>5} {pool_mb:>8.0f} | "
                      f"{old_mean:>12.2f} {old_fft:>5}   (first call {first:.0f} ms)")
                del sim, sink, grids
    cp.get_default_memory_pool().free_all_blocks()


if __name__ == "__main__":
    main()
