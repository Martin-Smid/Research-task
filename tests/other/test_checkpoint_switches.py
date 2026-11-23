"""Check: the class-level switches are stored in the checkpoint (and run_config.json) and restored by from_checkpoint.

Without this, resume would silently change the physics (e.g. sink accretion off again).
    1) non-default values of sim.sink_accretion, sink_accretion_uldm, sink_merging, sink_merge_radius,
       baryon_time_centered_force, strict_time_step and SinkNBody.bondi_local / uldm_cross_section_scale survive
       a checkpoint round trip,
    2) a checkpoint whose manifest has no such keys (older) loads with the defaults."""

from contextlib import redirect_stdout
from pathlib import Path
import io
import json
import shutil
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from resources.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from resources.Classes.Simulation_Class import Simulation_Class
from resources.Classes.Wave_vector_class import Wave_vector_class

SWITCHES = {"sink_accretion": True, "sink_accretion_uldm": True, "sink_merging": True, "sink_merge_radius": 0.25,
            "baryon_time_centered_force": True, "strict_time_step": False}
SINK_ATTRIBUTES = {"bondi_local": True, "uldm_cross_section_scale": 3.0}


def main():
    defaults = {name: getattr(Simulation_Class, name, None) for name in SWITCHES}
    defaults["strict_time_step"] = True
    sink_defaults = {name: getattr(SinkNBody, name) for name in SINK_ATTRIBUTES}
    tmp = tempfile.mkdtemp(prefix="switches_test_")
    try:
        with redirect_stdout(io.StringIO()):
            sim = Simulation_Class(dim=3, boundaries=[(-5.0, 5.0)] * 3, N=16, total_time=0.004, h=0.001, use_sponge=False,
                                   output_root=tmp)
            sim.add_wave_vector(Wave_vector_class(simulation=sim, packet_type="resources/solitons/GroundState(1).dat",
                                                  means=[0, 0, 0], st_deviations=[0.5] * 3, momenta=[0, 0, 0], mass=1, omega=1,
                                                  spin=0, desired_soliton_mass=5.0e7, random_seed=1))
        for name, value in SWITCHES.items():
            setattr(sim, name, value)
        try:
            for name, value in SINK_ATTRIBUTES.items():
                setattr(SinkNBody, name, value)
            with redirect_stdout(io.StringIO()):
                sim.evolve(save_every=4, diagnostics_every=4)
            run = Path(sim.snapshot_directory)
            run_config = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
            assert "class_switches" in json.dumps(run_config), "run_config.json must list the switches"

            for name, value in SINK_ATTRIBUTES.items():       # the loaded values must come from the file, not from this process
                setattr(SinkNBody, name, sink_defaults[name])
            with redirect_stdout(io.StringIO()):
                loaded = Simulation_Class.from_checkpoint(str(run))
            for name, value in SWITCHES.items():
                assert getattr(loaded, name) == value, f"{name}: {getattr(loaded, name)} != {value}"
            for name, value in SINK_ATTRIBUTES.items():
                assert getattr(SinkNBody, name) == value, f"SinkNBody.{name} not restored"

            # an older checkpoint: no switch keys in the manifest -> defaults
            for manifest_path in (run / "checkpoints").glob("step_*/manifest.json"):
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest["simulation_config"].pop("class_switches", None)
                manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            for name in SINK_ATTRIBUTES:
                setattr(SinkNBody, name, sink_defaults[name])
            with redirect_stdout(io.StringIO()):
                old = Simulation_Class.from_checkpoint(str(run))
            for name, value in defaults.items():
                assert getattr(old, name) == value, f"old checkpoint: {name} must be the default {value}"
            for name, value in sink_defaults.items():
                assert getattr(SinkNBody, name) == value, "old checkpoint must not set SinkNBody attributes"
        finally:
            for name, value in sink_defaults.items():
                setattr(SinkNBody, name, value)
        print("PASS: class-level switches are stored and restored; a checkpoint without them gives the defaults")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
