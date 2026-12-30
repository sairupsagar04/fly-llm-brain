"""Re-derive the MaleCNS cruise escape baseline (Phase 6 calibration).

Protocol (must match decoder.MALECNS_ESCAPE_CALIBRATION): persistent
ticks on the shipped MaleCNS extract, cruise channels
{vision_center: 0.255}, ticks 20-119 of 120, inhibitory_gain 0.6,
4 rate steps / 20 LIF steps per tick. Prints escape-pool population
mean statistics for cruise / looming / vision-only so the baseline
and gain in flybrain/decoder.py can be re-derived, not hand-waved.

Usage: python3 tools/measure_escape_baseline.py [brain]
"""
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flybrain.brains import resolve_brain
from flybrain.connectome import load_connectome, sensory_from_channels
from flybrain.decoder import RATE_INHIBITORY_GAIN, SPIKING_INHIBITORY_GAIN
from flybrain.fast import simulate_fast
from flybrain.spiking import simulate_spiking

CRUISE = {"vision_center": 0.255}
CONDITIONS = {
    "cruise": CRUISE,
    "looming": {**CRUISE, "vision_left": 0.8, "vision_right": 0.8,
                "looming": 1.0, "mechanosensory": 0.5},
    "vision_left": {**CRUISE, "vision_left": 1.0},
}


def main(brain="malecns"):
    spec = resolve_brain(brain)
    conn = load_connectome(spec["connections"], spec["neurons"],
                           source_label=spec["source_label"])
    print(f"{brain}: {conn.n} neurons, {conn.edges} edges")
    for name, channels in CONDITIONS.items():
        inj = sensory_from_channels(conn, channels)
        act, pops, times = None, [], []
        for tick in range(120):
            t0 = time.perf_counter()
            sim = simulate_fast(conn, inj, steps=4, initial=act,
                                inhibitory_gain=RATE_INHIBITORY_GAIN)
            act = list(sim.final)
            times.append((time.perf_counter() - t0) * 1000)
            if tick >= 20:
                pops.append(sim.motor_population_readout(conn)
                            ["escape_jump"])
        print(f"{name} rate    pop mean {statistics.mean(pops):.6f} "
              f"sd {statistics.pstdev(pops):.6f} "
              f"min {min(pops):.6f} max {max(pops):.6f} "
              f"tick ms median {statistics.median(times):.2f}")
        state, pops, times = None, [], []
        for tick in range(120):
            t0 = time.perf_counter()
            sim = simulate_spiking(
                conn, inj, steps=20,
                inhibitory_gain=SPIKING_INHIBITORY_GAIN, state=state)
            state = sim.state
            times.append((time.perf_counter() - t0) * 1000)
            if tick >= 20:
                pops.append(sim.motor_population_readout(conn)
                            ["escape_jump"])
        print(f"{name} spiking pop mean {statistics.mean(pops):.6f} "
              f"sd {statistics.pstdev(pops):.6f} "
              f"min {min(pops):.6f} max {max(pops):.6f} "
              f"tick ms median {statistics.median(times):.2f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "malecns")
