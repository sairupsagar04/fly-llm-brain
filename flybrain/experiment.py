"""Giant-fiber escape experiment + validation/honesty metadata.

Video-extracted feature (30 Dec 2026, ref youtu.be/f9WxXJ2Bw5A):
looming speed sweep, stimulus->escape latency distribution, and a
"cut giant fiber" ablation (DNp01 readout zeroed) with the labelled
interface looming term left unchanged, so the intact-vs-cut delta is
the connectome contribution only.

Honesty contract:
- Latency is reported in sim ticks and sim milliseconds
  (ticks * 1000/18). Sim ms is NOT biological ms: the 18 Hz tick is
  an interface choice, not a calibrated neural timescale. The
  validation panel therefore compares shape/direction beside the
  published values, never claiming the sim reproduces them.
- Trial variation is modelled: seeded Gaussian noise (sd 0.01) on
  the warm-up activation vector plus looming peak 0.92-1.0. Real
  trial-to-trial variability is not measured here.
- The interface looming term (decoder BILATERAL_COEFFICIENTS) is
  identical in intact and cut conditions and is reported per trial,
  so nobody can mistake it for giant-fiber output. The connectome
  does not steer/escape alone in this system.
- Ablation zeroes the DNp01 (escape_jump) population readout before
  decoding. On MaleCNS that also removes its tonic cruise drive, so
  the calibrated connectome escape component goes negative -- that
  is the honest arithmetic of cutting a tonically active pool, and
  it is labelled as such.
"""
from __future__ import annotations

import csv
import io
import random
import statistics

from .connectome import sensory_from_channels, simulate
from .decoder import (EXCITATORY_GAIN, RATE_INHIBITORY_GAIN,
                      CommandFilter, decode_calibrated)

TICK_HZ = 18
ESCAPE_THRESHOLD = 0.3
# Approach speeds as looming ramp length in ticks (shorter = faster
# approach). Labelled relative speeds, not physical m/s: the world
# looming channel is a normalised proximity, not angular size.
DEFAULT_RAMP_TICKS = (2, 4, 8, 16, 32)
CRUISE_CHANNELS = {"vision_center": 0.255}
WARMUP_STEPS = 32
STEPS_PER_TICK = 4
MAX_TICKS = 72


def _simulate(conn, sensory, steps, initial):
    try:
        from .fast import simulate_fast
        return simulate_fast(
            conn, sensory, steps=steps,
            excitatory_gain=EXCITATORY_GAIN,
            inhibitory_gain=RATE_INHIBITORY_GAIN, initial=initial)
    except RuntimeError:
        return simulate(
            conn, sensory, steps=steps,
            excitatory_gain=EXCITATORY_GAIN,
            inhibitory_gain=RATE_INHIBITORY_GAIN, initial=initial)


def gf_neuron_ids(conn) -> list:
    """DNp01 giant-fiber neuron ids present in this extract."""
    return [n.id for n in conn.neurons if n.name == "DNp01"]


def _run_trial(conn, brain_source, ramp_ticks, gf_cut, seed):
    rng = random.Random(seed)
    peak = rng.uniform(0.92, 1.0)
    # Warm up on cruise, then add modelled trial variation.
    warm = _simulate(conn, sensory_from_channels(conn, CRUISE_CHANNELS),
                     WARMUP_STEPS, None)
    activation = [v + rng.gauss(0.0, 0.01) for v in warm.final]
    filt = CommandFilter()
    # Seed the filter at cruise so latency is stimulus-driven, not a
    # filter ramp from zero (same convention as the live session's
    # first-tick seeding after warm-up).
    cruise_pop = warm.motor_population_readout(conn)
    cruise_side = warm.motor_population_by_side(conn)
    if gf_cut:
        cruise_pop = {**cruise_pop, "escape_jump": 0.0}
        cruise_side = {**cruise_side, "escape_jump:left": 0.0,
                       "escape_jump:right": 0.0}
    filt.update(decode_calibrated(cruise_pop, CRUISE_CHANNELS,
                                  brain_source=brain_source,
                                  mode="rate",
                                  population_by_side=cruise_side),
                1.0 / TICK_HZ)
    latency_ticks = None
    peak_escape = peak_iface = 0.0
    peak_conn = -999.0  # cut condition is negative; never floor at 0
    final = {}
    for tick in range(1, MAX_TICKS + 1):
        looming = peak * min(1.0, tick / ramp_ticks)
        channels = {**CRUISE_CHANNELS, "looming": looming,
                    "vision_left": 0.8 * looming,
                    "vision_right": 0.8 * looming,
                    "mechanosensory": 0.5 * looming}
        sim = _simulate(conn, sensory_from_channels(conn, channels),
                        STEPS_PER_TICK, activation)
        activation = list(sim.final)
        pop = sim.motor_population_readout(conn)
        side = sim.motor_population_by_side(conn)
        if gf_cut:
            pop = {**pop, "escape_jump": 0.0}
            side = {**side, "escape_jump:left": 0.0,
                    "escape_jump:right": 0.0}
        raw = decode_calibrated(pop, channels,
                                brain_source=brain_source, mode="rate",
                                population_by_side=side)
        commands = filt.update(raw, 1.0 / TICK_HZ)
        comp = raw["components"]["escape"]
        peak_escape = max(peak_escape, commands["escape"])
        peak_conn = max(peak_conn, comp["connectome"])
        peak_iface = max(peak_iface, comp["interface_looming"])
        final = {"escape": commands["escape"],
                 "connectome": comp["connectome"],
                 "interface": comp["interface_looming"]}
        if latency_ticks is None and commands["escape"] >= ESCAPE_THRESHOLD:
            latency_ticks = tick
        if tick >= ramp_ticks + 18 and latency_ticks is not None:
            break
    return {
        "ramp_ticks": ramp_ticks,
        "condition": "gf_cut" if gf_cut else "gf_intact",
        "seed": seed,
        "looming_peak": round(peak, 4),
        "escaped": latency_ticks is not None,
        "latency_ticks": latency_ticks,
        "latency_sim_ms": (round(latency_ticks * 1000.0 / TICK_HZ, 1)
                           if latency_ticks is not None else None),
        "peak_escape": round(peak_escape, 4),
        "peak_escape_connectome": round(peak_conn, 4),
        "peak_escape_interface": round(peak_iface, 4),
        "final_escape": round(final.get("escape", 0.0), 4),
        "final_escape_connectome": round(final.get("connectome", 0.0), 4),
        "final_escape_interface": round(final.get("interface", 0.0), 4),
    }


# --- Fast trial engine -------------------------------------------------
# The original trial path rebuilt the sensory dict (thousands of
# neurons), re-ran an identical 32-step cruise warm-up, and stored a
# full activation history list per step, for every one of 60 trials.
# Locally ~0.5 s/trial; on Render free shared CPU competing with the
# 18 Hz tick thread it ran >90 s with no result (Arc, 2026-12-30).
# This engine caches CSR + channel/motor index arrays + warm-up once
# per connectome and steps numpy vectors directly. Same update rule,
# same channels, same decoder; only bookkeeping is removed.
_FAST_CACHE: dict = {}
_CHANNELS_USED = ("vision_center", "looming", "vision_left",
                  "vision_right", "mechanosensory")


class _FastEngine:
    def __init__(self, conn):
        import numpy as np
        from scipy import sparse
        self.np = np
        weights = np.asarray(conn.weights, dtype=float)
        weights = np.where(weights >= 0,
                           weights * EXCITATORY_GAIN,
                           weights * RATE_INHIBITORY_GAIN)
        self.W = sparse.csr_matrix(
            (weights, np.asarray(conn.indices),
             np.asarray(conn.indptr)), shape=(conn.n, conn.n))
        self.channel_idx = {}
        for ch in _CHANNELS_USED:
            ids = sensory_from_channels(conn, {ch: 1.0})
            self.channel_idx[ch] = np.asarray(
                [conn.index[i] for i in ids], dtype=int)
        motor: dict[str, list] = {}
        for n in conn.by_role("motor"):
            motor.setdefault(n.action or n.name or n.id, []).append(
                conn.index[n.id])
        self.motor_idx = {k: np.asarray(v, dtype=int)
                          for k, v in motor.items()}
        motor_side: dict[str, list] = {}
        for n in conn.by_role("motor"):
            key = f"{n.action or n.name or n.id}:{n.side or 'unknown'}"
            motor_side.setdefault(key, []).append(conn.index[n.id])
        self.motor_side_idx = {k: np.asarray(v, dtype=int)
                               for k, v in motor_side.items()}
        self.n = conn.n
        self._warm = None
        self._cruise_pop = None

    def _input(self, channels):
        inp = self.np.zeros(self.n)
        for ch, v in channels.items():
            idx = self.channel_idx.get(ch)
            if idx is not None and len(idx):
                inp[idx] = self.np.maximum(inp[idx],
                                           max(0.0, min(1.0, v)))
        return inp

    def _step(self, a, inp, steps):
        np = self.np
        for _ in range(steps):
            a = 0.35 * a + 0.65 * np.tanh(1.6 * (inp + self.W @ a))
        return a

    def _pop(self, a):
        return {k: float(a[idx].mean()) if len(idx) else 0.0
                for k, idx in self.motor_idx.items()}

    def _pop_side(self, a):
        return {k: float(a[idx].mean()) if len(idx) else 0.0
                for k, idx in self.motor_side_idx.items()}

    def warm(self):
        if self._warm is None:
            inp = self._input(CRUISE_CHANNELS)
            self._warm = self._step(self.np.zeros(self.n), inp,
                                    WARMUP_STEPS)
            self._cruise_pop = self._pop(self._warm)
        return self._warm, self._cruise_pop


def _fast_engine(conn):
    eng = _FAST_CACHE.get(id(conn))
    if eng is None:
        eng = _FastEngine(conn)
        _FAST_CACHE.clear()
        _FAST_CACHE[id(conn)] = eng
    return eng


def _run_trial_fast(conn, brain_source, ramp_ticks, gf_cut, seed):
    import numpy as np
    eng = _fast_engine(conn)
    rng = random.Random(seed)
    peak = rng.uniform(0.92, 1.0)
    warm, cruise_pop = eng.warm()
    cruise_side = eng._pop_side(warm)
    # Modelled trial variation, paired across intact/cut by seed.
    noise = np.random.default_rng(seed).normal(0.0, 0.01, eng.n)
    activation = warm + noise
    filt = CommandFilter()
    if gf_cut:
        cruise_pop = {**cruise_pop, "escape_jump": 0.0}
        cruise_side = {**cruise_side, "escape_jump:left": 0.0,
                       "escape_jump:right": 0.0}
    filt.update(decode_calibrated(cruise_pop, CRUISE_CHANNELS,
                                  brain_source=brain_source,
                                  mode="rate",
                                  population_by_side=cruise_side),
                1.0 / TICK_HZ)
    latency_ticks = None
    peak_escape = peak_iface = 0.0
    peak_conn = -999.0
    final = {}
    for tick in range(1, MAX_TICKS + 1):
        looming = peak * min(1.0, tick / ramp_ticks)
        channels = {**CRUISE_CHANNELS, "looming": looming,
                    "vision_left": 0.8 * looming,
                    "vision_right": 0.8 * looming,
                    "mechanosensory": 0.5 * looming}
        activation = eng._step(activation, eng._input(channels),
                               STEPS_PER_TICK)
        pop = eng._pop(activation)
        side = eng._pop_side(activation)
        if gf_cut:
            pop = {**pop, "escape_jump": 0.0}
            side = {**side, "escape_jump:left": 0.0,
                    "escape_jump:right": 0.0}
        raw = decode_calibrated(pop, channels,
                                brain_source=brain_source, mode="rate",
                                population_by_side=side)
        commands = filt.update(raw, 1.0 / TICK_HZ)
        comp = raw["components"]["escape"]
        peak_escape = max(peak_escape, commands["escape"])
        peak_conn = max(peak_conn, comp["connectome"])
        peak_iface = max(peak_iface, comp["interface_looming"])
        final = {"escape": commands["escape"],
                 "connectome": comp["connectome"],
                 "interface": comp["interface_looming"]}
        if latency_ticks is None and commands["escape"] >= ESCAPE_THRESHOLD:
            latency_ticks = tick
        if tick >= ramp_ticks + 18 and latency_ticks is not None:
            break
    return {
        "ramp_ticks": ramp_ticks,
        "condition": "gf_cut" if gf_cut else "gf_intact",
        "seed": seed,
        "looming_peak": round(peak, 4),
        "escaped": latency_ticks is not None,
        "latency_ticks": latency_ticks,
        "latency_sim_ms": (round(latency_ticks * 1000.0 / TICK_HZ, 1)
                           if latency_ticks is not None else None),
        "peak_escape": round(peak_escape, 4),
        "peak_escape_connectome": round(peak_conn, 4),
        "peak_escape_interface": round(peak_iface, 4),
        "final_escape": round(final.get("escape", 0.0), 4),
        "final_escape_connectome": round(final.get("connectome", 0.0), 4),
        "final_escape_interface": round(final.get("interface", 0.0), 4),
    }


def _summarise(trials):
    lat = [t["latency_ticks"] for t in trials if t["escaped"]]
    return {
        "trials": len(trials),
        "escape_probability": (round(len(lat) / len(trials), 3)
                               if trials else None),
        "latency_ticks_median": (statistics.median(lat) if lat else None),
        "latency_ticks_mean": (round(statistics.fmean(lat), 2)
                               if lat else None),
        "latency_ticks_sd": (round(statistics.pstdev(lat), 2)
                             if len(lat) > 1 else 0.0 if lat else None),
        "latency_ticks_min": min(lat) if lat else None,
        "latency_ticks_max": max(lat) if lat else None,
        "latency_sim_ms_median": (
            round(statistics.median(lat) * 1000.0 / TICK_HZ, 1)
            if lat else None),
        "peak_escape_connectome_mean": round(
            statistics.fmean(t["peak_escape_connectome"]
                             for t in trials), 4) if trials else None,
        "peak_escape_interface_mean": round(
            statistics.fmean(t["peak_escape_interface"]
                             for t in trials), 4) if trials else None,
    }


def run_giant_fiber_experiment(conn, brain_source="malecns",
                               ramp_ticks=DEFAULT_RAMP_TICKS,
                               trials_per_cell=8, seed_base=20261230,
                               progress=None):
    """Speed sweep x intact/cut. Deterministic for a given seed_base."""
    trials_per_cell = max(1, min(24, int(trials_per_cell)))
    ramps = [max(1, min(64, int(r))) for r in ramp_ticks][:8] \
        or list(DEFAULT_RAMP_TICKS)
    try:
        _fast_engine(conn)
        run_trial = _run_trial_fast
    except Exception:
        run_trial = _run_trial  # stdlib fallback, slower but correct
    total = len(ramps) * 2 * trials_per_cell
    trials = []
    for ramp in ramps:
        for gf_cut in (False, True):
            for i in range(trials_per_cell):
                # Same seed across intact/cut: paired trials, so the
                # delta isolates the ablation, not trial variation.
                seed = seed_base + ramp * 1000 + i
                trials.append(run_trial(conn, brain_source, ramp,
                                        gf_cut, seed))
                if progress is not None:
                    progress(len(trials), total)
    summary = []
    for ramp in ramps:
        row = {"ramp_ticks": ramp,
               "approach": ("fast" if ramp <= 4 else
                            "medium" if ramp <= 16 else "slow")}
        intact = [t for t in trials if t["ramp_ticks"] == ramp
                  and t["condition"] == "gf_intact"]
        cut = [t for t in trials if t["ramp_ticks"] == ramp
               and t["condition"] == "gf_cut"]
        row["gf_intact"] = _summarise(intact)
        row["gf_cut"] = _summarise(cut)
        li = row["gf_intact"]["latency_ticks_median"]
        lc = row["gf_cut"]["latency_ticks_median"]
        row["delta"] = {
            "latency_ticks_median_cut_minus_intact":
                (lc - li) if li is not None and lc is not None else None,
            "peak_escape_connectome_cut_minus_intact": round(
                row["gf_cut"]["peak_escape_connectome_mean"]
                - row["gf_intact"]["peak_escape_connectome_mean"], 4),
            "peak_escape_interface_cut_minus_intact": round(
                row["gf_cut"]["peak_escape_interface_mean"]
                - row["gf_intact"]["peak_escape_interface_mean"], 4),
            "note": "Interface term is unchanged by design; any "
                    "latency/escape delta is the DNp01 connectome "
                    "contribution only.",
        }
        summary.append(row)
    return {
        "kind": "giant_fiber_escape_experiment_modelled",
        "brain_source": brain_source,
        "gf_neurons": gf_neuron_ids(conn),
        "mode": "connectome_rate",
        "tick_hz": TICK_HZ,
        "escape_threshold": ESCAPE_THRESHOLD,
        "trials_per_cell": trials_per_cell,
        "protocol": "Cruise warm-up, looming ramp to peak 0.92-1.0 "
                    "over ramp_ticks at 18 Hz; latency = first tick "
                    "filtered escape >= 0.3. Paired seeds intact/cut. "
                    "Modelled trial variation: activation noise "
                    "sd 0.01 + peak jitter. Sim ms = ticks*55.6, "
                    "NOT biological ms.",
        "summary": summary,
        "trials": trials,
    }


def experiment_csv(result: dict) -> str:
    """Per-trial CSV (also generated client-side for download)."""
    buf = io.StringIO()
    fields = ["ramp_ticks", "condition", "seed", "looming_peak",
              "escaped", "latency_ticks", "latency_sim_ms",
              "peak_escape", "peak_escape_connectome",
              "peak_escape_interface", "final_escape",
              "final_escape_connectome", "final_escape_interface"]
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    for t in result.get("trials", []):
        writer.writerow({k: t.get(k) for k in fields})
    return buf.getvalue()


# Published values for the validation panel. Every row is labelled
# measured (published) vs modelled (this sim); sim values are filled
# from the experiment summary by the UI, never hard-coded here.
VALIDATION_PANEL = [
    {
        "measure": "Giant-fiber (short-mode) escape delay",
        "published": "25-30 ms",
        "source": "von Reyn et al., Nat Neurosci 2014",
        "doi": "10.1038/nn.3741",
        "sim_key": "gf_intact_latency",
        "note": "Measured in real flies. Sim latency is in 18 Hz "
                "ticks (sim ms), a different timescale -- compare "
                "intact-vs-cut direction, not absolute ms.",
    },
    {
        "measure": "Non-giant-fiber (long-mode) escape delay",
        "published": "~45 ms (short mode ~8 ms faster on average)",
        "source": "von Reyn et al., Nat Neurosci 2014",
        "doi": "10.1038/nn.3741",
        "sim_key": "gf_cut_latency",
        "note": "Cutting GF in real flies removes short-mode escapes; "
                "in the sim the labelled interface term still "
                "escapes, so cut latency may not rise -- that gap "
                "is shown, not hidden.",
    },
    {
        "measure": "Looming jump timing vs angular size",
        "published": "Jump timing tracks looming angular size / "
                     "time-to-collision",
        "source": "Fotowat et al., J Neurophysiol 2009",
        "doi": "10.1152/jn.00073.2009",
        "sim_key": "speed_sweep",
        "note": "Sim looming is normalised proximity, not angular "
                "size; the sweep tests speed dependence only.",
    },
    {
        "measure": "LPLC2 = looming size, LC4 = looming speed into GF",
        "published": "LPLC2 encodes angular size, LC4 encodes "
                     "angular velocity; GF sums both",
        "source": "Ache et al., Curr Biol 2019",
        "doi": "10.1016/j.cub.2019.01.079",
        "sim_key": "extract_inputs",
        "note": "MaleCNS extract includes LPLC2/LC4 pools; their "
                "size/speed tuning is not fitted in this rate model.",
    },
    {
        "measure": "Flying landing response delay",
        "published": "~150 ms",
        "source": "Ache et al., Curr Biol 2019 (landing DNs)",
        "doi": "10.1016/j.cub.2019.01.079",
        "sim_key": None,
        "note": "No landing-DN readout in this sim; listed so the "
                "panel does not cherry-pick only matching rows.",
    },
]


def honesty_info(brain_source="malecns") -> dict:
    """'What I made up' panel content (video-extracted honesty)."""
    return {
        "title": "What I made up",
        "real": [
            "Connectome wiring: MaleCNS v1.0 subcircuit "
            "(7,998 neurons / 327,173 edges, CC BY 4.0) with "
            "DNp01 giant fiber, LPLC2/LC4 looming inputs."
            if brain_source == "malecns" else
            "Connectome wiring: FlyWire FAFB v783 subcircuit "
            "(1,447 neurons / 23,324 edges, CC BY-NC 4.0).",
            "Sensory/motor action labels from dataset annotations "
            "(heuristic mapping, documented in DATA_LICENSE.md).",
        ],
        "made_up": [
            "Interface steering/escape terms: bilateral odor-approach, "
            "vision-avoid and looming-escape floor are hand-set "
            "coefficients, labelled interface_not_connectome_not_"
            "biology in every payload. Most turn sign/magnitude is "
            "interface, not connectome -- the connectome does not "
            "steer alone.",
            "Decoder calibration: population gains, E/I rebalancing "
            "(inhibitory_gain 0.6) and the MaleCNS measured cruise "
            "escape baseline subtraction are interface calibration, "
            "not biology.",
            "Activity is modelled: abstract rate / LIF dynamics, not "
            "fitted biophysics; transmitter signs are predicted, "
            "not measured per synapse.",
            "Taste intensity drives the real 211-neuron MaleCNS "
            "gustatory pool, but annotations carry no sweet/bitter "
            "valence and there is no proboscis motor pool -- "
            "valence, feeding and proboscis extension are modelled "
            "interface terms.",
            "Odor->food learning is a labelled Rescorla-Wagner "
            "associative weight (modelled plasticity), not "
            "mushroom-body learning and not connectome output.",
            "MaleCNS turn readout is an evoked composite of three "
            "motor pools' side differences with measured cruise "
            "baselines subtracted (readout selection + interface "
            "gains); odor sign still comes from the interface term "
            "because the graph does not lateralise odor correctly.",
            "World, body physics, looming channel and experiment "
            "trial variation are modelled; sim latency ticks are "
            "not biological milliseconds.",
            "LLM text is a grounded readout of sim state, validated "
            "against the snapshot; it does not steer the fly.",
        ],
    }
