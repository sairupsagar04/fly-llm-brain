"""Giant-fiber escape experiment + validation/honesty metadata.

Video-extracted feature (30 Dec 2026, ref youtu.be/f9WxXJ2Bw5A):
looming speed sweep, stimulus->escape latency distribution, and a
"cut giant fiber" ablation with the labelled interface looming
term left unchanged, so the intact-vs-cut delta is the connectome
contribution only. Since 2026-12-31 the cut is TRUE SILENCING:
DNp01 activation is clamped to 0 in propagation every step
(``silenced_ids``), including warm-up, so DNp01 neither fires nor
drives downstream neurons. (Before that it only zeroed the DNp01
decoder readout pool while DNp01 activity remained in the graph;
the live server ``gf_cut`` toggle is still readout-zeroing and is
labelled separately -- do not conflate the two.)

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
- Ablation clamps DNp01 activation to 0 in propagation
  (``silenced_ids``) for warm-up and every trial step. The decoder
  therefore reads escape_jump population mean 0 and, on MaleCNS,
  the calibrated connectome escape component goes negative by the
  cruise-baseline subtraction -- the honest arithmetic of cutting
  a tonically active pool, labelled as such. Downstream neurons
  also lose DNp01 drive, which readout-zeroing did not do.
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


def _simulate(conn, sensory, steps, initial, silenced_ids=None):
    try:
        from .fast import simulate_fast
        return simulate_fast(
            conn, sensory, steps=steps,
            excitatory_gain=EXCITATORY_GAIN,
            inhibitory_gain=RATE_INHIBITORY_GAIN, initial=initial,
            silenced_ids=silenced_ids)
    except RuntimeError:
        return simulate(
            conn, sensory, steps=steps,
            excitatory_gain=EXCITATORY_GAIN,
            inhibitory_gain=RATE_INHIBITORY_GAIN, initial=initial,
            silenced_ids=silenced_ids)


def gf_neuron_ids(conn) -> list:
    """DNp01 giant-fiber neuron ids present in this extract."""
    return [n.id for n in conn.neurons if n.name == "DNp01"]


def _run_trial(conn, brain_source, ramp_ticks, gf_cut, seed):
    rng = random.Random(seed)
    peak = rng.uniform(0.92, 1.0)
    # True silencing: DNp01 clamped in propagation, warm-up included.
    silenced = gf_neuron_ids(conn) if gf_cut else None
    warm = _simulate(conn, sensory_from_channels(conn, CRUISE_CHANNELS),
                     WARMUP_STEPS, None, silenced_ids=silenced)
    activation = [v + rng.gauss(0.0, 0.01) for v in warm.final]
    for nid in silenced or ():
        activation[conn.index[nid]] = 0.0
    filt = CommandFilter()
    # Seed the filter at cruise so latency is stimulus-driven, not a
    # filter ramp from zero (same convention as the live session's
    # first-tick seeding after warm-up).
    cruise_pop = warm.motor_population_readout(conn)
    cruise_side = warm.motor_population_by_side(conn)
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
                        STEPS_PER_TICK, activation,
                        silenced_ids=silenced)
        activation = list(sim.final)
        pop = sim.motor_population_readout(conn)
        side = sim.motor_population_by_side(conn)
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
        "ablation_kind": ("true_silencing_clamp_in_propagation"
                          if gf_cut else "none"),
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
        self._warm = {}
        self.gf_idx = np.asarray(
            [conn.index[i] for i in gf_neuron_ids(conn)], dtype=int)

    def _input(self, channels):
        inp = self.np.zeros(self.n)
        for ch, v in channels.items():
            idx = self.channel_idx.get(ch)
            if idx is not None and len(idx):
                inp[idx] = self.np.maximum(inp[idx],
                                           max(0.0, min(1.0, v)))
        return inp

    def _step(self, a, inp, steps, silenced_idx=None):
        np = self.np
        if silenced_idx is not None and len(silenced_idx):
            a = a.copy(); a[silenced_idx] = 0.0
            inp = inp.copy(); inp[silenced_idx] = 0.0
        for _ in range(steps):
            a = 0.35 * a + 0.65 * np.tanh(1.6 * (inp + self.W @ a))
            if silenced_idx is not None and len(silenced_idx):
                a[silenced_idx] = 0.0
        return a

    def _pop(self, a):
        return {k: float(a[idx].mean()) if len(idx) else 0.0
                for k, idx in self.motor_idx.items()}

    def _pop_side(self, a):
        return {k: float(a[idx].mean()) if len(idx) else 0.0
                for k, idx in self.motor_side_idx.items()}

    def warm(self, gf_cut=False):
        # Separate warm-ups: silenced DNp01 changes the cruise
        # steady state downstream, not just the decoder pool.
        if gf_cut not in self._warm:
            inp = self._input(CRUISE_CHANNELS)
            sil = self.gf_idx if gf_cut else None
            warm = self._step(self.np.zeros(self.n), inp,
                              WARMUP_STEPS, silenced_idx=sil)
            self._warm[gf_cut] = (warm, self._pop(warm))
        return self._warm[gf_cut]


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
    warm, cruise_pop = eng.warm(gf_cut=gf_cut)
    cruise_side = eng._pop_side(warm)
    # Modelled trial variation, paired across intact/cut by seed.
    noise = np.random.default_rng(seed).normal(0.0, 0.01, eng.n)
    activation = warm + noise
    silenced_idx = eng.gf_idx if gf_cut else None
    if silenced_idx is not None and len(silenced_idx):
        activation[silenced_idx] = 0.0
    filt = CommandFilter()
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
                               STEPS_PER_TICK,
                               silenced_idx=silenced_idx)
        pop = eng._pop(activation)
        side = eng._pop_side(activation)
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
        "ablation_kind": ("true_silencing_clamp_in_propagation"
                          if gf_cut else "none"),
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
        "ablation": {
            "kind": "true_silencing_clamp_in_propagation",
            "silenced_ids": gf_neuron_ids(conn),
            "note": "gf_cut clamps DNp01 activation to 0 every "
                    "propagation step incl. warm-up (silenced_ids); "
                    "downstream loses DNp01 drive. Not readout "
                    "zeroing (the live server gf_cut toggle remains "
                    "readout-zeroing, labelled separately).",
        },
        "mode": "connectome_rate",
        "tick_hz": TICK_HZ,
        "escape_threshold": ESCAPE_THRESHOLD,
        "trials_per_cell": trials_per_cell,
        "protocol": "Cruise warm-up, looming ramp to peak 0.92-1.0 "
                    "over ramp_ticks at 18 Hz; gf_cut = DNp01 "
                    "true silencing in propagation; latency = first tick "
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
            "Giant-fiber experiment cut is true silencing (DNp01 "
            "clamped in propagation); the labelled interface "
            "looming term still escapes in the cut condition, so "
            "cut latency/escape is not a pure non-GF pathway "
            "measurement. The live gf_cut toggle is readout-"
            "zeroing only and is labelled separately.",
            "LLM text is a grounded readout of sim state, validated "
            "against the snapshot; it does not steer the fly.",
        ],
    }


# --- LC10a -> AOTU019/AOTU025 -> DNa01/DNa02 path audit + chase ---
# Pre-registered adoption rule (fixed 2026-12-31 before held-out
# seeded evaluation; gain/baselines in decoder were set from the
# deterministic no-noise protocol, held-out seeds are disjoint):
# primary metric = held-out lateralisation of the decoder turn
# connectome component under direct LC10a pool injection,
# (mean turn right-dot - mean turn left-dot)/2; secondary = sign
# accuracy (|turn| >= 0.05 in the dot direction). Adopt DNa02 R-L
# as an opt-in pursuit readout iff lateralisation_dna02 >
# lateralisation_dna01 AND sign_accuracy_dna02 >= 0.90 on held-out
# seeds. Switching the DEFAULT turn readout additionally requires
# non-inferior vision-channel lateralisation vs the composite --
# evaluated in docs/lc10-path-audit.md from the null-bench protocol
# (it is not met; composite stays default). LC10a injection is a
# labelled interface sensory mapping: in this extract LC10a is an
# interneuron pool not driven by the vision channels (LC4 is), so
# a chase-dot stimulus must drive LC10a directly, exactly as
# looming drives LPLC2. That mapping is interface, not biology;
# everything downstream of LC10a is graph propagation.
LC10_TYPES = ("LC10a", "AOTU019", "AOTU025", "DNa01", "DNa02")
LC10_ADOPTION_RULE = {
    "primary_metric": "held-out lateralisation (mean turn "
                      "right-dot - mean turn left-dot)/2, decoder "
                      "turn connectome component, pure mode",
    "secondary_metric": "sign accuracy: |turn|>=0.05 toward dot",
    "adopt_opt_in_pursuit_readout_if": "lateralisation_dna02 > "
        "lateralisation_dna01 and sign_accuracy_dna02 >= 0.90 "
        "on held-out seeds",
    "switch_default_only_if": "additionally non-inferior "
        "vision-channel lateralisation vs composite readout",
    "held_out_seed_base": 20270101,
    "gain_baseline_source": "deterministic no-noise protocol "
        "(decoder.DNA_CANDIDATE_CALIBRATION), disjoint from "
        "held-out seeds",
}


def _type_side_indices(conn, name, side=None):
    return [i for i, n in enumerate(conn.neurons)
            if n.name == name and (side is None or n.side == side)]


def lc10_path_audit(conn) -> dict:
    """Structural audit of LC10a/AOTU/DNa paths in the loaded extract.

    Edge weights are post-normalised signed weights as loaded (rows
    sum to ~1 in |w|); ``sum_weight`` over a pool->pool block is
    therefore comparable across blocks into the same post pool, not
    a synapse count. The shipped MaleCNS extract was built with
    min_synapses=5 (data-malecns/provenance.json), so every edge
    here already passed the >=5 raw-synapse filter; raw feather
    re-check requires pyarrow (tools/lc10_path_audit.py --raw-dir).
    """
    outgoing = [[] for _ in range(conn.n)]
    for post in range(conn.n):
        for k in range(conn.indptr[post], conn.indptr[post + 1]):
            outgoing[conn.indices[k]].append((post, conn.weights[k]))
    pools = {}
    for name in LC10_TYPES:
        pools[name] = {
            side: [conn.neurons[i].id
                   for i in _type_side_indices(conn, name, side)]
            for side in ("left", "right")}
        pools[name]["total"] = sum(
            len(pools[name][s]) for s in ("left", "right"))
        ns = [n for n in conn.neurons if n.name == name]
        pools[name]["roles"] = sorted({n.role for n in ns})
        pools[name]["transmitters"] = sorted(
            {n.neurotransmitter for n in ns if n.neurotransmitter})
        pools[name]["actions"] = sorted(
            {n.action for n in ns if n.action})

    def block(src, dst):
        rows = []
        for side_src in ("left", "right"):
            for i in _type_side_indices(conn, src, side_src):
                for post, w in outgoing[i]:
                    pn = conn.neurons[post]
                    if pn.name == dst:
                        rows.append((side_src, pn.side, w))
        agg = {}
        for ss, ps, w in rows:
            key = f"{src}:{ss}->{dst}:{ps or 'unknown'}"
            a = agg.setdefault(key, {"edges": 0, "sum_weight": 0.0,
                                     "max_abs_weight": 0.0})
            a["edges"] += 1
            a["sum_weight"] += w
            a["max_abs_weight"] = max(a["max_abs_weight"], abs(w))
        for a in agg.values():
            a["sum_weight"] = round(a["sum_weight"], 6)
            a["mean_weight"] = round(a["sum_weight"] / a["edges"], 6)
            a["max_abs_weight"] = round(a["max_abs_weight"], 6)
        return agg

    direct = {}
    for src in LC10_TYPES:
        for dst in LC10_TYPES:
            if src != dst:
                b = block(src, dst)
                if b:
                    direct[f"{src}->{dst}"] = b
    # Two-hop LC10a -> X -> DNa: sum of weight products, by X type.
    two_hop = {}
    for dna in ("DNa01", "DNa02"):
        by_mid = {}
        total_paths, total_prod = 0, 0.0
        for i in _type_side_indices(conn, "LC10a"):
            for mid, w1 in outgoing[i]:
                for post, w2 in outgoing[mid]:
                    if conn.neurons[post].name == dna:
                        key = conn.neurons[mid].name
                        a = by_mid.setdefault(
                            key, {"paths": 0, "sum_product": 0.0})
                        a["paths"] += 1
                        a["sum_product"] += w1 * w2
                        total_paths += 1
                        total_prod += w1 * w2
        for a in by_mid.values():
            a["sum_product"] = round(a["sum_product"], 8)
        two_hop[f"LC10a->*->{dna}"] = {
            "paths": total_paths,
            "sum_product": round(total_prod, 8),
            "by_intermediate_type": dict(sorted(
                by_mid.items(),
                key=lambda kv: -abs(kv[1]["sum_product"]))),
        }
    lc10_inputs = {"total_in_degree": 0, "sensory_inputs": 0,
                   "by_pre_role": {}}
    for post in _type_side_indices(conn, "LC10a"):
        for k in range(conn.indptr[post], conn.indptr[post + 1]):
            pre = conn.neurons[conn.indices[k]]
            lc10_inputs["total_in_degree"] += 1
            lc10_inputs["by_pre_role"][pre.role] = \
                lc10_inputs["by_pre_role"].get(pre.role, 0) + 1
            if pre.role == "sensory":
                lc10_inputs["sensory_inputs"] += 1
    return {
        "kind": "lc10a_aotu_dna_path_audit_loaded_extract",
        "source_label": conn.source_label,
        "neurons": conn.n, "edges": conn.edges,
        "pools": pools,
        "direct_blocks": direct,
        "two_hop": two_hop,
        "lc10a_inputs": lc10_inputs,
        "weights_note": "post-normalised signed weights as loaded; "
                        "sum_weight comparable across blocks into "
                        "the same post pool, not a synapse count",
        "min_synapses_filter": "shipped MaleCNS extract built "
            "with min_synapses=5 (data-malecns/provenance.json); "
            "every audited edge passed >=5 raw synapses at "
            "extract time",
        "adoption_rule": LC10_ADOPTION_RULE,
    }


def _lc10_conditions(conn, brain_source, seed, peak):
    """Left/right LC10a dot conditions, paired noise (numpy engine).

    Returns {side: {readout: mean turn connectome component}} for
    composite/dna02/dna01 plus named pool means. Protocol matches
    the null bench: cruise warm-up 32 steps, sustained stimulus
    40 ticks x 4 steps, mean of last 10 ticks, pure decoding.
    """
    import numpy as np
    from scipy import sparse
    weights = np.asarray(conn.weights, dtype=float)
    weights = np.where(weights >= 0, weights * EXCITATORY_GAIN,
                       weights * RATE_INHIBITORY_GAIN)
    W = sparse.csr_matrix(
        (weights, np.asarray(conn.indices),
         np.asarray(conn.indptr)), shape=(conn.n, conn.n))
    cruise_ids = [conn.index[i] for i in
                  sensory_from_channels(conn, {"vision_center": 1.0})]
    cruise_inp = np.zeros(conn.n)
    cruise_inp[cruise_ids] = CRUISE_CHANNELS["vision_center"]
    warm = np.zeros(conn.n)
    for _ in range(WARMUP_STEPS):
        warm = 0.35 * warm + 0.65 * np.tanh(
            1.6 * (cruise_inp + W @ warm))
    if seed is not None:
        warm = warm + np.random.default_rng(int(seed)).normal(
            0.0, 0.01, conn.n)
    motor_idx, side_idx = {}, {}
    for neuron in conn.by_role("motor"):
        i = conn.index[neuron.id]
        motor_idx.setdefault(neuron.action or neuron.name
                             or neuron.id, []).append(i)
        side_idx.setdefault(
            f"{neuron.action or neuron.name or neuron.id}:"
            f"{neuron.side or 'unknown'}", []).append(i)
    motor_idx = {k: np.asarray(v, dtype=int)
                 for k, v in motor_idx.items()}
    side_idx = {k: np.asarray(v, dtype=int)
                for k, v in side_idx.items()}
    named_idx = {f"{name}:{side}": np.asarray(
        _type_side_indices(conn, name, side), dtype=int)
        for name in LC10_TYPES for side in ("left", "right")}
    out = {}
    for side in ("left", "right"):
        inp = cruise_inp.copy()
        dot = named_idx[f"LC10a:{side}"]
        if len(dot) == 0:
            raise ValueError(f"no LC10a:{side} pool in extract")
        inp[dot] = np.maximum(inp[dot], peak)
        a = warm.copy()
        rows = []
        for tick in range(40):
            for _ in range(STEPS_PER_TICK):
                a = 0.35 * a + 0.65 * np.tanh(1.6 * (inp + W @ a))
            if tick >= 30:
                pop = {k: float(a[v].mean()) if len(v) else 0.0
                       for k, v in motor_idx.items()}
                pop_side = {k: float(a[v].mean()) if len(v) else 0.0
                            for k, v in side_idx.items()}
                named = {k: float(a[v].mean()) if len(v) else 0.0
                         for k, v in named_idx.items()}
                row = {"named": named}
                for readout in ("composite", "dna02", "dna01"):
                    d = decode_calibrated(
                        pop, CRUISE_CHANNELS,
                        brain_source=brain_source, mode="rate",
                        population_by_side=pop_side,
                        pure_connectome=True,
                        turn_readout=readout,
                        named_populations=named)
                    row[readout] = d["components"]["turn"]["connectome"]
                rows.append(row)
        out[side] = {
            readout: statistics.fmean(r[readout] for r in rows)
            for readout in ("composite", "dna02", "dna01")}
        out[side]["named"] = {
            k: statistics.fmean(r["named"][k] for r in rows)
            for k in named_idx}
    return out


def run_lc10_chase_trials(conn, brain_source="malecns", seeds=50,
                          seed_base=20270101, progress=None) -> dict:
    """Held-out seeded LC10a dot trials: DNa02 vs DNa01 vs composite.

    Paired left/right dot per seed (same noise, same peak jitter
    0.92-1.0). Success: turn <= -0.05 for left dot, >= +0.05 for
    right dot (pre-registered, LC10_ADOPTION_RULE). Deterministic
    no-noise reference included separately, never pooled with
    held-out seeds.
    """
    seeds = int(seeds)
    if seeds < 1:
        raise ValueError("seeds >= 1")
    readouts = ("composite", "dna02", "dna01")
    turns = {r: {"left": [], "right": []} for r in readouts}
    for i in range(seeds):
        seed = int(seed_base) + i
        peak = random.Random(seed).uniform(0.92, 1.0)
        cond = _lc10_conditions(conn, brain_source, seed, peak)
        for r in readouts:
            for side in ("left", "right"):
                turns[r][side].append(cond[side][r])
        if progress is not None:
            progress(i + 1, seeds)
    deterministic = _lc10_conditions(conn, brain_source, None, 1.0)
    summary = {}
    for r in readouts:
        left, right = turns[r]["left"], turns[r]["right"]
        successes = (sum(1 for v in left if v <= -0.05)
                     + sum(1 for v in right if v >= 0.05))
        summary[r] = {
            "mean_turn_left_dot": round(statistics.fmean(left), 6),
            "mean_turn_right_dot": round(statistics.fmean(right), 6),
            "lateralisation": round(
                (statistics.fmean(right)
                 - statistics.fmean(left)) / 2.0, 6),
            "sign_accuracy": round(successes / (2 * seeds), 4),
            "successes": successes, "trials": 2 * seeds,
            "deterministic_turn_left_dot": round(
                deterministic["left"][r], 6),
            "deterministic_turn_right_dot": round(
                deterministic["right"][r], 6),
            "deterministic_lateralisation": round(
                (deterministic["right"][r]
                 - deterministic["left"][r]) / 2.0, 6),
        }
    adopt = bool(
        summary["dna02"]["lateralisation"]
        > summary["dna01"]["lateralisation"]
        and summary["dna02"]["sign_accuracy"] >= 0.90)
    return {
        "kind": "lc10a_chase_dot_held_out_readout_evaluation",
        "brain_source": brain_source,
        "source_label": conn.source_label,
        "seeds": seeds, "seed_base": int(seed_base),
        "held_out": True,
        "protocol": "Direct LC10a left/right pool injection at "
                    "peak 0.92-1.0 (labelled interface sensory "
                    "mapping) + cruise vision_center 0.255; "
                    "warm-up 32 steps, 40 ticks x 4 steps, mean "
                    "last 10; paired noise sd 0.01; pure decoding; "
                    "success |turn|>=0.05 toward dot",
        "adoption_rule": LC10_ADOPTION_RULE,
        "readouts": summary,
        "deterministic_named_pools": {
            side: {k: round(v, 6) for k, v in
                   deterministic[side]["named"].items()}
            for side in ("left", "right")},
        "decision": {
            "adopt_dna02_opt_in_pursuit_readout": adopt,
            "switch_default_readout": False,
            "switch_default_note": "Default switch additionally "
                "requires non-inferior vision-channel "
                "lateralisation vs composite; see "
                "docs/lc10-path-audit.md (not met: DNa02 is a "
                "pursuit-specific readout, composite remains "
                "default for general steering).",
        },
    }
