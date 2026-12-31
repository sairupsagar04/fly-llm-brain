"""Motor readout -> continuous flight commands (the actuator decoder).

The connectome outputs action scores (flight, stop, turn_left, ...).
This decoder is the only place those become body commands, using
opponent differences so inhibitory competition in the graph shows up
as steering instead of co-firing display scores:

  turn   = turn_right - turn_left        (-1 left .. +1 right)
  thrust = flight - stop                 (-1 stop .. +1 full flight)
  escape = escape_jump                   (0..1, floored)
  climb  = flight - walk  (proxy)        pitch derived from thrust

Missing actions read as 0.0 -- never invented. ``raw`` keeps the
original readout for display/audit.

Phase 1 interface filtering: ``CommandFilter`` low-passes the decoded
commands (exponential moving average) with a small deadband so tick-to-tick
decoder jitter does not shake the body. This is actuator/interface
filtering, NOT biology: it cannot create steering signal the readout
does not contain, and the unfiltered commands stay available (payload
``commands_raw``) for audit. Constants are exposed via
``filter_info()`` in /health and every tick payload.

Phase 2 population decoder + calibration (``decode_calibrated``): the
live bridge no longer steers from the max-per-action readout. It uses
the population MEAN per action, per-action interface gains, an E/I
balance calibration inside the sim (inhibitory_gain 0.6, measured --
see ``calibration_info``), and an explicit bilateral-difference
interface term. The bilateral term exists because measurement showed
no single linear readout of this extract gives both odor-approach and
obstacle-avoid: odor side lateralises the flight pool (left/right
means swap) but vision lateralises it the opposite way, and the DNa
turn pools stay right-biased for odor on either side. So the
connectome component is reported separately from the hand-set
interface component in every payload (``command_components``) and the
interface term is labelled ``interface_not_connectome_not_biology``
wherever it appears. It must never be described as connectome
behaviour in UI or README.
"""
from __future__ import annotations
import math

# Time constants (seconds) per core command. Escape is deliberately the
# fastest so filtering never meaningfully delays an escape response;
# turn is the slowest because its readout is the noisiest (2+2 neurons).
FILTER_TAU_S = {"turn": 0.14, "thrust_signed": 0.12, "escape": 0.045,
                "climb": 0.12, "walk": 0.12, "proboscis_extend": 0.12}
# Deadband is applied AFTER temporal smoothing, never before: clipping
# the raw input first would discard small directional cues before the EMA
# can accumulate them, whereas smoothing first lets a consistent weak cue
# build up in the filter state and only suppresses the *output* while the
# smoothed value is still negligible. Revalidated for Phase 2
# (2026-12-28): calibrated turn signals are ~0.15-0.45 and cruise
# |turn| ~0.01, so the 0.004 turn deadband is ~1% of a real steering
# command and cannot deadband steering away; escape deadband 0.004 vs
# looming escape ~0.8 raw. Any future gain reduction must re-run this
# check. The constants are exposed in /health + tick payloads.
FILTER_DEADBAND = {"turn": 0.004, "thrust_signed": 0.005, "escape": 0.004,
                   "climb": 0.005, "walk": 0.005, "proboscis_extend": 0.005}
_FILTERED_KEYS = tuple(FILTER_TAU_S)


def filter_info() -> dict:
    """Filter constants for /health + tick payload (honest labelling)."""
    return {
        "kind": "interface_lowpass_deadband_not_biology",
        "tau_s": dict(FILTER_TAU_S),
        "deadband": dict(FILTER_DEADBAND),
        "note": "EMA low-pass then output deadband on decoded commands; "
                "unfiltered values ride the payload as commands_raw. "
                "Not a biological mechanism. Deadband revalidated "
                "against Phase 2 calibrated signal scale "
                "(turn ~0.15-0.45, cruise |turn| ~0.01).",
    }


def _clamp(v, lo=-1.0, hi=1.0):
    return max(lo, min(hi, float(v)))


# --- Phase 2 calibration constants (all interface, none biology) ---
# E/I balance inside the sim. Measured on the FlyWire extract
# (persistent 30 ticks x 4 steps, gain 1.6, population means):
# inhibitory_gain 1.0 -> cruise escape mean -0.034, looming-world
# escape mean -0.072 (looming INHIBITS the escape pool), cruise turn
# (max readout) +0.023 right-biased. inhibitory_gain 0.6 -> cruise
# escape mean -0.005, looming-world escape mean +0.048 (max +0.090),
# cruise turn ~0.000, no saturation change (saturated fraction 0.000
# in cruise/looming at both). Lower (0.4) buys more escape (+0.123)
# but cruise escape turns positive (+0.013) and vision alone starts
# exciting escape (+0.026) -- disinhibition false positives. 0.6 is
# the measured knee. Spiking uses the same 0.6: DNp01-left then
# spikes intermittently under looming and never in cruise/odor/
# vision, vs never spiking at 1.0.
RATE_INHIBITORY_GAIN = 0.6
SPIKING_INHIBITORY_GAIN = 0.6
EXCITATORY_GAIN = 1.0
# Per-action gains from population mean to command scale. Population
# means on the extract sit at ~0.01-0.06 (most pool members near 0),
# so these are large by construction; they are actuator scaling
# chosen so cruise thrust ~0.16, odor thrust ~0.4, looming thrust
# ~0.8, looming connectome escape ~0.24 before the interface term.
POPULATION_GAINS = {"turn": 4.0, "thrust": 14.0, "escape": 7.0,
                    "walk": 6.0, "proboscis_extend": 6.0}
# Bilateral-difference interface coefficients. Odor: approach --
# turn toward the stronger antenna, saturating in the antenna
# difference (world antenna differences are only ~0.018 for a food
# 3.5 m away at 0.6 rad bearing, hence the 0.016 scale; a one-sided
# channel stimulus saturates at the coefficient). The odor term is
# gated by mean odor strength (floor 0.15, full at 0.40) so the
# ~0.004 antenna difference from distant default foods in cruise
# does not become a constant wander turn. Vision: avoid -- turn
# away from the stronger
# side. Vision-centre: a dead-ahead obstacle gives L~=R, so centre
# proximity above both sides (and above a 0.45 floor, so tonic
# cruise vision_center=0.255 never triggers it) turns toward the
# weaker side, tie-breaking right -- an arbitrary, labelled choice.
# Looming: escape floor proportional to the looming channel; the
# connectome escape component alone (rate ~0.24, spiking
# intermittent ~0-0.42 on spike ticks) does not reliably clear 0.3
# within 4 ticks after the command filter, so this term guarantees
# the reflex while the breakdown shows exactly how much is hand-set.
BILATERAL_COEFFICIENTS = {
    # diff_scale 0.016 (was 0.02): odor soft-cap pooling (world
    # ODOR_CAP, fix B) compresses antenna differences ~13% at
    # placement distances (0.0208 -> 0.0181 at 3.5 m left); this
    # restores the calibrated odor turn without re-saturating.
    "odor_turn": 0.5, "odor_diff_scale": 0.016,
    "odor_gate_floor": 0.15, "odor_gate_span": 0.25,
    "vision_turn": 0.38, "vision_diff_scale": 0.25,
    "vision_center_turn": 0.9, "vision_center_floor": 0.45,
    "looming_escape": 0.55,
    # Gustatory valence (fix B, interface/modelled -- the extract
    # gustatory pool carries taste intensity only -- no sweet/
    # bitter valence in annotations, no proboscis motor pool, so
    # none of this valence is connectome output): bitter turns the fly away from the bitter
    # source's side (dead-ahead tie-breaks right, labelled like the
    # vision-centre tie-break), suppresses thrust and proboscis;
    # feeding (sugar within range, world._taste) extends proboscis.
    "bitter_turn": 0.45, "bitter_thrust": 0.3,
    "feeding_proboscis": 0.85, "sweet_proboscis": 0.45,
    "bitter_proboscis": 0.85,
}
CALIBRATION_KIND = "population_mean_interface_calibration_not_biology"
INTERFACE_KIND = "interface_not_connectome_not_biology"
# Pure-connectome mode (2026-12-31): every hand-set interface
# STEERING term is disabled -- odor approach, learned-odor bias,
# vision avoid, vision-centre tie-break, looming escape floor and
# all gustatory valence terms (bitter turn/thrust/proboscis,
# feeding/sweet proboscis). What remains is the graph population
# readout through the labelled readout calibration (population
# gains, measured cruise baselines, evoked-composite gains) plus
# the climb actuator mapping; those scale graph output, they do
# not inject a steering sign the graph did not produce, and they
# stay labelled interface calibration -- pure mode is NOT a claim
# of unmediated biology. Expect odor steering to fail in pure
# mode on the MaleCNS extract (measured: the graph's odor turn
# component is left-signed for odor on either side); that failure
# is the point of the toggle and must be shown, not patched over.
PURE_CONNECTOME_KIND = "pure_connectome_no_interface_steering"
CALIBRATED_KIND = "calibrated_with_labelled_interface_steering"
DISABLED_IN_PURE_MODE = (
    "interface_odor", "interface_learned", "interface_vision",
    "interface_vision_center", "interface_bitter",
    "interface_looming", "interface_thrust_bitter",
    "interface_feeding", "interface_sweet",
    "interface_proboscis_bitter",
)


def _shares(connectome: float, interface: float) -> dict:
    """|connectome| vs |interface| share of a command component.

    Shares are of absolute magnitudes (signs can oppose); both are
    None when both components are exactly ~0 -- a share of nothing
    is not 50/50 and must not be invented.
    """
    denom = abs(connectome) + abs(interface)
    if denom <= 1e-12:
        return {"connectome_share": None, "interface_share": None}
    return {"connectome_share": abs(connectome) / denom,
            "interface_share": abs(interface) / denom}


def pure_connectome_info() -> dict:
    """Pure-mode contract for /health + tick payloads."""
    return {
        "kind": PURE_CONNECTOME_KIND,
        "default": False,
        "toggle": "WS {type: set_pure_connectome, on: bool}; "
                  "decode_calibrated(pure_connectome=True); "
                  "run_scenario(pure_connectome=True); "
                  "CLI --pure-connectome",
        "disabled_interface_terms": list(DISABLED_IN_PURE_MODE),
        "still_applied": (
            "labelled readout calibration only: population gains, "
            "measured cruise baselines / evoked-composite gains, "
            "command low-pass filter, climb actuator mapping. "
            "These scale graph output; they inject no steering "
            "sign. Pure mode is not unmediated biology."),
        "expected_failure": (
            "Odor approach steering is interface-carried on the "
            "MaleCNS extract (graph odor turn component is "
            "left-signed for odor on either side), so pure mode "
            "is expected to turn wrong/no-way for odor-right. "
            "Vision avoid and looming escape retain a real "
            "connectome component. Shares ride every payload "
            "(command_components.*.connectome_share)."),
    }
# Phase 6 MaleCNS escape calibration (measured 2026-12-30, interface
# calibration NOT biology). Protocol: persistent ticks on the shipped
# MaleCNS extract, cruise channels {vision_center: 0.255}, ticks
# 20-119 of 120, inhibitory_gain 0.6, 4 rate steps / 20 LIF steps per
# tick. Escape-pool (DNp01, 2 neurons) population mean in cruise:
# rate 0.158280 (sd 0.000013), spiking 0.149167 (sd 0.042971,
# discrete spike-count readout). The DNp01 pool is tonically driven
# by cruise vision on this extract, so the FlyWire escape gain (5.0,
# no baseline) read cruise escape 0.791 rate / ~0.83 spiking -- a
# false-positive escape with no threat. MaleCNS therefore subtracts
# the measured per-mode cruise baseline before scaling:
#   escape_connectome = 1.1 * (population_mean - cruise_baseline)
# Gain 1.1 measured against the same protocol: looming population
# mean 0.521383 rate / 0.556667 spiking -> connectome escape
# +0.399/+0.448 (plus the labelled +0.55 interface looming term);
# vision-only 0.236197/0.264167 -> +0.086/+0.127 (small, no cruise
# false positive); odor ~0.157 -> ~0. FlyWire calibration is
# unchanged (its cruise escape population mean is <= 0, no baseline
# needed). Re-derive with tools/measure_escape_baseline.py if the
# extract or gains change.
MALECNS_ESCAPE_CALIBRATION = {
    "kind": "measured_cruise_baseline_subtraction_interface_"
            "calibration_not_biology",
    "baseline_population_mean": {"rate": 0.1583, "spiking": 0.1492},
    # Gain raised 1.1 -> 1.5 on 2026-12-31 (connectome-share pass):
    # looming connectome escape 0.399 -> 0.545 vs unchanged +0.55
    # interface term (share 42% -> 50% pre-clamp); vision-only
    # connectome escape 0.086 -> 0.117 (still below the 0.18/0.3
    # escape thresholds); GF-cut connectome escape -0.237, so the
    # cut condition still escapes on the interface term alone,
    # later -- the non-GF pathway analogue, labelled as interface.
    "gain": 1.5,
    "formula": "escape_connectome = gain * (escape_jump population "
               "mean - cruise_baseline[mode])",
    "protocol": "MaleCNS extract, cruise {vision_center: 0.255}, "
                "persistent ticks 20-119/120, inhibitory_gain 0.6; "
                "rate baseline 0.158280 sd 0.000013, spiking "
                "0.149167 sd 0.042971; looming mean 0.521383 rate / "
                "0.556667 spiking, vision-only 0.236197/0.264167. "
                "Measured 2026-12-30; re-derive via "
                "tools/measure_escape_baseline.py.",
}
# MaleCNS evoked composite turn readout (2026-12-31, connectome-
# share pass). The old readout (gain 4 x DNa right-left population
# difference) read turn_connectome -0.022/-0.020 for odor L/R and
# +0.001/-0.030 for vision L/R on MaleCNS: tiny, tonically
# left-biased, and the wrong sign for odor-right. Measurement
# (persistent ticks 20-119/120, cruise {vision_center: 0.255},
# inhibitory_gain 0.6) showed the graph DOES lateralise vision in
# three motor pools once the tonic cruise baseline is subtracted:
# DNa difference, DNb walk side difference, and DNp01 escape side
# difference (turn away from the more active giant fiber). The
# composite below is those measured evoked deltas with interface
# gains -- readout selection + scaling, NOT biology and NOT a
# claim that these pools are "the turn circuit". Odor still does
# not lateralise correctly in any measured pool (odor-right delta
# stays left-signed), so odor sign remains the labelled interface
# term; the composite only raises the connectome share where the
# graph genuinely carries signal (vision ~0-7% -> ~37-41%).
MALECNS_TURN_CALIBRATION = {
    "kind": "measured_evoked_composite_readout_interface_"
            "calibration_not_biology",
    "baseline_side_differences": {
        # (right - left) population-mean differences in cruise.
        "rate": {"dna": -0.00362, "walk": 0.00724,
                 "escape_side": -0.02490},
        "spiking": {"dna": 0.0, "walk": 0.0,
                    "escape_side": -0.06167},
    },
    "gains": {"dna": 15.0, "walk": 4.0, "escape_side": -0.5},
    "formula": "turn_connectome = 15*(dna_diff - dna_baseline) "
               "+ 4*(walk_diff - walk_baseline) "
               "- 0.5*(escape_side_diff - escape_baseline)",
    "protocol": "MaleCNS extract, cruise {vision_center: 0.255}, "
                "persistent ticks 20-119/120 averaged, "
                "inhibitory_gain 0.6, measured 2026-12-31. "
                "Rate evoked deltas: vision-left dna +0.0039 / "
                "walk +0.0096 / escape_side -0.163; vision-right "
                "-0.0039 / -0.0044 / +0.158; odor-left -0.0019 / "
                "+0.0007 / -0.0003; odor-right -0.0015 / +0.0005 / "
                "+0.0006 (odor-right stays left-signed in the "
                "graph -- disclosed, interface term carries odor "
                "sign). Requires population_by_side; without it "
                "the legacy DNa readout is used and labelled.",
}


# DNa01 vs DNa02 single-type turn readout candidates (2026-12-31,
# LC10a path audit, docs/lc10-path-audit.md). The shipped MaleCNS
# turn readout is the evoked composite above (DNa01+DNa02 pooled
# as turn_left/right + walk + escape-side). The audit found the
# LC10a -> AOTU025 (ipsilateral, excitatory) + LC10a -> AOTU019
# (GABAergic, contralateral inhibition) pathway terminates
# overwhelmingly on DNa02, not DNa01: direct LC10a pool injection
# (labelled interface sensory mapping -- LC10a is not driven by
# the vision channels in this extract) evokes DNa02 R-L
# lateralisation ~0.071 vs DNa01 ~0.005. DNa02 R-L is therefore
# the primary *pursuit* readout candidate and DNa01 the control
# candidate, available opt-in via
# decode_calibrated(turn_readout="dna02"|"dna01",
# named_populations={"DNa02:left":..., "DNa02:right":...}).
# It is NOT the default: on vision/odor channel stimuli DNa02 R-L
# evoked deltas are tiny/wrong-signed (vision lateralisation
# evoked ~-0.003, odor ~0), so replacing the composite would
# degrade general steering. Adoption rule + held-out seeded
# evaluation: docs/lc10-path-audit.md. Baselines/gain are
# interface calibration, not biology; gain 5.0 for both types so
# the comparison is not gain-tuned per candidate (LC10 dot turn
# then reads ~-/+0.35 for DNa02, ~-/+0.03 for DNa01).
DNA_CANDIDATE_CALIBRATION = {
    "kind": "measured_cruise_baseline_single_type_readout_"
            "interface_calibration_not_biology",
    "gain": 5.0,
    "baseline_right_minus_left": {
        "rate": {"DNa02": -0.01184, "DNa01": 0.00461},
        # Spiking baselines unmeasured: 0.0 is a stated placeholder,
        # not a measurement; do not use dna readouts in spiking
        # mode for quantitative claims until re-derived.
        "spiking": {"DNa02": 0.0, "DNa01": 0.0},
    },
    "formula": "turn_connectome = 5.0 * ((type:right - type:left)"
               " - cruise_baseline_RL[type][mode])",
    "protocol": "MaleCNS extract, cruise {vision_center: 0.255} "
                "warm-up 32 steps, sustained condition 40 ticks "
                "x 4 steps, mean last 10 ticks, inhibitory_gain "
                "0.6, measured 2026-12-31 (tools/lc10_path_audit.py).",
    "default": "composite (unchanged); dna02/dna01 are opt-in "
               "pursuit-readout candidates only",
}
TURN_READOUTS = ("composite", "dna02", "dna01")


def calibration_info(brain_source="flywire", calibration_basis=None) -> dict:
    """Phase 2 calibration constants for /health + tick payload."""
    return {
        "brain_source": brain_source,
        "calibration_basis": calibration_basis or (
            "measured_on_flywire_extract" if brain_source == "flywire"
            else "measured_on_malecns_extract_cruise_escape_baseline"
            if brain_source == "malecns"
            else "custom_unmeasured"),
        "escape_calibration": (
            dict(MALECNS_ESCAPE_CALIBRATION)
            if brain_source == "malecns" else {
                "kind": "population_gain_no_baseline",
                "gain": POPULATION_GAINS["escape"],
                "formula": "escape_connectome = gain * escape_jump "
                           "population mean",
            }),
        "dna_candidate_readouts": dict(DNA_CANDIDATE_CALIBRATION),
        "turn_calibration": (
            dict(MALECNS_TURN_CALIBRATION)
            if brain_source == "malecns" else {
                "kind": "population_gain_no_baseline",
                "gain": POPULATION_GAINS["turn"],
                "formula": "turn_connectome = gain * (turn_right - "
                           "turn_left population means)",
            }),
        "kind": CALIBRATION_KIND,
        "readout": "population_mean_per_action (max-per-action kept "
                   "as motor_raw for audit)",
        "gains": dict(POPULATION_GAINS),
        "ei_balance": {
            "excitatory_gain": EXCITATORY_GAIN,
            "rate_inhibitory_gain": RATE_INHIBITORY_GAIN,
            "spiking_inhibitory_gain": SPIKING_INHIBITORY_GAIN,
            "justification": "Measured on the FlyWire extract: at "
                "inhibitory_gain 1.0 looming inhibits the escape "
                "pool (mean -0.072) and cruise turn is +0.023 "
                "right-biased; at 0.6 cruise turn ~0, looming "
                "escape mean +0.048/max +0.090, cruise escape "
                "still <=0, and spiking DNp01 can spike under "
                "looming (never at 1.0). At 0.4 cruise/vision "
                "escape false positives appear. Post-normalisation "
                "distorts E/I balance; this rebalances the "
                "interface, it is not a biological E/I measurement.",
        },
        "bilateral_coefficients": dict(BILATERAL_COEFFICIENTS),
        "bilateral_kind": INTERFACE_KIND,
        "pure_connectome": pure_connectome_info(),
        "note": "Population gains, E/I rebalancing, the "
                "bilateral-difference term (odor approach, vision "
                "avoid, looming escape floor) and the gustatory "
                "valence terms (bitter turn/thrust/proboscis "
                "suppression, feeding proboscis extension -- the "
                "MaleCNS extract's 211 gustatory neurons carry "
                "taste intensity only; annotations have no "
                "sweet/bitter valence, and there is no proboscis "
                "motor pool) are "
                "hand-set "
                "interface calibration, NOT connectome output and "
                "NOT biology. Every tick payload splits turn/escape "
                "into connectome vs interface components "
                "(command_components); only the connectome "
                "component comes from the graph. No single linear "
                "readout of this extract gives both odor-approach "
                "and obstacle-avoid (flight-pool lateralisation "
                "flips sign between odor and vision), which is why "
                "the interface term exists and is labelled.",
    }


def decode_motor(motor: dict) -> dict:
    g = lambda k: float(motor.get(k, 0.0) or 0.0)
    turn = _clamp(g("turn_right") - g("turn_left"))
    thrust = _clamp(g("flight") - g("stop"))
    escape = _clamp(g("escape_jump"), 0.0, 1.0)
    walk = _clamp(g("walk"), 0.0, 1.0)
    proboscis = _clamp(g("proboscis_extend"), 0.0, 1.0)
    return {
        "turn": turn,
        "left_turn": _clamp(-turn, 0.0, 1.0),
        "right_turn": _clamp(turn, 0.0, 1.0),
        "thrust": _clamp(thrust, 0.0, 1.0),
        "thrust_signed": thrust,
        "escape": escape,
        "climb": _clamp(g("flight") - g("walk")),
        "dive": _clamp(g("stop") - g("flight"), 0.0, 1.0),
        "pitch": _clamp(-thrust * 0.35, -0.65, 0.65),
        "walk": walk,
        "proboscis_extend": proboscis,
        "raw": dict(motor),
    }


def decode_calibrated(population: dict, channels: dict,
                      brain_source: str = "flywire",
                      mode: str = "rate",
                      population_by_side: dict | None = None,
                      pure_connectome: bool = False,
                      turn_readout: str = "composite",
                      named_populations: dict | None = None) -> dict:
    """Population-mean readout + labelled interface terms -> commands.

    ``population`` is ``motor_population_readout`` (mean per action);
    ``channels`` is the sensory channel dict injected into the graph
    this tick (odor_left/right, vision_left/center/right, looming).
    Returns the same command keys as ``decode_motor`` plus
    ``components``: the connectome vs interface split for turn and
    escape (and thrust), so no consumer can mistake the hand-set
    bilateral term for graph output. ``total_raw`` is the clamped
    sum that feeds the command filter; ``pre_clamp_total`` keeps the
    unclamped sum so the split always adds up for audit.

    ``pure_connectome=True`` disables EVERY interface steering term
    (odor/learned/vision/vision-centre/bitter turn, looming escape
    floor, bitter thrust, feeding/sweet/bitter proboscis): the
    applied interface components are exactly 0.0, the would-be
    values are kept under ``components.interface_disabled_would_be``
    for audit, and ``steering_mode``/``pure_connectome``/per-command
    ``connectome_share`` ride the result. Readout calibration
    (gains/baselines) still scales graph output -- see
    ``pure_connectome_info``.

    ``turn_readout="dna02"|"dna01"`` replaces the composite turn
    connectome component with the single-type R-L readout (see
    ``DNA_CANDIDATE_CALIBRATION``); it requires
    ``named_populations`` with ``"DNa02:left"/"DNa02:right"`` (or
    DNa01) population means and raises without them -- never a
    silent fallback to the composite, which would mislabel the
    readout. Default ``"composite"`` is unchanged.
    """
    g = lambda k: float(population.get(k, 0.0) or 0.0)
    ch = lambda k: _clamp(float(channels.get(k, 0.0) or 0.0), 0.0, 1.0)
    gains, bil = POPULATION_GAINS, BILATERAL_COEFFICIENTS

    # Connectome components: opponent differences of population means.
    turn_conn = gains["turn"] * (g("turn_right") - g("turn_left"))
    turn_readout_label = "legacy_dna_population_gain"
    turn_evoked = None
    if brain_source == "malecns" and population_by_side:
        # Evoked composite readout (see MALECNS_TURN_CALIBRATION):
        # measured cruise baselines subtracted from three motor
        # pools' side differences. All inputs are graph population
        # means; gains/baselines are interface calibration.
        _mk = "spiking" if "spiking" in str(mode) else "rate"
        _base = MALECNS_TURN_CALIBRATION[
            "baseline_side_differences"][_mk]
        _gains = MALECNS_TURN_CALIBRATION["gains"]
        _bs = lambda k: float(population_by_side.get(k, 0.0) or 0.0)
        _diffs = {
            "dna": g("turn_right") - g("turn_left"),
            "walk": _bs("walk:right") - _bs("walk:left"),
            "escape_side": _bs("escape_jump:right")
                           - _bs("escape_jump:left"),
        }
        turn_evoked = {k: _diffs[k] - _base[k] for k in _diffs}
        turn_conn = sum(_gains[k] * turn_evoked[k] for k in _diffs)
        turn_readout_label = "malecns_evoked_composite_dna_walk_escape_side"
    if turn_readout not in TURN_READOUTS:
        raise ValueError(
            f"turn_readout must be one of {TURN_READOUTS}, "
            f"got {turn_readout!r}")
    if turn_readout != "composite":
        type_name = "DNa02" if turn_readout == "dna02" else "DNa01"
        named = named_populations or {}
        missing = [f"{type_name}:{side}" for side in ("left", "right")
                   if f"{type_name}:{side}" not in named]
        if missing:
            raise ValueError(
                f"turn_readout={turn_readout!r} requires "
                f"named_populations {missing}; refusing silent "
                "fallback to composite readout")
        _mk = "spiking" if "spiking" in str(mode) else "rate"
        _base = DNA_CANDIDATE_CALIBRATION[
            "baseline_right_minus_left"][_mk][type_name]
        _rl = (float(named[f"{type_name}:right"])
               - float(named[f"{type_name}:left"]))
        turn_evoked = {type_name: _rl - _base}
        turn_conn = DNA_CANDIDATE_CALIBRATION["gain"] * (_rl - _base)
        turn_readout_label = f"single_type_{type_name}_right_minus_left"
    thrust_conn = gains["thrust"] * (g("flight") - g("stop"))
    # MaleCNS: subtract the measured per-mode cruise baseline of the
    # tonically-driven DNp01 pool before scaling (see
    # MALECNS_ESCAPE_CALIBRATION). This is interface calibration of
    # the readout, not a connectome change and not biology; the raw
    # population mean, baseline and gain ride the components payload.
    if brain_source == "malecns":
        mode_key = "spiking" if "spiking" in str(mode) else "rate"
        escape_baseline = MALECNS_ESCAPE_CALIBRATION[
            "baseline_population_mean"][mode_key]
        escape_gain = MALECNS_ESCAPE_CALIBRATION["gain"]
    else:
        mode_key = "spiking" if "spiking" in str(mode) else "rate"
        escape_baseline = 0.0
        escape_gain = gains["escape"]
    escape_conn = escape_gain * (g("escape_jump") - escape_baseline)
    walk = _clamp(gains["walk"] * g("walk"), 0.0, 1.0)
    proboscis = _clamp(gains["proboscis_extend"]
                       * g("proboscis_extend"), 0.0, 1.0)

    # Bilateral interface components (NOT connectome, NOT biology).
    odor_diff = ch("odor_right") - ch("odor_left")     # approach: R-L
    odor_mean = 0.5 * (ch("odor_left") + ch("odor_right"))
    odor_gate = _clamp((odor_mean - bil["odor_gate_floor"])
                       / bil["odor_gate_span"], 0.0, 1.0)
    turn_odor = (bil["odor_turn"] * odor_gate * math.tanh(
        odor_diff / bil["odor_diff_scale"]))
    # Learned odor->food association bias (flybrain/learning.py):
    # bounded Rescorla-Wagner weight supplied as a channel, applied
    # like the odor term. Modelled plasticity, NOT connectome.
    learned_bias = _clamp(
        float(channels.get("learned_odor_bias", 0.0) or 0.0), 0.0, 0.18)
    turn_learned = (learned_bias * odor_gate * math.tanh(
        odor_diff / bil["odor_diff_scale"]))
    vision_diff = ch("vision_left") - ch("vision_right")  # avoid: L-R
    turn_vision = bil["vision_turn"] * math.tanh(
        vision_diff / bil["vision_diff_scale"])
    center_excess = max(0.0, ch("vision_center") - max(
        ch("vision_left"), ch("vision_right"),
        bil["vision_center_floor"]))
    # Turn toward the weaker side; dead-ahead tie breaks right
    # (arbitrary deterministic choice, labelled in calibration_info).
    center_dir = -1.0 if vision_diff < -0.02 else 1.0
    turn_center = bil["vision_center_turn"] * center_excess * center_dir
    escape_looming = bil["looming_escape"] * ch("looming")
    # Gustatory interface terms (modelled, see coefficients note).
    taste_bitter = ch("taste_bitter")
    bitter_side = _clamp(float(channels.get("bitter_side", 0.0) or 0.0),
                         -1.0, 1.0)
    feeding = ch("feeding")
    if abs(bitter_side) < 0.2:
        turn_bitter = bil["bitter_turn"] * taste_bitter  # tie: right
    else:
        turn_bitter = -bil["bitter_turn"] * taste_bitter * bitter_side
    thrust_bitter = -bil["bitter_thrust"] * taste_bitter
    proboscis_conn = proboscis
    proboscis_feeding = bil["feeding_proboscis"] * feeding
    proboscis_sweet = bil["sweet_proboscis"] * ch("taste_sweet") \
        * (1.0 - taste_bitter)
    proboscis_bitter = -bil["bitter_proboscis"] * taste_bitter
    # Pure-connectome mode: zero every interface steering term
    # BEFORE any total is formed, so no path (turn, escape,
    # thrust, proboscis, and climb via thrust/escape) can leak a
    # hand-set sign. Would-be values are audit-only.
    interface_would_be = None
    if pure_connectome:
        interface_would_be = {
            "interface_odor": turn_odor,
            "interface_learned": turn_learned,
            "interface_vision": turn_vision,
            "interface_vision_center": turn_center,
            "interface_bitter": turn_bitter,
            "interface_looming": escape_looming,
            "interface_thrust_bitter": thrust_bitter,
            "interface_feeding": proboscis_feeding,
            "interface_sweet": proboscis_sweet,
            "interface_proboscis_bitter": proboscis_bitter,
        }
        turn_odor = turn_learned = turn_vision = turn_center = 0.0
        turn_bitter = escape_looming = thrust_bitter = 0.0
        proboscis_feeding = proboscis_sweet = proboscis_bitter = 0.0
    proboscis_pre = proboscis_conn + proboscis_feeding \
        + proboscis_sweet + proboscis_bitter
    proboscis = _clamp(proboscis_pre, 0.0, 1.0)

    turn_pre = turn_conn + turn_odor + turn_learned + turn_vision \
        + turn_center + turn_bitter
    escape_pre = escape_conn + escape_looming
    turn = _clamp(turn_pre)
    thrust_pre = thrust_conn + thrust_bitter
    thrust_signed = _clamp(thrust_pre)
    escape = _clamp(escape_pre, 0.0, 1.0)
    # Climb is an actuator mapping, not a readout: thrust lifts,
    # escape lifts harder, cruise thrust alone roughly holds height
    # (world cruise-altitude rule does the rest). The raw
    # flight-walk opponent is kept in components for audit because
    # under looming walk exceeds flight and would command a dive
    # during escape.
    climb = _clamp(0.55 * thrust_signed + 0.65 * escape - 0.2)
    turn_iface = (turn_odor + turn_learned + turn_vision
                  + turn_center + turn_bitter)
    proboscis_iface = (proboscis_feeding + proboscis_sweet
                       + proboscis_bitter)
    steering_mode = (PURE_CONNECTOME_KIND if pure_connectome
                     else CALIBRATED_KIND)
    shares = {
        "turn": _shares(turn_conn, turn_iface),
        "escape": _shares(escape_conn, escape_looming),
        "thrust": _shares(thrust_conn, thrust_bitter),
        "proboscis_extend": _shares(proboscis_conn, proboscis_iface),
    }
    return {
        "pure_connectome": bool(pure_connectome),
        "steering_mode": steering_mode,
        "shares": shares,
        "turn": turn,
        "left_turn": _clamp(-turn, 0.0, 1.0),
        "right_turn": _clamp(turn, 0.0, 1.0),
        "thrust": _clamp(thrust_signed, 0.0, 1.0),
        "thrust_signed": thrust_signed,
        "escape": escape,
        "climb": climb,
        "dive": _clamp(-thrust_signed, 0.0, 1.0),
        "pitch": _clamp(-thrust_signed * 0.35, -0.65, 0.65),
        "walk": walk,
        "proboscis_extend": proboscis,
        "raw": dict(population),
        "components": {
            "kind": INTERFACE_KIND,
            "pure_connectome": bool(pure_connectome),
            "steering_mode": steering_mode,
            "shares": shares,
            "disabled_interface_terms": (
                list(DISABLED_IN_PURE_MODE) if pure_connectome
                else []),
            "interface_disabled_would_be": interface_would_be,
            "turn": {
                "connectome": turn_conn,
                "readout": turn_readout_label,
                "evoked_deltas": turn_evoked,
                "interface_odor": turn_odor,
                "interface_learned": turn_learned,
                "learned_kind": "modelled_rescorla_wagner_"
                                "plasticity_not_biology",
                "interface_vision": turn_vision,
                "interface_vision_center": turn_center,
                "interface_bitter": turn_bitter,
                "interface_total": turn_iface,
                **shares["turn"],
                "pre_clamp_total": turn_pre,
                "total_raw": turn,
            },
            "escape": {
                "connectome": escape_conn,
                "population_mean": g("escape_jump"),
                "baseline_subtracted": escape_baseline,
                "gain": escape_gain,
                "calibration_kind": (
                    MALECNS_ESCAPE_CALIBRATION["kind"]
                    if brain_source == "malecns"
                    else "population_gain_no_baseline"),
                "brain_source": brain_source,
                "mode": mode_key,
                "interface_looming": escape_looming,
                "interface_total": escape_looming,
                **shares["escape"],
                "pre_clamp_total": escape_pre,
                "total_raw": escape,
            },
            "thrust": {
                "connectome": thrust_conn,
                "interface_bitter": thrust_bitter,
                "interface_total": thrust_bitter,
                **shares["thrust"],
                "pre_clamp_total": thrust_pre,
                "total_raw": thrust_signed,
            },
            "proboscis_extend": {
                "connectome": proboscis_conn,
                "interface_feeding": proboscis_feeding,
                "interface_sweet": proboscis_sweet,
                "interface_bitter": proboscis_bitter,
                "interface_total": proboscis_iface,
                **shares["proboscis_extend"],
                "pre_clamp_total": proboscis_pre,
                "total_raw": proboscis,
                "kind": "modelled_feeding_interface_not_connectome",
            },
            "climb": {
                "connectome_flight_minus_walk": g("flight") - g("walk"),
                "actuator_mapping": "0.55*thrust_signed + "
                                    "0.65*escape - 0.2 (interface)",
                "total_raw": climb,
            },
        },
    }


class CommandFilter:
    """EMA low-pass + deadband over decoded commands (interface filtering).

    Core keys (turn / thrust_signed / escape / climb / walk /
    proboscis_extend) are filtered independently with
    ``alpha = 1 - exp(-dt / tau)``; derived keys (left_turn, right_turn,
    thrust, dive, pitch) are recomputed from the filtered core so the
    payload can never disagree with itself. Deadband applies to the
    smoothed output only -- the internal EMA state always accumulates
    the raw input, so weak directional cues are not clipped before they
    can integrate. The first update after construction/reset seeds the
    state with that input, so startup/reset does not ramp thrust up
    from zero. ``reset(seed)`` with an explicit dict seeds from it
    instead (used by step-response tests and available to callers that
    know the resting command).
    """

    def __init__(self, tau_s=None, deadband=None):
        self.tau_s = dict(FILTER_TAU_S if tau_s is None else tau_s)
        self.deadband = dict(FILTER_DEADBAND if deadband is None else deadband)
        self._state: dict | None = None

    def reset(self, seed: dict | None = None):
        # Seed is raw (pre-deadband): deadband is an output stage only.
        self._state = None if seed is None else {
            k: float(seed.get(k, 0.0) or 0.0) for k in _FILTERED_KEYS}

    def _deadbanded(self, key, value):
        return 0.0 if abs(value) < self.deadband.get(key, 0.0) else value

    def update(self, commands: dict, dt: float) -> dict:
        if dt <= 0:
            raise ValueError("dt must be > 0")
        raw = {k: float(commands.get(k, 0.0) or 0.0)
               for k in _FILTERED_KEYS}
        if self._state is None:
            self._state = dict(raw)
        else:
            for k in _FILTERED_KEYS:
                alpha = 1.0 - math.exp(-dt / self.tau_s[k])
                self._state[k] += alpha * (raw[k] - self._state[k])
        # Deadband AFTER smoothing (see FILTER_DEADBAND note): the EMA
        # state above retains sub-threshold accumulation; only the
        # emitted command is zeroed while it remains negligible.
        smoothed = {k: self._deadbanded(k, self._state[k])
                    for k in _FILTERED_KEYS}
        turn = _clamp(smoothed["turn"])
        thrust_signed = _clamp(smoothed["thrust_signed"])
        out = dict(commands)
        out.update({
            "turn": turn,
            "left_turn": _clamp(-turn, 0.0, 1.0),
            "right_turn": _clamp(turn, 0.0, 1.0),
            "thrust": _clamp(thrust_signed, 0.0, 1.0),
            "thrust_signed": thrust_signed,
            "escape": _clamp(smoothed["escape"], 0.0, 1.0),
            "climb": _clamp(smoothed["climb"]),
            "dive": _clamp(-thrust_signed, 0.0, 1.0),
            "pitch": _clamp(-thrust_signed * 0.35, -0.65, 0.65),
            "walk": _clamp(smoothed["walk"], 0.0, 1.0),
            "proboscis_extend": _clamp(smoothed["proboscis_extend"],
                                       0.0, 1.0),
        })
        return out


def pathways_payload(conn, sim, top_k=14) -> dict:
    """Data-driven mini-graph payload: real top contributing edges.

    Nodes are the neurons appearing in the strongest w*a_pre edges plus
    the top motor chain, each with role + final activation. Edges carry
    sign (+1 excitatory / -1 inhibitory) and contribution, so the UI
    colours by actual synaptic sign, not a hard-coded diagram.
    """
    from .ablations import top_pathways
    tp = top_pathways(conn, sim, top_k=top_k)
    final = sim.final
    nodes: dict[str, dict] = {}

    def add(nid):
        if nid not in nodes and nid in conn.index:
            n = conn.neurons[conn.index[nid]]
            nodes[nid] = {
                "id": nid, "role": n.role,
                "label": n.modality or n.action or n.name or nid,
                "activation": round(float(final[conn.index[nid]]), 4),
            }
    edges = []
    for e in tp["top_edges"]:
        add(e["pre"]); add(e["post"])
        edges.append({
            "pre": e["pre"], "post": e["post"],
            "weight": round(float(e["weight"]), 4),
            "sign": 1 if e["sign"] >= 0 else -1,
            "transmitter": e.get("transmitter", ""),
            "contribution": round(float(e["contribution"]), 4),
        })
    for step in tp["top_motor_chain"]:
        add(step["id"])
    return {
        "nodes": list(nodes.values()),
        "edges": edges,
        "top_motor_chain": [s["id"] for s in tp["top_motor_chain"]],
        "caveat": tp["caveat"],
        "source": "connectome_top_pathways",
    }
