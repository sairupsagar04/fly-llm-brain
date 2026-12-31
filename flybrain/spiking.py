"""Deterministic leaky integrate-and-fire (LIF) spiking option (stdlib only).

This is an *option* beside the default rate model, not a claim of biological
fidelity: current-based LIF, one discrete step = ``dt_ms``, spikes from the
previous step propagate through the same CSR weights, hard refractory period,
reset to ``reset`` after a spike. Negative weights are inhibitory. There are
no axonal delays, no neuromodulation and no fitted parameters — thresholds
and gain are stated defaults the caller can change, and every result carries
them so a readout can be reproduced exactly.

Phase 1 persistent state: ``simulate_spiking(..., state=prev.state)`` carries
membrane potentials, refractory counters and the previous step's spike set
across calls, so the live bridge integrates across ticks instead of
restarting from reset every tick. Spike counts / firing rates in the result
are per-call-window only (they describe this call's ``steps``), never a
cumulative total — the membrane is the persistent part, not the readout.

Propagation iterates outgoing edges of neurons that actually spiked rather
than scanning every edge for membership in the spike set each step (the
original loop cost ~115 ms for 60 steps on the 1,447-neuron FlyWire
subcircuit, over the 55.6 ms tick budget). The update rule is unchanged;
only floating-point summation order of synaptic input differs.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from .connectome import (Connectome, motor_max_readout,
                         motor_population_by_side,
                         motor_population_readout, silenced_indices)

_OUTGOING_CACHE: dict = {}


def _outgoing(conn: Connectome):
    """pre_index -> [(post_index, weight)], cached like fast.py's CSR."""
    key = (id(conn), conn.n, conn.edges)
    out = _OUTGOING_CACHE.get(key)
    if out is None:
        out = conn.outgoing()
        _OUTGOING_CACHE.clear()
        _OUTGOING_CACHE[key] = out
    return out


@dataclass
class SpikeState:
    """Carried LIF state between calls (membrane + refractory + spikes)."""
    membrane: list[float]
    refractory: list[int]
    prev_spikes: list[int] = field(default_factory=list)

    @classmethod
    def fresh(cls, n: int, reset: float = 0.0) -> "SpikeState":
        return cls(membrane=[reset] * n, refractory=[0] * n, prev_spikes=[])


@dataclass
class SpikeResult:
    history: list[list[float]]          # membrane potential per step
    raster: list[list[int]]             # neuron indices that spiked, per step
    spike_counts: list[int]             # per-call window, not cumulative
    final: list[float]                  # normalised firing rate per neuron (0-1)
    params: dict = field(default_factory=dict)
    mode: str = "spiking"
    state: SpikeState | None = None     # pass back in for persistent membrane

    def motor_readout(self, conn: Connectome):
        """Strongest normalised firing rate per action (audit, as rate)."""
        return motor_max_readout(conn, self.final)

    def motor_population_readout(self, conn: Connectome):
        """Population-mean firing rate per action (Phase 2 steering)."""
        return motor_population_readout(conn, self.final)

    def motor_population_by_side(self, conn: Connectome):
        return motor_population_by_side(conn, self.final)


def _simulate_spiking_stdlib(conn: Connectome, sensory: dict[str, float], steps=60,
                     dt_ms=1.0, tau_ms=20.0, threshold=1.0, reset=0.0,
                     refractory_steps=2, gain=3.0, input_gain=12.0,
                     excitatory_gain=1.0, inhibitory_gain=1.0,
                     state: SpikeState | None = None,
                     silenced_ids=None) -> SpikeResult:
    """Run LIF dynamics. Sensory values (0-1) are a sustained input current.

    ``gain`` scales synaptic voltage jumps (post-normalised weights sum to
    ~1 per neuron, so gain > 1 is needed for downstream neurons to reach
    threshold); ``input_gain`` scales the injected sensory current, which
    enters as ``(dt/tau) * current`` per step. Both are explicit because
    weight scaling is the classic way spiking readouts go wrong.

    ``excitatory_gain`` / ``inhibitory_gain`` scale synaptic jumps by
    edge sign (Phase 2 E/I balance calibration, mirroring rate mode).
    At the defaults (1.0/1.0) the DNp01 escape neurons never spike on
    the FlyWire extract -- looming drives their membrane to about
    -0.5/-1.4, i.e. post-normalisation over-weights inhibition onto
    them. The live bridge passes inhibitory_gain=0.6 (measured:
    DNp01-left spikes intermittently under looming, never in cruise /
    odor / vision; see README sensitivity section). That is interface
    calibration of an abstract LIF, not a biological E/I measurement.

    ``state`` (from a previous result's ``.state``) continues membrane /
    refractory / previous-spike state; ``None`` starts from reset exactly
    as before. The passed state is copied, never mutated.
    """
    if steps < 1: raise ValueError("steps>=1")
    if tau_ms <= 0 or dt_ms <= 0: raise ValueError("dt_ms and tau_ms must be > 0")
    if threshold <= reset: raise ValueError("threshold must exceed reset")
    if gain < 0 or excitatory_gain < 0 or inhibitory_gain < 0:
        raise ValueError("gains must be >= 0")
    inp = [0.0] * conn.n
    for nid, v in sensory.items():
        if nid not in conn.index: raise KeyError(f"unknown sensory neuron {nid}")
        inp[conn.index[nid]] = max(0.0, min(1.0, float(v))) * input_gain
    leak = math.exp(-dt_ms / tau_ms)
    if state is None:
        v = [reset] * conn.n
        refractory = [0] * conn.n
        prev_spikes: list[int] = []
    else:
        if len(state.membrane) != conn.n or len(state.refractory) != conn.n:
            raise ValueError(
                f"spiking state length != neurons {conn.n}")
        if not all(math.isfinite(x) for x in state.membrane):
            raise ValueError("spiking state membrane contains non-finite values")
        if any(not 0 <= i < conn.n for i in state.prev_spikes):
            raise ValueError("spiking state prev_spikes index out of range")
        v = [float(x) for x in state.membrane]
        refractory = [int(x) for x in state.refractory]
        prev_spikes = list(state.prev_spikes)
    # Silenced neurons: membrane pinned to reset, input dropped,
    # never spike, and any carried prev_spikes from them are
    # discarded so they cannot drive downstream one last step.
    silenced = silenced_indices(conn, silenced_ids)
    silenced_set = set(silenced)
    for i in silenced:
        v[i] = reset
        inp[i] = 0.0
    prev_spikes = [i for i in prev_spikes if i not in silenced_set]
    counts = [0] * conn.n
    outgoing = _outgoing(conn)
    history, raster = [], []
    for _ in range(steps):
        # Synaptic jumps from the previous step's spikes only.
        synaptic = [0.0] * conn.n
        for pre in prev_spikes:
            for post, w in outgoing[pre]:
                synaptic[post] += gain * (
                    excitatory_gain if w >= 0 else inhibitory_gain) * w
        nxt = list(v)
        for i in range(conn.n):
            if refractory[i] > 0:
                refractory[i] -= 1
                nxt[i] = reset
                continue
            s = (dt_ms / tau_ms) * inp[i] + synaptic[i]
            # Leak-decayed potential plus this step's input / synaptic jumps.
            nxt[i] = reset + (v[i] - reset) * leak + s
        v = nxt
        for i in silenced:
            v[i] = reset
        spiked = [i for i in range(conn.n)
                  if refractory[i] == 0 and v[i] >= threshold
                  and i not in silenced_set]
        for i in spiked:
            counts[i] += 1
            v[i] = reset
            refractory[i] = refractory_steps
        prev_spikes = spiked
        raster.append(spiked)
        history.append(list(v))
    max_possible = max(1, steps // (refractory_steps + 1))
    rates = [min(1.0, c / max_possible) for c in counts]
    params = {"dt_ms": dt_ms, "tau_ms": tau_ms, "threshold": threshold,
              "reset": reset, "refractory_steps": refractory_steps,
              "gain": gain, "input_gain": input_gain, "steps": steps,
              "excitatory_gain": excitatory_gain,
              "inhibitory_gain": inhibitory_gain,
              "persistent_state": state is not None,
              "silenced_ids": [conn.neurons[i].id for i in silenced]}
    carried = SpikeState(membrane=list(v), refractory=list(refractory),
                         prev_spikes=list(prev_spikes))
    return SpikeResult(history, raster, counts, rates, params, state=carried)


_CSR_CACHE: dict = {}


def _scaled_csr(conn, gain, excitatory_gain, inhibitory_gain):
    """E/I-scaled incoming CSR (rows=post), cached per conn+gains.

    Synaptic input for a spike vector s is W @ s -- the same sum the
    stdlib loop accumulates over outgoing edges of spiked neurons,
    only summation order differs (documented in module docstring).
    """
    import numpy as np
    from scipy import sparse
    key = (id(conn), conn.n, conn.edges, gain,
           excitatory_gain, inhibitory_gain)
    W = _CSR_CACHE.get(key)
    if W is None:
        weights = np.asarray(conn.weights, dtype=np.float64)
        weights = gain * np.where(
            weights >= 0, weights * excitatory_gain,
            weights * inhibitory_gain)
        W = sparse.csr_matrix(
            (weights, np.asarray(conn.indices),
             np.asarray(conn.indptr)), shape=(conn.n, conn.n))
        _CSR_CACHE.clear()
        _CSR_CACHE[key] = W
    return W


def _simulate_spiking_numpy(conn, sensory, steps, dt_ms, tau_ms,
                            threshold, reset, refractory_steps, gain,
                            input_gain, excitatory_gain,
                            inhibitory_gain, state, silenced_ids=None):
    import numpy as np
    inp = np.zeros(conn.n, dtype=np.float64)
    for nid, v in sensory.items():
        if nid not in conn.index:
            raise KeyError(f"unknown sensory neuron {nid}")
        inp[conn.index[nid]] = max(0.0, min(1.0, float(v))) * input_gain
    leak = math.exp(-dt_ms / tau_ms)
    if state is None:
        v = np.full(conn.n, float(reset), dtype=np.float64)
        refractory = np.zeros(conn.n, dtype=np.int64)
        prev_spikes: list[int] = []
    else:
        if len(state.membrane) != conn.n or len(state.refractory) != conn.n:
            raise ValueError(f"spiking state length != neurons {conn.n}")
        v = np.asarray(state.membrane, dtype=np.float64).copy()
        if not np.all(np.isfinite(v)):
            raise ValueError("spiking state membrane contains non-finite values")
        refractory = np.asarray(state.refractory, dtype=np.int64).copy()
        if any(not 0 <= i < conn.n for i in state.prev_spikes):
            raise ValueError("spiking state prev_spikes index out of range")
        prev_spikes = list(state.prev_spikes)
    silenced = silenced_indices(conn, silenced_ids)
    if silenced:
        v[silenced] = reset
        inp[silenced] = 0.0
        _sil = set(silenced)
        prev_spikes = [i for i in prev_spikes if i not in _sil]
    W = _scaled_csr(conn, gain, excitatory_gain, inhibitory_gain)
    drive = (dt_ms / tau_ms) * inp
    counts = np.zeros(conn.n, dtype=np.int64)
    history, raster = [], []
    for _ in range(steps):
        if prev_spikes:
            spike_vec = np.zeros(conn.n, dtype=np.float64)
            spike_vec[prev_spikes] = 1.0
            synaptic = W @ spike_vec
        else:
            synaptic = 0.0
        refractory_mask = refractory > 0
        refractory = np.where(refractory_mask, refractory - 1, refractory)
        v = np.where(refractory_mask, float(reset),
                     reset + (v - reset) * leak + drive + synaptic)
        if silenced:
            v[silenced] = reset
        spiked = np.flatnonzero((refractory == 0) & (v >= threshold))
        if silenced and spiked.size:
            spiked = np.array([i for i in spiked.tolist()
                               if i not in _sil], dtype=np.int64)
        if spiked.size:
            counts[spiked] += 1
            v[spiked] = reset
            refractory[spiked] = refractory_steps
        prev_spikes = spiked.tolist()
        raster.append(prev_spikes)
        history.append(v.tolist())
    max_possible = max(1, steps // (refractory_steps + 1))
    rates = np.minimum(1.0, counts / max_possible).tolist()
    params = {"dt_ms": dt_ms, "tau_ms": tau_ms, "threshold": threshold,
              "reset": reset, "refractory_steps": refractory_steps,
              "gain": gain, "input_gain": input_gain, "steps": steps,
              "excitatory_gain": excitatory_gain,
              "inhibitory_gain": inhibitory_gain,
              "persistent_state": state is not None,
              "silenced_ids": [conn.neurons[i].id for i in silenced],
              "engine": "numpy_scipy_csr"}
    carried = SpikeState(membrane=v.tolist(),
                         refractory=refractory.tolist(),
                         prev_spikes=list(prev_spikes))
    return SpikeResult(history, raster, counts.tolist(), rates, params,
                       state=carried)


def simulate_spiking(conn: Connectome, sensory: dict[str, float], steps=60,
                     dt_ms=1.0, tau_ms=20.0, threshold=1.0, reset=0.0,
                     refractory_steps=2, gain=3.0, input_gain=12.0,
                     excitatory_gain=1.0, inhibitory_gain=1.0,
                     state: SpikeState | None = None,
                     silenced_ids=None) -> SpikeResult:
    """LIF spiking; numpy/scipy CSR engine when available (server
    requirements include scipy), stdlib loop otherwise. Same update
    rule either way; params["engine"] records which ran. The
    vectorised engine exists because the stdlib loop measured
    55-115 ms/tick on the 7,998-neuron / 327k-edge MaleCNS extract,
    over the 55.6 ms (18 Hz) tick budget (Phase 6 calibration)."""
    if steps < 1: raise ValueError("steps>=1")
    if tau_ms <= 0 or dt_ms <= 0: raise ValueError("dt_ms and tau_ms must be > 0")
    if threshold <= reset: raise ValueError("threshold must exceed reset")
    if gain < 0 or excitatory_gain < 0 or inhibitory_gain < 0:
        raise ValueError("gains must be >= 0")
    try:
        import numpy  # noqa: F401
        import scipy  # noqa: F401
    except ImportError:
        result = _simulate_spiking_stdlib(
            conn, sensory, steps=steps, dt_ms=dt_ms, tau_ms=tau_ms,
            threshold=threshold, reset=reset,
            refractory_steps=refractory_steps, gain=gain,
            input_gain=input_gain, excitatory_gain=excitatory_gain,
            inhibitory_gain=inhibitory_gain, state=state,
            silenced_ids=silenced_ids)
        result.params["engine"] = "stdlib"
        return result
    return _simulate_spiking_numpy(
        conn, sensory, steps, dt_ms, tau_ms, threshold, reset,
        refractory_steps, gain, input_gain, excitatory_gain,
        inhibitory_gain, state, silenced_ids=silenced_ids)
