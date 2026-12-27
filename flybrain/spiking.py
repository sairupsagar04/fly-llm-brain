"""Deterministic leaky integrate-and-fire (LIF) spiking option (stdlib only).

This is an *option* beside the default rate model, not a claim of biological
fidelity: current-based LIF, one discrete step = ``dt_ms``, spikes from the
previous step propagate through the same CSR weights, hard refractory period,
reset to ``reset`` after a spike. Negative weights are inhibitory. There are
no axonal delays, no neuromodulation and no fitted parameters — thresholds
and gain are stated defaults the caller can change, and every result carries
them so a readout can be reproduced exactly.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from .connectome import Connectome


@dataclass
class SpikeResult:
    history: list[list[float]]          # membrane potential per step
    raster: list[list[int]]             # neuron indices that spiked, per step
    spike_counts: list[int]
    final: list[float]                  # normalised firing rate per neuron (0-1)
    params: dict = field(default_factory=dict)
    mode: str = "spiking"

    def motor_readout(self, conn: Connectome):
        """Strongest normalised firing rate per motor action (same shape as rate mode)."""
        out = {}
        for n in conn.by_role("motor"):
            key = n.action or n.name or n.id
            out[key] = max(out.get(key, 0.0), self.final[conn.index[n.id]])
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def simulate_spiking(conn: Connectome, sensory: dict[str, float], steps=60,
                     dt_ms=1.0, tau_ms=20.0, threshold=1.0, reset=0.0,
                     refractory_steps=2, gain=3.0, input_gain=12.0) -> SpikeResult:
    """Run LIF dynamics. Sensory values (0-1) are a sustained input current.

    ``gain`` scales synaptic voltage jumps (post-normalised weights sum to
    ~1 per neuron, so gain > 1 is needed for downstream neurons to reach
    threshold); ``input_gain`` scales the injected sensory current, which
    enters as ``(dt/tau) * current`` per step. Both are explicit because
    weight scaling is the classic way spiking readouts go wrong.
    """
    if steps < 1: raise ValueError("steps>=1")
    if tau_ms <= 0 or dt_ms <= 0: raise ValueError("dt_ms and tau_ms must be > 0")
    if threshold <= reset: raise ValueError("threshold must exceed reset")
    inp = [0.0] * conn.n
    for nid, v in sensory.items():
        if nid not in conn.index: raise KeyError(f"unknown sensory neuron {nid}")
        inp[conn.index[nid]] = max(0.0, min(1.0, float(v))) * input_gain
    leak = math.exp(-dt_ms / tau_ms)
    v = [reset] * conn.n
    refractory = [0] * conn.n
    counts = [0] * conn.n
    prev_spikes: set[int] = set()
    history, raster = [], []
    for _ in range(steps):
        nxt = list(v)
        for i in range(conn.n):
            if refractory[i] > 0:
                refractory[i] -= 1
                nxt[i] = reset
                continue
            s = (dt_ms / tau_ms) * inp[i]
            for k in range(conn.indptr[i], conn.indptr[i + 1]):
                if conn.indices[k] in prev_spikes:
                    s += gain * conn.weights[k]
            # Leak-decayed potential plus this step's input / synaptic jumps.
            nxt[i] = reset + (v[i] - reset) * leak + s
        v = nxt
        spiked = [i for i in range(conn.n)
                  if refractory[i] == 0 and v[i] >= threshold]
        for i in spiked:
            counts[i] += 1
            v[i] = reset
            refractory[i] = refractory_steps
        prev_spikes = set(spiked)
        raster.append(spiked)
        history.append(list(v))
    max_possible = max(1, steps // (refractory_steps + 1))
    rates = [min(1.0, c / max_possible) for c in counts]
    params = {"dt_ms": dt_ms, "tau_ms": tau_ms, "threshold": threshold,
              "reset": reset, "refractory_steps": refractory_steps,
              "gain": gain, "input_gain": input_gain, "steps": steps}
    return SpikeResult(history, raster, counts, rates, params)
