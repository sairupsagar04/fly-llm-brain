"""Optional scipy.sparse vectorised rate simulation.

Same update rule as connectome.simulate:
  a' = decay*a + (1-decay)*tanh(gain*(input + E/I-weighted W a))
but W is a CSR matvec, so a 500-2,000 neuron FlyWire subcircuit (or the
full graph) runs in sub-millisecond steps instead of the pure-Python
O(steps x edges) loop. scipy/numpy are optional: import errors raise a
clear message and the stdlib path remains the default.
"""
from __future__ import annotations
import math
from .connectome import Connectome, SimResult, silenced_indices

_CSR_CACHE: dict = {}


def simulate_fast(conn: Connectome, sensory: dict, steps=12, decay=0.35,
                  gain=1.6, excitatory_gain=1.0, inhibitory_gain=1.0,
                  initial=None, silenced_ids=None) -> SimResult:
    """Vectorised twin of connectome.simulate, incl. ``initial`` carry.

    ``initial`` is the previous call's activation vector (Phase 1
    persistent state); ``None`` starts from a=0 exactly as before.
    """
    try:
        import numpy as np
        from scipy import sparse
    except ImportError as exc:
        raise RuntimeError(
            "simulate_fast needs numpy+scipy (pip install scipy); "
            "use connectome.simulate for the stdlib path") from exc
    if steps < 1:
        raise ValueError("steps>=1")
    if not 0.0 <= decay < 1.0:
        raise ValueError("decay must be in [0,1)")
    # Cache the CSR matrix: rebuilding it per tick dominated the
    # 18 Hz server loop on the 1,447-neuron FlyWire subcircuit
    # (~41 ms/tick rebuild vs ~1 ms matvecs).
    cache_key = (id(conn), excitatory_gain, inhibitory_gain)
    W = _CSR_CACHE.get(cache_key)
    if W is None:
        weights = np.asarray(conn.weights, dtype=float)
        weights = np.where(weights >= 0, weights * excitatory_gain,
                           weights * inhibitory_gain)
        W = sparse.csr_matrix(
            (weights, np.asarray(conn.indices), np.asarray(conn.indptr)),
            shape=(conn.n, conn.n))
        _CSR_CACHE.clear()
        _CSR_CACHE[cache_key] = W
    inp = np.zeros(conn.n)
    for nid, v in sensory.items():
        if nid not in conn.index:
            raise KeyError(f"unknown sensory neuron {nid}")
        inp[conn.index[nid]] = max(0.0, min(1.0, float(v)))
    if initial is None:
        a = np.zeros(conn.n)
    else:
        a = np.asarray(initial, dtype=float).copy()
        if a.shape != (conn.n,):
            raise ValueError(
                f"initial activation shape {a.shape} != ({conn.n},)")
        if not np.all(np.isfinite(a)):
            raise ValueError("initial activation contains non-finite values")
    silenced = silenced_indices(conn, silenced_ids)
    if silenced:
        a[silenced] = 0.0
        inp[silenced] = 0.0
    hist, sat = [], []
    for _ in range(steps):
        a = decay * a + (1 - decay) * np.tanh(gain * (inp + W @ a))
        if silenced:
            a[silenced] = 0.0
        hist.append(a.tolist())
        sat.append(float(np.mean(np.abs(a) > 0.95)) if conn.n else 0.0)
    diagnostics = {
        "max_abs_activation": float(np.max(np.abs(a))) if conn.n else 0.0,
        "mean_abs_activation": float(np.mean(np.abs(a))) if conn.n else 0.0,
        "saturated_fraction_final": sat[-1] if sat else 0.0,
        "saturated_fraction_history": sat,
        "bounded": bool(np.all(np.abs(a) <= 1.0)),
        "engine": "scipy_csr",
    }
    params = {"steps": steps, "decay": decay, "gain": gain,
              "excitatory_gain": excitatory_gain,
              "inhibitory_gain": inhibitory_gain,
              "persistent_initial": initial is not None,
              "silenced_ids": [conn.neurons[i].id for i in silenced]}
    return SimResult(hist, a.tolist(), params=params, diagnostics=diagnostics)
