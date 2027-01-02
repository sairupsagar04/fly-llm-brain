"""CSR cache: parse CSV/JSON once, reuse the built sparse graph.

Cache key = SHA-256 of both source files' bytes + build parameters
(normalize, source_label, cache format version). Content hashing (not
mtime) is the invalidation rule, so editing a source file always rebuilds
and touching it never does. Storage is gzip-compressed JSON (stdlib only);
an optional .npz export is offered when numpy happens to be installed, but
nothing in the core path requires it.
"""
from __future__ import annotations
import gzip, hashlib, json
from pathlib import Path
from .connectome import Connectome, Neuron, load_connectome

CACHE_VERSION = 2  # v2: side/super_class/cell_class preserved


def _sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cache_key(connections_csv, neurons_json, source_label="unknown",
              normalize="post") -> str:
    h = hashlib.sha256()
    h.update(_sha256_file(connections_csv).encode())
    h.update(_sha256_file(neurons_json).encode())
    h.update(json.dumps({"v": CACHE_VERSION, "source_label": source_label,
                         "normalize": normalize}, sort_keys=True).encode())
    return h.hexdigest()


def _serialize(conn: Connectome, key: str) -> dict:
    return {
        "cache_version": CACHE_VERSION, "cache_key": key,
        "source_label": conn.source_label,
        "neurons": [{"id": n.id, "name": n.name, "role": n.role,
                     "modality": n.modality, "action": n.action,
                     "neurotransmitter": n.neurotransmitter,
                     "side": n.side, "super_class": n.super_class,
                     "cell_class": n.cell_class}
                    for n in conn.neurons],
        "indptr": conn.indptr, "indices": conn.indices,
        "weights": conn.weights, "signs": conn.signs,
        "transmitters": conn.transmitters,
        "load_report": conn.load_report,
    }


def _deserialize(data: dict) -> Connectome:
    neurons = [Neuron(**n) for n in data["neurons"]]
    conn = Connectome(neurons, data["indptr"], data["indices"],
                      data["weights"], data["source_label"],
                      data.get("load_report", {}),
                      signs=data.get("signs", []),
                      transmitters=data.get("transmitters", []))
    if conn.n != len(neurons) or len(conn.indptr) != conn.n + 1:
        raise ValueError("corrupt cache: CSR shape mismatch")
    return conn


def load_connectome_cached(connections_csv, neurons_json, cache_dir,
                           source_label="unknown", normalize="post",
                           strict=False, rebuild=False):
    """Returns (connectome, info) where info says hit/miss and why.

    strict=True always re-parses (validation must see the raw files) and
    does not read the cache, though it refreshes it.
    """
    cache_dir = Path(cache_dir)
    key = cache_key(connections_csv, neurons_json, source_label, normalize)
    cache_path = cache_dir / f"connectome-{key[:24]}.json.gz"
    if not rebuild and not strict and cache_path.exists():
        try:
            with gzip.open(cache_path, "rt", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("cache_key") == key and \
                    data.get("cache_version") == CACHE_VERSION:
                return _deserialize(data), {"cache": "hit",
                                            "path": str(cache_path),
                                            "key": key}
            reason = "key/version mismatch"
        except Exception as exc:  # corrupt cache must never break a run
            reason = f"unreadable cache ({exc.__class__.__name__})"
    else:
        reason = "rebuild requested" if rebuild else \
            "strict mode re-parses" if strict else "no cache file"
    conn = load_connectome(connections_csv, neurons_json,
                           source_label=source_label, normalize=normalize,
                           strict=strict)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(_serialize(conn, key), f)
    tmp.replace(cache_path)  # atomic: no half-written cache is ever read
    return conn, {"cache": "miss", "reason": reason,
                  "path": str(cache_path), "key": key}


def export_npz(conn: Connectome, path):
    """Optional numpy .npz of the CSR arrays + id index. Raises ImportError
    with a plain message if numpy is unavailable (core stays stdlib-only)."""
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError("export_npz needs numpy; the JSON cache does not") from exc
    np.savez_compressed(
        path, indptr=np.asarray(conn.indptr), indices=np.asarray(conn.indices),
        weights=np.asarray(conn.weights), signs=np.asarray(conn.signs),
        neuron_ids=np.asarray([n.id for n in conn.neurons]))
    return str(path)
