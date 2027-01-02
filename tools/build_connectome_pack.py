#!/usr/bin/env python3
"""Build the browser connectome pack from data-malecns/.

Format v2 (2027-01-02): 7 code bytes per neuron -- role, modality,
action, side, neurotransmitter, super_class, cell_class. v1 had
5 (no annotation classes), which made ALPN/optic pools invisible
to the worker. Edges are signed synapse counts (Int16) + per-post
denominator (Uint16), so counts[k]/denom[post] reproduces the
Python loader's normalize="post" float64 weights exactly; the
builder verifies every edge before writing.

Usage: python3 tools/build_connectome_pack.py
Writes frontend/public/connectome/{manifest.json,
malecns-csr.bin.gz.b64}.
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from flybrain.brains import resolve_brain
from flybrain.connectome import load_connectome

CODE_FIELDS = ("role", "modality", "action", "side",
               "neurotransmitter", "super_class", "cell_class")


def _align(buf: bytearray) -> None:
    while len(buf) % 4:
        buf.append(0)


def build(out_dir: Path) -> dict:
    spec = resolve_brain("malecns", root=ROOT)
    raw_conn = load_connectome(spec["connections"], spec["neurons"],
                               normalize="none")
    post_conn = load_connectome(spec["connections"], spec["neurons"],
                                normalize="post")
    n, edges = raw_conn.n, raw_conn.edges
    counts = [int(round(w)) for w in raw_conn.weights]
    if any(abs(c) > 32767 for c in counts):
        raise ValueError("signed count exceeds Int16")
    denom = []
    for post in range(n):
        d = sum(abs(counts[k])
                for k in range(raw_conn.indptr[post],
                               raw_conn.indptr[post + 1]))
        if d > 65535:
            raise ValueError(f"denominator {d} exceeds Uint16")
        denom.append(d)
    # Verify exact weight reproduction for every edge.
    for post in range(n):
        for k in range(raw_conn.indptr[post],
                       raw_conn.indptr[post + 1]):
            rebuilt = counts[k] / denom[post] if denom[post] else 0.0
            if rebuilt != post_conn.weights[k]:
                raise ValueError(
                    f"weight mismatch slot {k}: {rebuilt} != "
                    f"{post_conn.weights[k]}")
    dictionaries = {}
    codes = bytearray()
    dict_index = {}
    for field in CODE_FIELDS:
        values = []
        for neuron in raw_conn.neurons:
            v = getattr(neuron, field) or ""
            if v not in values:
                values.append(v)
        if len(values) > 256:
            raise ValueError(f"{field} dictionary exceeds one byte")
        dictionaries[field] = values
        dict_index[field] = {v: i for i, v in enumerate(values)}
    for neuron in raw_conn.neurons:
        for field in CODE_FIELDS:
            codes.append(dict_index[field][getattr(neuron, field) or ""])
    names = []
    name_idx = []
    for neuron in raw_conn.neurons:
        if neuron.name not in names:
            names.append(neuron.name)
        name_idx.append(names.index(neuron.name))
    sections_data = [
        ("indptr", struct.pack(f"<{n + 1}I", *raw_conn.indptr)),
        ("indices", struct.pack(f"<{edges}H", *raw_conn.indices)),
        ("counts", struct.pack(f"<{edges}h", *counts)),
        ("denom", struct.pack(f"<{n}H", *denom)),
        ("ids", struct.pack(f"<{n}I",
                            *[int(neuron.id)
                              for neuron in raw_conn.neurons])),
        ("codes", bytes(codes)),
        ("name_idx", struct.pack(f"<{n}H", *name_idx)),
        ("names_utf8", "\n".join(names).encode("utf-8")),
    ]
    buf = bytearray()
    sections = {}
    for name, data in sections_data:
        _align(buf)
        sections[name] = {"offset": len(buf), "bytes": len(data)}
        buf.extend(data)
    raw = bytes(buf)
    gz = gzip.compress(raw, compresslevel=9, mtime=0)
    b64 = base64.encodebytes(gz).decode("ascii")
    manifest = {
        "format": "fly-llm-brain/connectome-csr",
        "format_version": 2,
        "brain": "malecns",
        "label": spec["source_label"],
        "subtitle": "7,998 of ~165k neurons",
        "neurons": n,
        "edges": edges,
        "raw_bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "pack_file": "malecns-csr.bin.gz.b64",
        "encoding": "base64(gzip(little-endian binary sections))",
        "weight_formula": "post-normalized weight = counts[k] / "
                          "denom[post]; signed synapse counts from "
                          "the Python loader (sign from predicted "
                          "neurotransmitter), exactly reproducing "
                          "normalize=\"post\" float64 weights",
        "csr": "rows are post-synaptic neurons; indices[k] is the "
               "pre-synaptic neuron index",
        "sections": sections,
        "dictionaries": dictionaries,
        "codes_per_neuron": len(CODE_FIELDS),
        "code_fields": list(CODE_FIELDS),
        "license": spec["license"],
        "attribution": spec["attribution"],
        "source_files": {
            "neurons.json_sha256": hashlib.sha256(
                Path(spec["neurons"]).read_bytes()).hexdigest(),
            "connections.csv.gz.b64_sha256": hashlib.sha256(
                Path(spec["connections"]).read_bytes()).hexdigest(),
        },
        "generated_by": "tools/build_connectome_pack.py "
                        "(format v2, 2027-01-02: super_class + "
                        "cell_class codes added)",
        "honesty": "Neurotransmitters are consensus predictions; "
                   "sensory/motor action labels are a documented "
                   "simulator-interface heuristic; rate dynamics "
                   "are an abstraction, not measured biology.",
        "gzip_bytes": len(gz),
        "b64_bytes": len(b64),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "malecns-csr.bin.gz.b64").write_text(b64, encoding="ascii")
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = build(ROOT / "frontend" / "public" / "connectome")
    print(f"pack v{m['format_version']}: {m['neurons']} neurons, "
          f"{m['edges']} edges, raw {m['raw_bytes']} B, "
          f"gzip {m['gzip_bytes']} B, sha256 {m['sha256'][:16]}…")
