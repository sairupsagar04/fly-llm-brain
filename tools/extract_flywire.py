"""Extract a sensorimotor subcircuit from real FlyWire FAFB v783 data.

Inputs (downloaded 2026-12-27 for the bundled data-flywire/ extract):
  1. Connectivity: Zenodo record 10676866 (DOI 10.5281/zenodo.10676866),
     file proofread_connections_783.feather (852 MB; pre_pt_root_id,
     post_pt_root_id, neuropil, syn_count, gaba_avg/ach_avg/glut_avg/
     oct_avg/ser_avg/da_avg neurotransmitter probabilities).
     FlyWire public-release data is CC BY-NC 4.0 (attribution,
     non-commercial) per FlyWire guidelines -- see DATA_LICENSE.md.
  2. Annotations: flyconnectome/flywire_annotations
     supplemental_files/Supplemental_file1_neuron_annotations.tsv
     (root_id, cell_type, side, super_class, cell_class, top_nt, ...),
     the systematic 783 annotations (Schlegel et al.).

Usage:
  pip install pandas pyarrow
  python3 tools/extract_flywire.py \
      --connections proofread_connections_783.feather \
      --annotations Supplemental_file1_neuron_annotations.tsv \
      --out data-flywire/ --max-neurons 1500 --min-synapses 5

Selection (deterministic, documented in provenance.json):
- Sensory seeds by exact cell type: LPLC2 -> looming (all), LC4 ->
  vision_left/right by annotated side (all), ORN_* -> odor_left/right
  capped per (type, side) so no glomerulus dominates.
- Motor seeds: DNp01 (giant fiber) -> escape_jump, DNa01/DNa02 ->
  turn_left/right by side, DNb01 -> walk, other DNp* descending pairs
  -> flight (capped). These action labels are a simulator-interface
  heuristic, NOT a claim that each DNp drives flight; flagged as such.
- Interneurons fill the remaining budget: 1-hop partners of the seeds
  ranked by bridge score sqrt(synapses from sensory seeds x synapses
  to motor seeds), so kept cells preferentially lie on
  sensory->...->motor paths. Ties break by total seed synapses, then
  root id, so reruns are identical.
- Edges: proofread connections between kept neurons, aggregated across
  neuropils (syn_count summed, neurotransmitter probabilities averaged
  weighted by syn_count, argmax taken -- a prediction, labelled).
  Edges below --min-synapses total are dropped and counted.

Nothing is invented: unmatched seed types are reported, and if no
sensory or no motor seeds match the extractor refuses to write output.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

NT_COLS = {"gaba_avg": "gaba", "ach_avg": "acetylcholine",
           "glut_avg": "glutamate", "oct_avg": "octopamine",
           "ser_avg": "serotonin", "da_avg": "dopamine"}
FLIGHT_DN_CAP = 160
ORN_PER_TYPE_SIDE = 2


def side_label(side: str, left: str, right: str, center: str = "") -> str:
    s = str(side or "").strip().lower()
    if s.startswith("l"):
        return left
    if s.startswith("r"):
        return right
    return center


def classify(cell_type: str, side: str = ""):
    """(role, modality-or-action) for seed types, else interneuron."""
    ct = str(cell_type or "").strip()
    if ct == "LPLC2":
        return "sensory", "looming"
    if ct == "LC4":
        return "sensory", side_label(side, "vision_left", "vision_right",
                                     "vision_center")
    if ct.startswith("ORN_"):
        lab = side_label(side, "odor_left", "odor_right")
        return ("sensory", lab) if lab else ("interneuron", "")
    if ct == "DNp01":
        return "motor", "escape_jump"
    if ct in ("DNa01", "DNa02"):
        lab = side_label(side, "turn_left", "turn_right")
        return ("motor", lab) if lab else ("motor", "flight")
    if ct == "DNb01":
        return "motor", "walk"
    if ct.startswith("DNp"):
        return "motor", "flight"
    return "interneuron", ""


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_annotations(path: Path):
    import pandas as pd
    sep = "\t" if path.suffix in (".tsv", ".txt") else ","
    df = pd.read_csv(path, sep=sep, dtype=str,
                     usecols=lambda c: c in (
                         "root_id", "cell_type", "side", "super_class",
                         "cell_class", "top_nt"))
    ann = {}
    for r in df.itertuples(index=False):
        d = r._asdict()
        ann[str(d["root_id"])] = {
            "cell_type": (d.get("cell_type") or "") if isinstance(
                d.get("cell_type"), str) else "",
            "side": (d.get("side") or "") if isinstance(
                d.get("side"), str) else "",
            "super_class": (d.get("super_class") or "") if isinstance(
                d.get("super_class"), str) else "",
            "cell_class": (d.get("cell_class") or "") if isinstance(
                d.get("cell_class"), str) else "",
            "top_nt": (d.get("top_nt") or "") if isinstance(
                d.get("top_nt"), str) else "",
        }
    return ann


def pick_seeds(ann: dict):
    """Deterministic sensory/motor seed selection. Returns
    (seeds: id -> (role,label), stats)."""
    seeds: dict[str, tuple[str, str]] = {}
    orn_groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    flight_candidates: list[str] = []
    for nid in sorted(ann):
        a = ann[nid]
        role, label = classify(a["cell_type"], a["side"])
        if role == "interneuron":
            continue
        if a["cell_type"].startswith("ORN_"):
            orn_groups[(a["cell_type"], label)].append(nid)
        elif label == "flight":
            flight_candidates.append(nid)
        else:
            seeds[nid] = (role, label)
    orn_kept = 0
    for key in sorted(orn_groups):
        for nid in sorted(orn_groups[key])[:ORN_PER_TYPE_SIDE]:
            seeds[nid] = ("sensory", key[1])
            orn_kept += 1
    # Flight DNs: keep whole types (both sides) in type order until cap.
    by_type: dict[str, list[str]] = defaultdict(list)
    for nid in flight_candidates:
        by_type[ann[nid]["cell_type"]].append(nid)
    flight_kept = 0
    for ct in sorted(by_type):
        ids = sorted(by_type[ct])
        if flight_kept + len(ids) > FLIGHT_DN_CAP and flight_kept:
            continue
        for nid in ids:
            seeds[nid] = ("motor", "flight")
        flight_kept += len(ids)
    stats = {
        "sensory_seeds": sum(1 for r, _ in seeds.values() if r == "sensory"),
        "motor_seeds": sum(1 for r, _ in seeds.values() if r == "motor"),
        "orn_kept": orn_kept, "flight_dn_kept": flight_kept,
        "seed_labels": dict(Counter(f"{r}:{lab}" for r, lab in seeds.values())),
        "seed_cell_types": dict(Counter(
            ann[n]["cell_type"] for n in seeds).most_common(20)),
    }
    return seeds, stats


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--connections", required=True,
                   help="proofread_connections_783.feather")
    p.add_argument("--annotations", required=True,
                   help="Supplemental_file1_neuron_annotations.tsv")
    p.add_argument("--out", default="data-flywire")
    p.add_argument("--max-neurons", type=int, default=1500)
    p.add_argument("--min-synapses", type=float, default=5)
    args = p.parse_args(argv)
    try:
        import pyarrow.feather as feather
    except ImportError:
        print("needs pyarrow+pandas: pip install pyarrow pandas",
              file=sys.stderr)
        return 2
    conn_path, ann_path = Path(args.connections), Path(args.annotations)
    for path, hint in ((conn_path, "Zenodo 10676866 proofread_connections_783.feather"),
                       (ann_path, "flywire_annotations Supplemental_file1 TSV")):
        if not path.exists():
            print(f"not found: {path} (download {hint})", file=sys.stderr)
            return 2

    ann = load_annotations(ann_path)
    seeds, seed_stats = pick_seeds(ann)
    print(f"annotations: {len(ann)} neurons; seeds: "
          f"{seed_stats['sensory_seeds']} sensory, "
          f"{seed_stats['motor_seeds']} motor {seed_stats['seed_labels']}")
    if not seed_stats["sensory_seeds"] or not seed_stats["motor_seeds"]:
        print("no sensory/motor seeds matched -- refusing to invent a "
              "subcircuit", file=sys.stderr)
        return 1
    sensory_ids = {n for n, (r, _) in seeds.items() if r == "sensory"}
    motor_ids = {n for n, (r, _) in seeds.items() if r == "motor"}

    # Memory-light numpy path: 5.3M rows as typed arrays, never
    # Python-object lists (that OOMs small VMs).
    import numpy as np
    table = feather.read_table(
        conn_path,
        columns=["pre_pt_root_id", "post_pt_root_id", "syn_count"]
        + list(NT_COLS))
    pre = table.column("pre_pt_root_id").to_numpy(zero_copy_only=False).astype(np.int64)
    post = table.column("post_pt_root_id").to_numpy(zero_copy_only=False).astype(np.int64)
    syn = table.column("syn_count").to_numpy(zero_copy_only=False).astype(np.float64)
    nt_matrix = np.column_stack([
        table.column(c).to_numpy(zero_copy_only=False).astype(np.float32)
        for c in NT_COLS])
    del table
    n_rows = len(pre)
    print(f"connection rows (pair x neuropil): {n_rows}")

    def mask_of(ids):
        arr = np.array(sorted(int(i) for i in ids), dtype=np.int64)
        return arr

    def isin_sorted(values, sorted_ids):
        pos = np.searchsorted(sorted_ids, values)
        pos = np.minimum(pos, len(sorted_ids) - 1)
        return sorted_ids[pos] == values

    def totals(keys, weights):
        uniq, inv = np.unique(keys, return_inverse=True)
        sums = np.zeros(len(uniq))
        np.add.at(sums, inv, weights)
        return {str(int(k)): float(v) for k, v in zip(uniq, sums)}

    seed_arr = mask_of(seeds)
    pre_seed = isin_sorted(pre, seed_arr)
    post_seed = isin_sorted(post, seed_arr)
    pre_sensory = isin_sorted(pre, mask_of(sensory_ids))
    post_motor = isin_sorted(post, mask_of(motor_ids))
    from_sensory = totals(post[pre_sensory & ~post_seed],
                          syn[pre_sensory & ~post_seed])
    to_motor = totals(pre[post_motor & ~pre_seed],
                      syn[post_motor & ~pre_seed])
    touch_keys = np.concatenate([post[pre_seed & ~post_seed],
                                 pre[post_seed & ~pre_seed]])
    touch_w = np.concatenate([syn[pre_seed & ~post_seed],
                              syn[post_seed & ~pre_seed]])
    seed_touch = totals(touch_keys, touch_w)
    del touch_keys, touch_w, pre_seed, post_seed, pre_sensory, post_motor

    def bridge(nid):
        return math.sqrt(from_sensory.get(nid, 0) * to_motor.get(nid, 0))

    candidates = sorted(
        seed_touch,
        key=lambda n: (-bridge(n), -seed_touch[n], n))
    keep = set(seeds)
    for nid in candidates:
        if len(keep) >= args.max_neurons:
            break
        if nid in ann:  # only annotated neurons enter the extract
            keep.add(nid)
    bridges = sum(1 for n in keep - set(seeds) if bridge(n) > 0)
    print(f"kept {len(keep)} neurons ({len(seeds)} seeds + "
          f"{len(keep) - len(seeds)} interneurons, {bridges} bridge cells "
          f"with sensory-in and motor-out)")

    # Aggregate kept edges across neuropils, vectorised.
    keep_sorted = sorted(keep, key=lambda n: int(n))
    keep_arr = np.array([int(n) for n in keep_sorted], dtype=np.int64)
    pre_idx = np.searchsorted(keep_arr, pre)
    post_idx = np.searchsorted(keep_arr, post)
    n_keep = len(keep_sorted)
    valid = ((pre_idx < n_keep) & (post_idx < n_keep)
             & (keep_arr[np.minimum(pre_idx, n_keep - 1)] == pre)
             & (keep_arr[np.minimum(post_idx, n_keep - 1)] == post))
    pair_key = pre_idx[valid] * n_keep + post_idx[valid]
    uniq_key, inv = np.unique(pair_key, return_inverse=True)
    edge_syn = np.zeros(len(uniq_key))
    np.add.at(edge_syn, inv, syn[valid])
    edge_nt = np.zeros((len(uniq_key), len(NT_COLS)))
    for j in range(len(NT_COLS)):
        np.add.at(edge_nt[:, j], inv,
                  nt_matrix[valid, j].astype(np.float64) * syn[valid])
    edges = {}
    for k, key in enumerate(uniq_key):
        a = keep_sorted[key // n_keep]
        b = keep_sorted[key % n_keep]
        edges[(a, b)] = [float(edge_syn[k])] + [float(v) for v in edge_nt[k]]
    kept_edges = {k: v for k, v in edges.items()
                  if v[0] >= args.min_synapses}
    print(f"edges between kept neurons: {len(edges)} pairs, "
          f"{len(kept_edges)} with >= {args.min_synapses:g} synapses")
    del pre, post, syn, nt_matrix

    # Prune neurons isolated by the min-synapses filter (no kept edge
    # in or out): they can neither receive nor send signal.
    connected = set()
    for a, b in kept_edges:
        connected.add(a); connected.add(b)
    pruned_isolated = sorted(keep - connected)
    keep &= connected
    seeds = {n: v for n, v in seeds.items() if n in keep}
    print(f"pruned {len(pruned_isolated)} isolated neurons; "
          f"final {len(keep)}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    neurons = []
    for nid in sorted(keep, key=lambda n: (seeds.get(n, ("interneuron", ""))[0],
                                           ann[n]["cell_type"], n)):
        a = ann[nid]
        role, label = seeds.get(nid, ("interneuron", ""))
        n = {"id": nid, "name": a["cell_type"], "role": role,
             "side": a["side"], "super_class": a["super_class"],
             "cell_class": a["cell_class"],
             "neurotransmitter": a["top_nt"]}
        if role == "sensory":
            n["modality"] = label
        elif role == "motor":
            n["action"] = label
        neurons.append(n)
    (out / "neurons.json").write_text(json.dumps({
        "_warning": "REAL FlyWire FAFB v783 subcircuit (see "
                    "provenance.json + ../DATA_LICENSE.md). Cell types, "
                    "sides and synapse counts are FlyWire data; "
                    "neurotransmitters are argmax predictions; "
                    "sensory/motor action labels are a documented "
                    "simulator-interface heuristic.",
        "neurons": neurons}, indent=1), encoding="utf-8")
    nt_names = list(NT_COLS.values())
    with open(out / "connections.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pre", "post", "weight", "neurotransmitter"])
        for (a, b) in sorted(kept_edges):
            rec = kept_edges[(a, b)]
            best = max(range(len(nt_names)), key=lambda j: rec[1 + j])
            nt = nt_names[best] if rec[1 + best] > 0 else ""
            w.writerow([a, b, int(rec[0]) if rec[0] == int(rec[0])
                        else rec[0], nt])

    provenance = {
        "dataset": "FlyWire FAFB (female adult fly brain) v783 subcircuit",
        "extracted_with": "tools/extract_flywire.py",
        "connectivity_source": {
            "file": conn_path.name, "md5": md5_of(conn_path),
            "origin": "Zenodo record 10676866, DOI 10.5281/zenodo.10676866",
            "rows_pair_x_neuropil": n_rows},
        "annotations_source": {
            "file": ann_path.name, "md5": md5_of(ann_path),
            "origin": "github.com/flyconnectome/flywire_annotations "
                      "supplemental_files/Supplemental_file1_neuron_annotations.tsv",
            "annotated_neurons": len(ann)},
        "license": "CC BY-NC 4.0 (FlyWire public-release data; "
                   "attribution required, non-commercial use only). "
                   "See DATA_LICENSE.md.",
        "citations": [
            "Dorkenwald et al., Nature 2024 (FlyWire connectome)",
            "Schlegel et al., Nature 2024 (cell-type annotations)",
            "Eckstein, Bates et al., Cell 2024 (neurotransmitter predictions)"],
        "selection": {
            "max_neurons": args.max_neurons,
            "min_synapses": args.min_synapses,
            "orn_cap_per_type_side": ORN_PER_TYPE_SIDE,
            "flight_dn_cap": FLIGHT_DN_CAP,
            **seed_stats,
            "interneurons_kept": len(keep) - len(seeds),
            "pruned_isolated": len(pruned_isolated),
            "bridge_interneurons": bridges,
            "neurons_total": len(keep),
            "edge_pairs_between_kept": len(edges),
            "edges_written": len(kept_edges),
            "role_counts": dict(Counter(n["role"] for n in neurons)),
            "sensory_channels": dict(Counter(
                n.get("modality", "") for n in neurons
                if n["role"] == "sensory")),
            "motor_actions": dict(Counter(
                n.get("action", "") for n in neurons
                if n["role"] == "motor")),
        },
        "heuristic_warning": "Sensory channel and motor action labels are "
                             "a simulator-interface mapping from cell "
                             "type/side (documented in the extractor), "
                             "not measured function for every neuron. "
                             "Neurotransmitters are argmax predictions. "
                             "Rate-model dynamics are an abstraction; "
                             "readouts are not biological measurements.",
    }
    (out / "provenance.json").write_text(
        json.dumps(provenance, indent=1), encoding="utf-8")
    print(f"wrote {out}/neurons.json, connections.csv, provenance.json")

    from flybrain.connectome import channel_coverage, load_connectome
    conn = load_connectome(
        out / "connections.csv", out / "neurons.json",
        source_label="FlyWire FAFB v783 subcircuit (CC BY-NC 4.0)")
    print(json.dumps({
        k: conn.load_report.get(k) for k in (
            "neurons", "edges_final", "role_counts", "sign_counts",
            "mixed_sign_pre_neurons", "isolated_neurons",
            "unreachable_motor_neurons", "warnings")}, indent=2))
    print("channel_coverage:", channel_coverage(conn))
    return 0


if __name__ == "__main__":
    sys.exit(main())
