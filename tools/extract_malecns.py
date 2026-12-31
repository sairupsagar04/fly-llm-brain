"""Extract a sensorimotor subcircuit from MaleCNS v1.0 (male CNS).

Source: public GCS bucket flyem-male-cns/v1.0/connectome-data/
flat-connectome/ (CC BY 4.0, attribution required). Files:
connectome-weights-...-traced-only.feather (body_pre, body_post,
weight), body-annotations-...feather (bodyId, type, superclass,
class, somaSide, rootSide, dimorphism...), body-neurotransmitters
...feather (body, consensus_nt -- PREDICTED, labelled as such).

Selection (deterministic, documented in provenance.json):
- Sensory seeds: LPLC2 -> looming (all), LC4 -> vision_left/right by
  somaSide (all), ORN_* -> odor_left/right by rootSide (somaSide is
  null for ORNs in MaleCNS), capped per (type, side).
- Gustatory class neurons capped per type, labelled sensory/
  gustatory and driven as one taste-intensity pool. MaleCNS
  annotations carry NO sweet/bitter valence for these types
  (receptorType only putative ppk23/ppk25/IR52b on a subset), so
  valence must stay a labelled interface term downstream.
- Motor seeds: DNp01 (giant fiber) -> escape_jump, DNa01/DNa02 ->
  turn_left/right by somaSide, DNb01 -> walk, other DNp* -> flight
  capped by whole types. Action labels are a simulator-interface
  heuristic, not measured function.
- Foma: requested seed type; absent from MaleCNS v1.0 annotations
  (verified 2026-12-30) -- reported in provenance, never invented.
- Interneurons fill budget: 1-hop partners of seeds ranked by
  bridge score sqrt(syn from sensory x syn to motor), ties by total
  seed synapses then bodyId.
- Edges between kept neurons, weight >= --min-synapses, written
  gzip-compressed CSV (loader builds CSR; raw feathers never ship).
- Sex/dimorphism: dataset is adult MALE CNS; per-neuron dimorphism
  annotation preserved in neurons.json when present.
"""
from __future__ import annotations
import argparse, base64, csv, gzip, hashlib, io, json, math, sys
from collections import Counter, defaultdict
from pathlib import Path

ORN_PER_TYPE_SIDE = 4
GUST_PER_TYPE = 4
FLIGHT_DN_CAP = 200


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def side_of(row) -> str:
    for key in ("somaSide", "rootSide"):
        v = str(row.get(key) or "").strip().upper()
        if v == "L":
            return "left"
        if v == "R":
            return "right"
        if v == "M":
            return "center"
    return ""


def classify(cell_type: str, side: str, cls: str):
    ct = str(cell_type or "").strip()
    if ct == "LPLC2":
        return "sensory", "looming"
    if ct == "LC4":
        return "sensory", ("vision_" + side) if side in ("left", "right") else "vision_center"
    if ct.startswith("ORN_"):
        return ("sensory", "odor_" + side) if side in ("left", "right") else ("interneuron", "")
    if ct == "DNp01":
        return "motor", "escape_jump"
    if ct in ("DNa01", "DNa02"):
        return ("motor", "turn_" + side) if side in ("left", "right") else ("motor", "flight")
    if ct == "DNb01":
        return "motor", "walk"
    if ct.startswith("DNp"):
        return "motor", "flight"
    return "interneuron", ""


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--weights", required=True)
    p.add_argument("--annotations", required=True)
    p.add_argument("--neurotransmitters", required=True)
    p.add_argument("--optic-columns", default=None,
                   help="optic-column-type-assignments xlsx (provenance only)")
    p.add_argument("--out", default="data-malecns")
    p.add_argument("--max-neurons", type=int, default=8000)
    p.add_argument("--min-synapses", type=float, default=5)
    args = p.parse_args(argv)
    try:
        import numpy as np
        import pandas as pd
    except ImportError:
        print("needs pandas+pyarrow: pip install pandas pyarrow", file=sys.stderr)
        return 2
    paths = {k: Path(getattr(args, k)) for k in
             ("weights", "annotations", "neurotransmitters")}
    for k, path in paths.items():
        if not path.exists():
            print(f"not found: {path}", file=sys.stderr)
            return 2

    ann_df = pd.read_feather(paths["annotations"])
    ann = {}
    for d in ann_df.to_dict("records"):  # 'class' is a keyword; itertuples renames it
        bid = int(d["bodyId"])
        ann[bid] = {
            "type": d.get("type") if isinstance(d.get("type"), str) else "",
            "superclass": d.get("superclass") if isinstance(d.get("superclass"), str) else "",
            "class": d.get("class") if isinstance(d.get("class"), str) else "",
            "side": side_of(d),
            "dimorphism": d.get("dimorphism") if isinstance(d.get("dimorphism"), str) else "",
            "status": d.get("status") if isinstance(d.get("status"), str) else "",
        }
    nt_df = pd.read_feather(paths["neurotransmitters"],
                            columns=["body", "consensus_nt"])
    nt = {}
    for body, consensus in zip(nt_df["body"].to_numpy(),
                               nt_df["consensus_nt"].to_numpy()):
        if isinstance(consensus, str) and consensus != "unclear":
            nt[int(body)] = consensus
    del nt_df

    # --- seeds ---
    seeds: dict[int, tuple[str, str]] = {}
    orn_groups: dict[tuple, list] = defaultdict(list)
    gust_groups: dict[str, list] = defaultdict(list)
    flight_by_type: dict[str, list] = defaultdict(list)
    foma_count = 0
    for bid in sorted(ann):
        a = ann[bid]
        if a["type"] == "Foma":
            foma_count += 1
        role, label = classify(a["type"], a["side"], a["class"])
        if a["type"].startswith("ORN_") and role == "sensory":
            orn_groups[(a["type"], label)].append(bid)
        elif label == "flight" and role == "motor":
            flight_by_type[a["type"]].append(bid)
        elif role != "interneuron":
            seeds[bid] = (role, label)
        elif a["class"] == "gustatory" and a["type"]:
            gust_groups[a["type"]].append(bid)
    orn_kept = 0
    for key in sorted(orn_groups):
        for bid in sorted(orn_groups[key])[:ORN_PER_TYPE_SIDE]:
            seeds[bid] = ("sensory", key[1]); orn_kept += 1
    flight_kept = 0
    for ct in sorted(flight_by_type):
        ids = sorted(flight_by_type[ct])
        if flight_kept + len(ids) > FLIGHT_DN_CAP and flight_kept:
            continue
        for bid in ids:
            seeds[bid] = ("motor", "flight")
        flight_kept += len(ids)
    gust_kept = 0
    for ct in sorted(gust_groups):
        for bid in sorted(gust_groups[ct])[:GUST_PER_TYPE]:
            if bid not in seeds:
                seeds[bid] = ("sensory", "gustatory"); gust_kept += 1
    # NOTE: shipped extract (2026-12-30) ranked interneurons with
    # gustatory seeds NOT counted as sensory; they were relabelled
    # sensory/gustatory in place 2026-12-31 without re-extracting,
    # so a fresh run may select a slightly different interneuron
    # set. Provenance in data-malecns/ records the shipped set.
    sensory_ids = {b for b, (r, _) in seeds.items() if r == "sensory"
                   and seeds[b][1] != "gustatory"}
    motor_ids = {b for b, (r, _) in seeds.items() if r == "motor"}
    print(f"annotations {len(ann)}; seeds sensory={len(sensory_ids)} "
          f"motor={len(motor_ids)} gustatory={gust_kept} foma={foma_count}")
    if not sensory_ids or not motor_ids:
        print("no sensory/motor seeds -- refusing", file=sys.stderr)
        return 1

    w = pd.read_feather(paths["weights"],
                        columns=["body_pre", "body_post", "weight"])
    pre = w["body_pre"].to_numpy(dtype=np.int64)
    post = w["body_post"].to_numpy(dtype=np.int64)
    weight = w["weight"].to_numpy(dtype=np.float64)
    del w
    n_rows = len(pre)
    print(f"weight rows {n_rows}")

    def mask_of(ids):
        arr = np.array(sorted(ids), dtype=np.int64)
        return np.isin(pre, arr), np.isin(post, arr)

    pre_sens, post_sens = mask_of(sensory_ids)
    pre_motor, post_motor = mask_of(motor_ids)
    # bridge score for 1-hop partners: syn sensory->x and x->motor
    from_sens: dict[int, float] = defaultdict(float)
    to_motor: dict[int, float] = defaultdict(float)
    total_seed: dict[int, float] = defaultdict(float)
    m = pre_sens & (weight >= 1)
    for b, wt in zip(post[m].tolist(), weight[m].tolist()):
        from_sens[b] += wt; total_seed[b] += wt
    m = post_motor & (weight >= 1)
    for b, wt in zip(pre[m].tolist(), weight[m].tolist()):
        to_motor[b] += wt; total_seed[b] += wt
    # also partners on either side of any seed (1-hop neighbourhood)
    seed_arr = np.array(sorted(seeds), dtype=np.int64)
    m = np.isin(pre, seed_arr) | np.isin(post, seed_arr)
    partners = set(post[m].tolist()) | set(pre[m].tolist())
    partners -= set(seeds)
    partners = {b for b in partners if b in ann}
    ranked = sorted(
        partners,
        key=lambda b: (-math.sqrt(from_sens.get(b, 0) * to_motor.get(b, 0)),
                       -total_seed.get(b, 0), b))
    budget = max(0, args.max_neurons - len(seeds))
    interneurons = ranked[:budget]
    kept = set(seeds) | set(interneurons)
    print(f"partners {len(partners)} kept interneurons {len(interneurons)} "
          f"total {len(kept)}")

    kept_arr = np.array(sorted(kept), dtype=np.int64)
    em = (np.isin(pre, kept_arr) & np.isin(post, kept_arr)
          & (weight >= args.min_synapses))
    e_pre, e_post, e_w = pre[em], post[em], weight[em]
    print(f"edges kept {len(e_pre)} (min_syn {args.min_synapses})")
    # prune isolated non-seeds
    connected = set(e_pre.tolist()) | set(e_post.tolist())
    isolated = [b for b in interneurons if b not in connected]
    if isolated:
        kept -= set(isolated)
        interneurons = [b for b in interneurons if b in connected]
        kept_arr = np.array(sorted(kept), dtype=np.int64)
        em = (np.isin(pre, kept_arr) & np.isin(post, kept_arr)
              & (weight >= args.min_synapses))
        e_pre, e_post, e_w = pre[em], post[em], weight[em]
        print(f"pruned isolated {len(isolated)}; final {len(kept)}n "
              f"{len(e_pre)}e")

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    neurons = []
    for bid in sorted(kept):
        role, label = seeds.get(bid, ("interneuron", ""))
        a = ann[bid]
        row = {"id": str(bid), "name": a["type"], "role": role,
               "side": a["side"], "super_class": a["superclass"],
               "cell_class": a["class"],
               "neurotransmitter": nt.get(bid, "")}
        if role == "sensory":
            row["modality"] = label
        if role == "motor":
            row["action"] = label
        if a["dimorphism"]:
            row["dimorphism"] = a["dimorphism"]
        neurons.append(row)
    (out / "neurons.json").write_text(json.dumps({
        "_warning": "REAL MaleCNS v1.0 (adult MALE CNS) subcircuit, "
                    "CC BY 4.0. Neurotransmitters are consensus "
                    "PREDICTIONS, not measurements. Sensory/motor "
                    "action labels are a documented simulator-"
                    "interface heuristic. See provenance.json.",
        "neurons": neurons}, indent=1))
    order = np.lexsort((e_post, e_pre))
    _buf = io.BytesIO()
    with gzip.GzipFile(fileobj=_buf, mode="wb", compresslevel=9,
                       mtime=0) as _gz, io.TextIOWrapper(
            _gz, encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["pre", "post", "weight", "neurotransmitter"])
        for i in order:
            b = int(e_pre[i])
            wr.writerow([b, int(e_post[i]), int(e_w[i]), nt.get(b, "")])
    (out / "connections.csv.gz.b64").write_bytes(
        base64.encodebytes(_buf.getvalue()))
    prov = {
        "dataset": "MaleCNS v1.0 (adult male Drosophila central "
                   "nervous system) subcircuit",
        "sex": "male (dimorphism annotation preserved per neuron "
               "when present; do not mix silently with female "
               "FlyWire FAFB)",
        "extracted_with": "tools/extract_malecns.py",
        "license": "CC BY 4.0 (attribution required). MaleCNS / "
                   "Janelia FlyEM, Google Research, University of "
                   "Cambridge, MRC LMB. See DATA_LICENSE.md.",
        "citations": ["Berg et al., Cell 2026 (MaleCNS v1.0)",
                      "male-cns.janelia.org"],
        "sources": {k: {"file": paths[k].name, "bytes": paths[k].stat().st_size,
                        "md5": md5_of(paths[k])} for k in paths},
        "selection": {
            "max_neurons": args.max_neurons,
            "min_synapses": args.min_synapses,
            "orn_cap_per_type_side": ORN_PER_TYPE_SIDE,
            "gustatory_cap_per_type": GUST_PER_TYPE,
            "flight_dn_cap": FLIGHT_DN_CAP,
            "foma_in_annotations": foma_count,
            "foma_note": "Foma absent from MaleCNS v1.0 type "
                         "annotations (verified 2026-12-30); not "
                         "invented, no substitute labelled as Foma.",
            "sensory_seeds": len(sensory_ids),
            "motor_seeds": len(motor_ids),
            "gustatory_seeds_kept": gust_kept,
            "orn_kept": orn_kept, "flight_dn_kept": flight_kept,
            "seed_labels": dict(Counter(f"{r}:{l}" for r, l in seeds.values())),
            "interneurons_kept": len(interneurons),
            "pruned_isolated": len(isolated),
            "neurons_total": len(kept),
            "edges_written": int(len(e_pre)),
            "weight_rows_total": int(n_rows),
            "role_counts": dict(Counter(n["role"] for n in neurons)),
            "sensory_channels": dict(Counter(
                n.get("modality", "") for n in neurons if n["role"] == "sensory")),
            "motor_actions": dict(Counter(
                n.get("action", "") for n in neurons if n["role"] == "motor")),
            "nt_predicted_counts": dict(Counter(
                n["neurotransmitter"] or "(unclear/none)" for n in neurons)),
        },
        "heuristic_warning": "Sensory/motor labels are a simulator-"
            "interface mapping from cell type/side, not measured "
            "function. Neurotransmitters are consensus predictions. "
            "Rate/spiking dynamics are abstractions; readouts are "
            "not biological measurements.",
    }
    if args.optic_columns:
        oc = Path(args.optic_columns)
        if oc.exists():
            prov["sources"]["optic_columns"] = {
                "file": oc.name, "bytes": oc.stat().st_size,
                "md5": md5_of(oc),
                "origin": "flyconnectome/2025malecns supplemental_data",
                "note": "provenance/reference only; full LPLC2/LC4 "
                        "type pools kept, no single column faked"}
    (out / "provenance.json").write_text(json.dumps(prov, indent=1))
    print(json.dumps(prov["selection"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
