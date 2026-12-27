"""Extract a sensorimotor subcircuit from a real FlyWire FAFB v783 export.

STATUS: tooling only -- no FlyWire data is bundled in this repo and none
was downloaded while writing this. The bundled data/ graph stays the
labelled synthetic sample until you run this on a real export.

Get the data (CC BY-NC 4.0, attribution required, non-commercial):
  Zenodo record 10676866, file proofread_connections_783.feather
  (852 MB: pre/post root ids, synapse counts, neurotransmitter
  probabilities gaba_avg/ach_avg/glut_avg/oct_avg/ser_avg/da_avg)
  https://zenodo.org/records/10676866
  Cell-type / classification tables: FlyWire Codex download portal
  https://codex.flywire.ai/api/download  (neurons.csv.gz,
  classification.csv.gz, consolidated_cell_types.csv.gz)

Usage:
  pip install pandas pyarrow
  python3 tools/extract_flywire.py \
      --connections proofread_connections_783.feather \
      --cell-types consolidated_cell_types.csv.gz \
      --classification classification.csv.gz \
      --out data-flywire/ --max-neurons 2000 --min-synapses 5

What it does, honestly:
- Seeds = neurons whose cell type matches known sensorimotor classes
  (LC4/LPLC2 looming detectors, ORN olfactory receptor neurons,
  descending neurons DN*, giant fiber). Matching is by the type strings
  in YOUR export; unmatched seeds are reported, never invented.
- Keeps seeds + their 1-hop partners (strongest first) up to
  --max-neurons, edges >= --min-synapses between kept neurons.
- Neurotransmitter = argmax of the *_avg probability columns when
  present (a prediction, labelled as such in the output neurons.json);
  otherwise transmitter is left blank and sign falls back to weight.
- Sensory/motor role assignment is a stated heuristic from cell type
  (ORN/LC4/LPLC2 -> sensory channels, DN*/motor -> motor actions);
  everything else is interneuron. Review neurons.json before trusting
  readouts -- this mapping is the weakest link and is flagged in output.
- Writes connections.csv + neurons.json in this repo's format, then
  prints the loader validation report. Point the server/CLI at it with
  --connections/--neurons and --source-label "FlyWire FAFB v783 subcircuit".
"""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# cell-type substring -> (role, modality-or-action)
TYPE_RULES = [
    ("LPLC2", ("sensory", "looming")), ("LC4", ("sensory", "looming")),
    ("ORN", ("sensory", "olfaction")),  # side split below if side known
    ("GRN", ("sensory", "gustatory")),
    ("DNp", ("motor", "flight")), ("DNa", ("motor", "turn_left")),
    ("DNb", ("motor", "walk")), ("giant fiber", ("motor", "escape_jump")),
    ("GF", ("motor", "escape_jump")),
]
NT_COLS = {"gaba_avg": "gaba", "ach_avg": "acetylcholine",
           "glut_avg": "glutamate", "oct_avg": "octopamine",
           "ser_avg": "serotonin", "da_avg": "dopamine"}


def classify(cell_type: str, side: str = ""):
    ct = str(cell_type or "")
    for needle, (role, label) in TYPE_RULES:
        if needle.lower() in ct.lower():
            if label == "olfaction" and side:
                label = "odor_left" if str(side).lower().startswith("l") else "odor_right"
            return role, label
    return "interneuron", ""


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--connections", required=True,
                   help="proofread_connections_783.feather (or .csv/.csv.gz "
                        "with pre/post/syn_count columns)")
    p.add_argument("--cell-types", help="consolidated_cell_types.csv.gz")
    p.add_argument("--classification", help="classification.csv.gz (side info)")
    p.add_argument("--out", default="data-flywire")
    p.add_argument("--max-neurons", type=int, default=2000)
    p.add_argument("--min-synapses", type=float, default=5)
    args = p.parse_args(argv)
    try:
        import pandas as pd
    except ImportError:
        print("needs pandas+pyarrow: pip install pandas pyarrow", file=sys.stderr)
        return 2
    path = Path(args.connections)
    if not path.exists():
        print(f"not found: {path}\nDownload proofread_connections_783.feather "
              "from https://zenodo.org/records/10676866 (852 MB, CC BY-NC 4.0)",
              file=sys.stderr)
        return 2
    df = (pd.read_feather(path) if path.suffix == ".feather"
          else pd.read_csv(path))
    cols = {c.lower(): c for c in df.columns}
    pre = next((cols[k] for k in ("pre_root_id", "pre", "presynaptic_id") if k in cols), None)
    post = next((cols[k] for k in ("post_root_id", "post", "postsynaptic_id") if k in cols), None)
    wcol = next((cols[k] for k in ("syn_count", "synapse_count", "count", "weight") if k in cols), None)
    if not pre or not post or not wcol:
        print(f"need pre/post/weight columns, got {list(df.columns)}", file=sys.stderr)
        return 2
    df = df[df[wcol] >= args.min_synapses]
    types, sides = {}, {}
    if args.cell_types:
        ct = pd.read_csv(args.cell_types)
        idc = next((c for c in ct.columns if "root" in c.lower() or c.lower() == "id"), ct.columns[0])
        tc = next((c for c in ct.columns if "type" in c.lower()), ct.columns[-1])
        types = {str(r[idc]): str(r[tc]) for _, r in ct.iterrows()}
    if args.classification:
        cl = pd.read_csv(args.classification)
        idc = next((c for c in cl.columns if "root" in c.lower() or c.lower() == "id"), cl.columns[0])
        sc = next((c for c in cl.columns if c.lower() == "side"), None)
        if sc:
            sides = {str(r[idc]): str(r[sc]) for _, r in cl.iterrows()}
    seeds = {nid for nid, t in types.items()
             if classify(t, sides.get(nid, ""))[0] != "interneuron"}
    print(f"seed sensorimotor neurons matched by cell type: {len(seeds)}")
    if not seeds:
        print("no seeds matched -- check --cell-types file/columns; "
              "refusing to invent a subcircuit", file=sys.stderr)
        return 1
    # 1-hop partners of seeds, strongest edges first, cap total neurons
    touch = df[df[pre].astype(str).isin(seeds) | df[post].astype(str).isin(seeds)]
    touch = touch.sort_values(wcol, ascending=False)
    keep = set(seeds)
    for _, r in touch.iterrows():
        for nid in (str(r[pre]), str(r[post])):
            if len(keep) < args.max_neurons:
                keep.add(nid)
    sub = df[df[pre].astype(str).isin(keep) & df[post].astype(str).isin(keep)]
    nt_present = [c for c in NT_COLS if c in df.columns]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    neurons = []
    for nid in sorted(keep):
        role, label = classify(types.get(nid, ""), sides.get(nid, ""))
        n = {"id": nid, "name": types.get(nid, ""), "role": role}
        if role == "sensory":
            n["modality"] = label
        elif role == "motor":
            n["action"] = label
        neurons.append(n)
    (out / "neurons.json").write_text(json.dumps({
        "_warning": "FlyWire FAFB v783 subcircuit extracted by "
                    "tools/extract_flywire.py. Neurotransmitters are "
                    "argmax predictions; sensory/motor roles are a "
                    "cell-type heuristic -- review before trusting.",
        "neurons": neurons}, indent=1), encoding="utf-8")
    with open(out / "connections.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pre", "post", "weight", "neurotransmitter"])
        for _, r in sub.iterrows():
            nt = ""
            if nt_present:
                best = max(nt_present, key=lambda c: float(r.get(c, 0) or 0))
                if float(r.get(best, 0) or 0) > 0:
                    nt = NT_COLS[best]
            w.writerow([str(r[pre]), str(r[post]), float(r[wcol]), nt])
    print(f"wrote {out}/neurons.json ({len(neurons)} neurons) and "
          f"connections.csv ({len(sub)} edges)")
    from flybrain.connectome import load_connectome
    conn = load_connectome(out / "connections.csv", out / "neurons.json",
                           source_label="FlyWire FAFB v783 subcircuit")
    print(json.dumps({k: conn.load_report[k] for k in
                      ("neurons", "edges_final", "sign_counts", "warnings")},
                     indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
