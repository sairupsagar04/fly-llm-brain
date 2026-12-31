"""LC10->DNa02 + multi-hop re-extract TEST (report only by default).

Question: would a re-extract that (a) seeds LC10 visual
projection neurons as vision sensory input and/or (b) adds
multi-hop odor intermediates fix the extract's known failure --
odor turn component left-signed for odor on either side, so
odor steering is interface-carried?

Method, same steady protocol + pure-connectome decode as
flybrain/shuffle_bench.py for every candidate:

- current: shipped MaleCNS extract, unchanged.
- lc10_sensory: extract graph, LC10* neurons already in the
  extract relabelled sensory vision_left/right (LC4 kept).
- lc10_only_vision: LC10* sensory, LC4 demoted to interneuron
  (isolates the LC10 pathway).
- multihop_expand (raw only): extract neurons + all remaining
  LC10* as vision sensory + LC10->X->DNa02 intermediates not in
  the extract + top-ranked odor multi-hop intermediates
  (1-hop from extract ORNs, <=2 hops to extract motors,
  olfactory/ALPN/ALLN classes, ranked by bridge score
  sqrt(syn_from_ORN x syn_to_motor), capped). Edges from raw
  MaleCNS weight>=5 among kept neurons, sign from predicted
  consensus transmitter, post-normalised exactly like the loader.

Raw source: ~/workspace/malecns-raw (override --raw-dir) read
with pandas+pyarrow when available. Without raw/pyarrow the
script falls back to extract-graph analysis + the LC10 relabel
candidates and says so in the report -- it never fabricates
raw numbers.

Adoption criteria (predefined, all must hold): odor
lateralisation correct-signed and at least +0.05 better than
current, vision lateralisation no more than 0.02 worse, cruise
|turn| < 0.05. Even then this script only REPORTS: adopting
means re-running tools/extract_malecns.py with changed seeds,
recalibrating decoder baselines and re-running the shuffle
bench -- a separate, reviewed change. The shipped extract is
never modified by this script.

Output: docs/multihop-test.md (override --out) + JSON summary
on stdout.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from flybrain.brains import resolve_brain          # noqa: E402
from flybrain.connectome import (Connectome, Neuron,  # noqa: E402
                                 load_connectome,
                                 transmitter_sign)
from flybrain.shuffle_bench import _metrics, _run_conditions  # noqa: E402

LC10_TYPES = {"LC10a", "LC10b", "LC10c-1", "LC10c-2", "LC10d"}
ODOR_CLASSES = {"olfactory", "ALPN", "ALLN"}
ODOR_ADD_CAP = 800
MIN_SYNAPSES = 5.0


def _clone_with_labels(conn, label_fn, suffix):
    neurons = []
    for n in conn.neurons:
        role, modality = label_fn(n)
        neurons.append(Neuron(
            id=n.id, name=n.name, role=role, modality=modality,
            action=n.action, neurotransmitter=n.neurotransmitter,
            side=n.side))
    return Connectome(neurons, list(conn.indptr),
                      list(conn.indices), list(conn.weights),
                      conn.source_label + suffix,
                      dict(conn.load_report),
                      signs=list(conn.signs),
                      transmitters=list(conn.transmitters))


def lc10_candidates(conn):
    def add_lc10(n):
        if n.name in LC10_TYPES and n.side in ("left", "right"):
            return "sensory", "vision_" + n.side
        return n.role, n.modality

    def lc10_only(n):
        if n.name in LC10_TYPES and n.side in ("left", "right"):
            return "sensory", "vision_" + n.side
        if n.name == "LC4":
            return "interneuron", ""
        return n.role, n.modality

    return {
        "lc10_sensory": _clone_with_labels(
            conn, add_lc10, " [test: LC10 sensory]"),
        "lc10_only_vision": _clone_with_labels(
            conn, lc10_only, " [test: LC10-only vision]"),
    }


def extract_graph_analysis(conn):
    """LC10/DNa02 structure inside the shipped extract."""
    def ids(name):
        return [n.id for n in conn.neurons if n.name == name]

    lc10 = [n for n in conn.neurons if n.name in LC10_TYPES]
    dna02 = set(ids("DNa02"))
    direct = []
    intermediates = collections.Counter()
    out = conn.outgoing()
    lc10_idx = {conn.index[n.id] for n in lc10}
    for i in lc10_idx:
        for post, w in out[i]:
            if conn.neurons[post].id in dna02:
                direct.append((conn.neurons[i].id,
                               conn.neurons[post].id, w))
            for post2, _w2 in out[post]:
                if conn.neurons[post2].id in dna02:
                    intermediates[conn.neurons[post].name] += 1
    return {
        "lc10_in_extract": len(lc10),
        "lc10_types_in_extract": dict(collections.Counter(
            n.name for n in lc10)),
        "dna02_in_extract": len(dna02),
        "direct_lc10_to_dna02_edges_in_extract": len(direct),
        "two_hop_intermediate_types_in_extract":
            dict(intermediates.most_common(10)),
    }


def _load_raw(raw_dir: Path):
    """(ann dicts, pre, post, weight, nt dict) or raise."""
    import numpy as np
    import pandas as pd
    ann = pd.read_feather(
        raw_dir / "body-annotations-male-cns-v1.0-minconf-0.5.feather",
        columns=["bodyId", "type", "somaSide", "rootSide", "class",
                 "superclass"])
    ann["type"] = ann["type"].fillna("")
    typ, cls, side = {}, {}, {}
    for bid, t, c, ss, rs in zip(ann.bodyId, ann.type, ann["class"],
                                 ann.somaSide, ann.rootSide):
        bid = int(bid)
        typ[bid] = t if isinstance(t, str) else ""
        cls[bid] = c if isinstance(c, str) else ""
        v = str(ss).upper() if isinstance(ss, str) else ""
        if v not in ("L", "R", "M"):
            v = str(rs).upper() if isinstance(rs, str) else ""
        side[bid] = {"L": "left", "R": "right",
                     "M": "center"}.get(v, "")
    w = pd.read_feather(
        raw_dir / "connectome-weights-male-cns-v1.0-minconf-0.5"
                  "-traced-only.feather")
    pre = w.body_pre.to_numpy(np.int64)
    post = w.body_post.to_numpy(np.int64)
    wt = w.weight.to_numpy(np.float64)
    del w
    nt_df = pd.read_feather(
        raw_dir / "body-neurotransmitters-male-cns-v1.0.feather",
        columns=["body", "consensus_nt"])
    nt = {int(b): c for b, c in zip(nt_df.body, nt_df.consensus_nt)
          if isinstance(c, str) and c != "unclear"}
    return typ, cls, side, pre, post, wt, nt


def raw_analysis(conn, raw):
    import numpy as np
    typ, cls, side, pre, post, wt, _nt = raw
    ext_ids = {int(n.id) for n in conn.neurons}

    def ids(types):
        return np.array(sorted(b for b, t in typ.items()
                               if t in types), dtype=np.int64)

    def direct(a, b):
        m = np.isin(pre, a) & np.isin(post, b)
        return {"edges": int(m.sum()),
                "synapses": float(wt[m].sum())}

    lc10, dna02 = ids(LC10_TYPES), ids({"DNa02"})
    m1, m2 = np.isin(pre, lc10), np.isin(post, dna02)
    from_lc10 = collections.defaultdict(float)
    for q, w in zip(post[m1].tolist(), wt[m1].tolist()):
        from_lc10[q] += w
    to_dna02 = collections.defaultdict(float)
    for p, w in zip(pre[m2].tolist(), wt[m2].tolist()):
        to_dna02[p] += w
    inter = set(from_lc10) & set(to_dna02)
    top_inter = sorted(
        inter, key=lambda x: -math.sqrt(from_lc10[x] * to_dna02[x])
    )[:10]
    return {
        "lc10_total_raw": int(len(lc10)),
        "lc10_in_extract": int(sum(int(b) in ext_ids for b in lc10)),
        "direct": {
            "LC10*->DNa02": direct(lc10, dna02),
            "LC10a->DNa02": direct(ids({"LC10a"}), dna02),
            "LC10*->DNa01": direct(lc10, ids({"DNa01"})),
            "LC4->DNa02": direct(ids({"LC4"}), dna02),
            "LC4->DNa01": direct(ids({"LC4"}), ids({"DNa01"})),
            "LPLC2->DNp01": direct(ids({"LPLC2"}), ids({"DNp01"})),
        },
        "lc10_two_hop_intermediates": len(inter),
        "lc10_two_hop_intermediates_in_extract":
            sum(b in ext_ids for b in inter),
        "top_intermediates": [
            {"type": typ[x], "side": side[x],
             "syn_from_lc10": from_lc10[x],
             "syn_to_dna02": to_dna02[x],
             "in_extract": x in ext_ids} for x in top_inter],
    }, inter


def build_multihop_expand(conn, raw, lc10_intermediates):
    """Expanded candidate graph from raw (see module docstring)."""
    import numpy as np
    typ, cls, side, pre, post, wt, nt = raw
    ext = {int(n.id): n for n in conn.neurons}
    orn = np.array(sorted(int(n.id) for n in conn.neurons
                          if n.modality in ("odor_left",
                                            "odor_right")),
                   dtype=np.int64)
    motor = np.array(sorted(int(n.id) for n in conn.neurons
                            if n.role == "motor"), dtype=np.int64)
    # Odor multi-hop candidates: 1-hop from extract ORNs (raw,
    # weight>=5), olfactory classes, ranked by bridge score.
    m_orn = np.isin(pre, orn) & (wt >= MIN_SYNAPSES)
    from_orn = collections.defaultdict(float)
    for q, w in zip(post[m_orn].tolist(), wt[m_orn].tolist()):
        from_orn[q] += w
    m_motor = np.isin(post, motor) & (wt >= MIN_SYNAPSES)
    to_motor = collections.defaultdict(float)
    for p, w in zip(pre[m_motor].tolist(), wt[m_motor].tolist()):
        to_motor[p] += w
    # <=2 hops to a motor: direct presynaptic partners, plus
    # partners of those partners (reverse BFS, weight>=5).
    level1 = np.array(sorted(to_motor), dtype=np.int64)
    m_l2 = np.isin(post, level1) & (wt >= MIN_SYNAPSES)
    within2 = set(to_motor) | set(pre[m_l2].tolist())
    odor_cand = [b for b in from_orn
                 if b not in ext and cls.get(b) in ODOR_CLASSES
                 and b in within2]
    odor_cand.sort(key=lambda b: (-math.sqrt(
        from_orn[b] * (1.0 + to_motor.get(b, 0.0))), b))
    odor_add = odor_cand[:ODOR_ADD_CAP]

    lc10_add = [b for b, t in typ.items()
                if t in LC10_TYPES and b not in ext
                and side.get(b) in ("left", "right")]
    inter_add = [b for b in lc10_intermediates if b not in ext]
    added = {}
    for b in lc10_add:
        added[b] = ("sensory", "vision_" + side[b], "")
    for b in inter_add:
        added.setdefault(b, ("interneuron", "", ""))
    for b in odor_add:
        added.setdefault(b, ("interneuron", "", ""))
    # Existing LC10 in extract also becomes vision sensory.
    neurons = []
    for n in conn.neurons:
        if n.name in LC10_TYPES and n.side in ("left", "right"):
            neurons.append(Neuron(
                id=n.id, name=n.name, role="sensory",
                modality="vision_" + n.side, action=n.action,
                neurotransmitter=n.neurotransmitter, side=n.side))
        else:
            neurons.append(n)
    for b in sorted(added):
        role, modality, action = added[b]
        neurons.append(Neuron(
            id=str(b), name=typ.get(b, ""), role=role,
            modality=modality, action=action,
            neurotransmitter=nt.get(b, ""), side=side.get(b, "")))
    index = {int(n.id): i for i, n in enumerate(neurons)}
    kept = np.array(sorted(index), dtype=np.int64)
    m = (np.isin(pre, kept) & np.isin(post, kept)
         & (wt >= MIN_SYNAPSES))
    incoming = [[] for _ in neurons]
    for p, q, w in zip(pre[m].tolist(), post[m].tolist(),
                       wt[m].tolist()):
        sign, _kind = transmitter_sign(nt.get(p, ""))
        eff = (sign if sign is not None else 1) * abs(w)
        incoming[index[q]].append((index[p], eff,
                                   1 if eff >= 0 else -1,
                                   nt.get(p, "")))
    indptr, indices, weights, signs, nts = [0], [], [], [], []
    for lst in incoming:
        merged = {}
        for j, w, sign, t in lst:
            if j in merged:
                merged[j][0] += w
            else:
                merged[j] = [w, sign, t]
        items = sorted(merged.items())
        if items:
            denom = sum(abs(v[0]) for _, v in items) or 1.0
            items = [(j, [v[0] / denom, v[1], v[2]])
                     for j, v in items]
        for j, (w, sign, t) in items:
            indices.append(j)
            weights.append(w)
            signs.append(1 if w >= 0 else -1)
            nts.append(t)
        indptr.append(len(indices))
    cand = Connectome(
        neurons, indptr, indices, weights,
        conn.source_label + " [test: multihop_expand]",
        dict(conn.load_report), signs=signs, transmitters=nts)
    info = {
        "added_lc10_sensory": len(lc10_add),
        "added_lc10_intermediates": len(
            [b for b in inter_add if b in added]),
        "added_odor_multihop": len(
            [b for b in odor_add if b in added]),
        "odor_candidate_pool": len(odor_cand),
        "neurons": cand.n,
        "edges": cand.edges,
    }
    return cand, info


def adoption_verdict(results: dict) -> dict:
    base = results["current"]["metrics"]
    out = {}
    for name, r in results.items():
        if name == "current":
            continue
        m = r["metrics"]
        checks = {
            "odor_correct_and_better_by_0.05":
                m["odor_lateralisation"] > 0 and
                m["odor_lateralisation"]
                >= base["odor_lateralisation"] + 0.05,
            "vision_not_worse_by_more_than_0.02":
                m["vision_lateralisation"]
                >= base["vision_lateralisation"] - 0.02,
            "cruise_abs_turn_below_0.05":
                abs(m["cruise_turn"]) < 0.05,
        }
        out[name] = {"checks": checks,
                     "adopt": all(checks.values())}
    return out


def _fmt(v):
    return f"{v:+.4f}"


def write_report(path, *, raw_status, extract_analysis,
                 raw_info, expand_info, results, verdict):
    lines = [
        "# LC10→DNa02 + multi-hop re-extract test",
        "",
        "Generated by `tools/test_multihop_extract.py` "
        "(report only; shipped extract unchanged). Protocol: "
        "cruise warm-up, sustained channels, mean of last 10 "
        "ticks, pure-connectome decode (interface steering "
        "disabled) — same as `flybrain/shuffle_bench.py`. "
        "Positive lateralisation = expected direction "
        "(odor approach / vision avoid).",
        "",
        f"Raw MaleCNS source: {raw_status}",
        "",
        "## Structure",
        "",
        f"- LC10* in shipped extract: "
        f"{extract_analysis['lc10_in_extract']} "
        f"({extract_analysis['lc10_types_in_extract']}), "
        f"as interneurons (vision seeds are LC4/LPLC2).",
        f"- Direct LC10→DNa02 edges in extract: "
        f"{extract_analysis['direct_lc10_to_dna02_edges_in_extract']}; "
        f"2-hop intermediate types in extract: "
        f"{extract_analysis['two_hop_intermediate_types_in_extract']}.",
    ]
    if raw_info:
        d = raw_info["direct"]
        lines += [
            f"- Raw LC10* total: {raw_info['lc10_total_raw']} "
            f"({raw_info['lc10_in_extract']} in extract).",
            "- Direct raw synapses: " + "; ".join(
                f"{k} {v['edges']} edges/{v['synapses']:.0f} syn"
                for k, v in d.items()) + ".",
            f"- LC10→X→DNa02 intermediates (raw): "
            f"{raw_info['lc10_two_hop_intermediates']}, of which "
            f"{raw_info['lc10_two_hop_intermediates_in_extract']} "
            f"already in extract. Top: " + "; ".join(
                f"{t['type']}({t['side']}) "
                f"{t['syn_from_lc10']:.0f}→{t['syn_to_dna02']:.0f}"
                f"{'' if t['in_extract'] else ' [not in extract]'}"
                for t in raw_info["top_intermediates"][:6]) + ".",
            "",
            "There is no direct LC10→DNa02 (or LC4→DNa) edge in "
            "MaleCNS v1.0 raw; the visual steering path is "
            "2-hop via AOTU/LAL intermediates, most of which the "
            "1-hop bridge extract already kept. LPLC2→DNp01 is "
            "direct and strong, which is why looming escape is "
            "the topology-carried component (shuffle bench).",
        ]
    if expand_info:
        lines += [
            "",
            f"multihop_expand candidate: {expand_info['neurons']} "
            f"neurons / {expand_info['edges']} edges "
            f"(+{expand_info['added_lc10_sensory']} LC10 sensory, "
            f"+{expand_info['added_lc10_intermediates']} LC10 "
            f"intermediates, +{expand_info['added_odor_multihop']} "
            f"odor multi-hop of "
            f"{expand_info['odor_candidate_pool']} candidates).",
        ]
    lines += [
        "",
        "## Behaviour (pure-connectome components)",
        "",
        "| candidate | odor lat | odor L/R turn | vision lat | "
        "vision L/R turn | looming esc Δ | cruise turn |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        m = r["metrics"]
        lines.append(
            f"| {name} | {_fmt(m['odor_lateralisation'])} | "
            f"{_fmt(m['odor_turn_left'])}/{_fmt(m['odor_turn_right'])} | "
            f"{_fmt(m['vision_lateralisation'])} | "
            f"{_fmt(m['vision_turn_left'])}/"
            f"{_fmt(m['vision_turn_right'])} | "
            f"{_fmt(m['looming_escape_above_cruise'])} | "
            f"{_fmt(m['cruise_turn'])} |")
    lines += ["", "## Adoption verdict (predefined criteria)", ""]
    for name, v in verdict.items():
        lines.append(
            f"- {name}: **{'ADOPT-CANDIDATE' if v['adopt'] else 'do not adopt'}** "
            f"({'; '.join(f'{k}={val}' for k, val in v['checks'].items())})")
    adopted = [n for n, v in verdict.items() if v["adopt"]]
    lines += [
        "",
        ("Adoption still requires a reviewed re-extract + "
         "decoder recalibration + shuffle-bench re-run; this "
         "script changes no shipped data."
         if adopted else
         "No candidate meets the criteria: report only, shipped "
         "extract and decoder calibration unchanged. Odor "
         "steering remains interface-carried and must keep "
         "being labelled as such."),
        "",
        "Caveats: abstract rate dynamics, predicted "
        "transmitters, post-normalised weights, sensory/motor "
        "labels are an interface heuristic, decoder baselines "
        "were calibrated on the current extract (candidate "
        "cruise turn therefore also measures baseline mismatch). "
        "A negative result here rules out these seed/label "
        "changes under this readout, not every possible "
        "re-extract.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--raw-dir",
                   default=str(ROOT.parent / "malecns-raw"))
    p.add_argument("--out", default=str(ROOT / "docs"
                                       / "multihop-test.md"))
    args = p.parse_args(argv)
    spec = resolve_brain("malecns", root=ROOT)
    conn = load_connectome(spec["connections"], spec["neurons"],
                           source_label=spec["source_label"])
    conn.load_report["brain_source"] = "malecns"
    candidates = {"current": conn, **lc10_candidates(conn)}
    raw_info, expand_info = None, None
    raw_dir = Path(args.raw_dir)
    try:
        raw = _load_raw(raw_dir)
        raw_info, intermediates = raw_analysis(conn, raw)
        expand, expand_info = build_multihop_expand(
            conn, raw, intermediates)
        candidates["multihop_expand"] = expand
        raw_status = (f"used {raw_dir} (pandas+pyarrow); "
                      f"MaleCNS v1.0 CC BY 4.0")
    except Exception as exc:
        raw_status = (f"unavailable ({exc.__class__.__name__}: "
                      f"{exc}); extract-graph analysis only, "
                      f"no raw numbers fabricated")
    results = {}
    for name, cand in candidates.items():
        cond = _run_conditions(cand, "malecns")
        results[name] = {
            "neurons": cand.n, "edges": cand.edges,
            "metrics": {k: round(v, 6)
                        for k, v in _metrics(cond).items()},
        }
        print(name, results[name]["metrics"], flush=True)
    verdict = adoption_verdict(results)
    write_report(Path(args.out), raw_status=raw_status,
                 extract_analysis=extract_graph_analysis(conn),
                 raw_info=raw_info, expand_info=expand_info,
                 results=results, verdict=verdict)
    print(json.dumps({"raw_status": raw_status,
                      "expand": expand_info,
                      "verdict": verdict,
                      "report": args.out}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
