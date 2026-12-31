"""LC10a -> AOTU019/AOTU025 -> DNa01/DNa02 path audit + chase eval.

Usage (from repo root):
  python3 tools/lc10_path_audit.py [--seeds 50] [--json-out PATH]
                                   [--raw-dir ~/workspace/malecns-raw]

--raw-dir re-checks audited edges against the raw MaleCNS feather
weights (>=5 synapses) when pyarrow is available; without pyarrow
it reports that honestly instead of pretending to have checked.
The shipped extract was already built with min_synapses=5
(data-malecns/provenance.json).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def raw_recheck(conn, raw_dir):
    """Verify audited-type edges have >=5 raw synapses (if possible)."""
    raw_dir = Path(raw_dir).expanduser()
    weights_file = raw_dir / (
        "connectome-weights-male-cns-v1.0-minconf-0.5-"
        "traced-only.feather")
    if not weights_file.exists():
        return {"checked": False,
                "reason": f"raw weights file not found: {weights_file}"}
    try:
        import pyarrow.feather as feather
    except ImportError:
        return {"checked": False,
                "reason": "pyarrow not installed in this "
                          "environment; raw feather not re-read. "
                          "Extract provenance records "
                          "min_synapses=5 at build time."}
    from flybrain.experiment import LC10_TYPES
    audited_ids = {int(n.id) for n in conn.neurons
                   if n.name in LC10_TYPES}
    table = feather.read_table(
        weights_file, columns=["body_pre", "body_post", "weight"])
    pre = table.column("body_pre").to_numpy()
    post = table.column("body_post").to_numpy()
    weight = table.column("weight").to_numpy()
    import numpy as np
    mask = np.isin(pre, list(audited_ids)) & np.isin(
        post, list(audited_ids))
    w = weight[mask]
    return {"checked": True, "audited_raw_edges": int(mask.sum()),
            "min_raw_synapses": float(w.min()) if len(w) else None,
            "edges_below_5": int((w < 5).sum()) if len(w) else 0}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--brain", choices=["flywire", "malecns"],
                   default="malecns")
    p.add_argument("--seeds", type=int, default=50,
                   help="held-out chase seeds (seed_base 20270101)")
    p.add_argument("--raw-dir", default=None)
    p.add_argument("--json-out", default=None)
    args = p.parse_args(argv)
    from flybrain.brains import resolve_brain
    from flybrain.connectome import load_connectome
    from flybrain.experiment import (lc10_path_audit,
                                     run_lc10_chase_trials)
    spec = resolve_brain(args.brain)
    conn = load_connectome(spec["connections"], spec["neurons"],
                           source_label=spec["source_label"])
    audit = lc10_path_audit(conn)
    print(f"{spec['source_label']}: {conn.n} neurons, {conn.edges} edges")
    for name, pool in audit["pools"].items():
        print(f"{name:8s} total={pool['total']} "
              f"L={len(pool['left'])} R={len(pool['right'])} "
              f"roles={pool['roles']} nt={pool['transmitters']}")
    for block_name, agg in audit["direct_blocks"].items():
        for key, a in agg.items():
            print(f"{key:38s} edges={a['edges']:3d} "
                  f"sum_w={a['sum_weight']:+.4f} "
                  f"mean_w={a['mean_weight']:+.4f}")
    for name, th in audit["two_hop"].items():
        top = list(th["by_intermediate_type"].items())[:5]
        print(f"{name}: paths={th['paths']} "
              f"sum_product={th['sum_product']:+.6f} top={top}")
    print("LC10a inputs:", audit["lc10a_inputs"])
    chase = run_lc10_chase_trials(conn, brain_source=spec["brain_source"],
                                  seeds=args.seeds)
    for name, row in chase["readouts"].items():
        print(f"chase {name:12s} lat={row['lateralisation']:+.4f} "
              f"sign_acc={row['sign_accuracy']:.3f} "
              f"left={row['mean_turn_left_dot']:+.4f} "
              f"right={row['mean_turn_right_dot']:+.4f}")
    print("decision:", chase["decision"])
    result = {"audit": audit, "chase_held_out": chase}
    if args.raw_dir:
        result["raw_recheck"] = raw_recheck(conn, args.raw_dir)
        print("raw recheck:", result["raw_recheck"])
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1) + "\n",
                       encoding="utf-8")
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
