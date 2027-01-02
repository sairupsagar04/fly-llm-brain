#!/usr/bin/env python3
"""Run the pre-registered odor lateralisation audit.

Protocol: docs/odor-lateralisation-audit.md (written before the
sweep). Usage:
  python3 tools/odor_lateralisation.py [--out results.json]
                                       [--null-seeds N]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flybrain.brains import resolve_brain
from flybrain.connectome import load_connectome
from flybrain.odor_audit import NULL_SEEDS, run_odor_audit


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None, help="write JSON results here")
    ap.add_argument("--null-seeds", type=int, default=len(NULL_SEEDS),
                    help="number of Dale-preserving null graphs")
    args = ap.parse_args(argv)
    spec = resolve_brain("malecns")
    conn = load_connectome(spec["connections"], spec["neurons"],
                           source_label=spec["source_label"])
    result = run_odor_audit(
        conn, null_seeds=NULL_SEEDS[:max(0, args.null_seeds)])
    text = json.dumps(result, indent=1)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
