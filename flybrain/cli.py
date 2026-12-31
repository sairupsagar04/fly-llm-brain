from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from .ablations import run_ablation, top_pathways
from .benchmarks import run_benchmarks
from .brains import resolve_brain
from .cache import load_connectome_cached
from .config import load_config, load_presets
from .connectome import load_connectome
from .model_compare import compare_models
from .runlog import append_run_log, write_trace_csv
from .ollama_client import OllamaClient
from .pipeline import run_scenario
from .viz import write_viz_html, write_viz_json

ROOT = Path(__file__).resolve().parent.parent

def main(argv=None):
    p = argparse.ArgumentParser(prog="flybrain", description="Fly Brain LLM: Ollama + connectome simulation")
    p.add_argument("scenario", nargs="*", help="environmental scenario text")
    p.add_argument("--brain", choices=["flywire", "malecns"],
                   default=None,
                   help="default flywire (data-flywire/); malecns = "
                        "MaleCNS v1.0 extract (data-malecns/); or "
                        "FLYBRAIN_BRAIN env")
    p.add_argument("--connections", default=None,
                   help="custom connections CSV(.gz); with --neurons")
    p.add_argument("--neurons", default=None)
    p.add_argument("--source-label", default=None)
    p.add_argument("--steps", type=int, default=None,
                   help="default 12 (rate) / 60 (spiking)")
    p.add_argument("--normalize", choices=["post", "sqrt", "none"], default=None,
                   help="weight normalisation: post (default, row-sum), sqrt, "
                        "or none (raw synapse counts; preserves E/I balance)")
    p.add_argument("--mode", choices=["rate", "spiking"], default="rate",
                   help="rate = leaky tanh (default); spiking = LIF option")
    p.add_argument("--model", default="qwen2.5-coder:3b")
    p.add_argument("--ollama-host", default="http://localhost:11434")
    p.add_argument("--no-llm", action="store_true", help="keyword/template fallback only (labelled)")
    p.add_argument("--json", action="store_true")
    p.add_argument("--validate", action="store_true",
                   help="print the load/validation report for the data files and exit")
    p.add_argument("--strict", action="store_true",
                   help="fail loading if validation produces any warning")
    p.add_argument("--benchmark", action="store_true",
                   help="run internal consistency benchmarks and exit")
    p.add_argument("--viz-json", metavar="PATH", help="write visualisation data JSON")
    p.add_argument("--viz-html", metavar="PATH", help="write self-contained visualisation HTML")
    p.add_argument("--config", metavar="PATH", help="JSON config file (see flybrain/config.py)")
    p.add_argument("--preset", metavar="NAME", help="scenario preset from presets file")
    p.add_argument("--presets-file", default=str(ROOT / "config/presets.json"))
    p.add_argument("--seed", type=int, default=None, help="deterministic seed (ablations/logs)")
    p.add_argument("--decay", type=float, default=None, help="leak/memory term in [0,1)")
    p.add_argument("--gain", type=float, default=None)
    p.add_argument("--excitatory-gain", type=float, default=None)
    p.add_argument("--inhibitory-gain", type=float, default=None)
    p.add_argument("--cache-dir", metavar="PATH", help="cache built CSR graph here (content-hash keyed)")
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument("--ablation", type=int, metavar="N",
                   help="run N seeded shuffled-graph controls for this scenario and exit")
    p.add_argument("--ablation-mode", choices=["rewire", "shuffle_weights"], default="rewire")
    p.add_argument("--compare-models", metavar="A,B",
                   help="compare Ollama models as translators on edge cases and exit")
    p.add_argument("--run-log", metavar="PATH", help="append JSONL run artifact")
    p.add_argument("--trace-csv", metavar="PATH", help="write step-by-step activation trace CSV")
    p.add_argument("--pure-connectome", action="store_true",
                   help="disable ALL interface steering terms "
                        "(odor/vision/looming/taste/learning); "
                        "labelled, shares in output")
    p.add_argument("--silence", metavar="NEURON_ID", action="append",
                   default=[],
                   help="silence a neuron id (activation zeroed "
                        "every step); repeatable")
    p.add_argument("--shuffle-bench", type=int, metavar="SEEDS",
                   default=None,
                   help="run real-vs-degree-preserving-shuffled "
                        "benchmark with N seeds and exit")
    p.add_argument("--inspect-neuron", metavar="NEURON_ID",
                   default=None, help="print neuron inspect JSON and exit")
    p.add_argument("--search-neurons", metavar="QUERY", default=None,
                   help="search neurons by id/type/role and exit")
    p.add_argument("--top-pathways", action="store_true",
                   help="print strongest contributing edges + top motor chain")
    args = p.parse_args(argv)
    _spec = resolve_brain(args.brain, args.connections, args.neurons,
                          args.source_label, root=ROOT)
    args.connections, args.neurons = _spec["connections"], _spec["neurons"]
    args.source_label = _spec["source_label"]
    args.brain_source = _spec["brain_source"]

    try:
        cfg = load_config(args.config, overrides={
            "model": args.model if args.model != "qwen2.5-coder:3b" else None,
            "ollama_host": args.ollama_host
                if args.ollama_host != "http://localhost:11434" else None,
            "steps": args.steps, "mode": args.mode if args.mode != "rate" else None,
            "decay": args.decay, "gain": args.gain,
            "excitatory_gain": args.excitatory_gain,
            "inhibitory_gain": args.inhibitory_gain,
            "seed": args.seed, "cache_dir": args.cache_dir,
            "normalize": args.normalize})
    except (ValueError, FileNotFoundError) as exc:
        print(f"Config failed: {exc}", file=sys.stderr); return 2
    args.model, args.ollama_host = cfg["model"], cfg["ollama_host"]
    args.steps, args.mode = cfg["steps"], cfg["mode"]

    if args.compare_models:
        names = [n.strip() for n in args.compare_models.split(",") if n.strip()]
        clients = {n: OllamaClient(args.ollama_host, n) for n in names}
        clients["keyword_baseline"] = None
        print(json.dumps(compare_models(clients), indent=2))
        return 0
    try:
        if cfg["cache_dir"]:
            conn, cache_info = load_connectome_cached(
                args.connections, args.neurons, cfg["cache_dir"],
                source_label=args.source_label, strict=args.strict,
                normalize=cfg["normalize"],
                rebuild=args.rebuild_cache)
            print(f"Cache: {cache_info['cache']} ({cache_info.get('reason', cache_info['path'])})",
                  file=sys.stderr)
        else:
            conn = load_connectome(args.connections, args.neurons,
                                   source_label=args.source_label, strict=args.strict,
                                   normalize=cfg["normalize"])
    except (ValueError, FileNotFoundError) as exc:
        print(f"Data load failed: {exc}", file=sys.stderr)
        return 2

    if args.shuffle_bench:
        from .shuffle_bench import run_shuffle_bench
        print(json.dumps(run_shuffle_bench(
            conn, brain_source=args.brain_source,
            seeds=args.shuffle_bench), indent=2))
        return 0
    if args.inspect_neuron:
        from .neuron_tools import inspect_neuron
        try:
            print(json.dumps(inspect_neuron(
                conn, args.inspect_neuron,
                silenced_ids=args.silence), indent=2))
        except KeyError as exc:
            print(f"Inspect failed: {exc}", file=sys.stderr); return 2
        return 0
    if args.search_neurons:
        from .neuron_tools import search_neurons
        print(json.dumps(search_neurons(
            conn, args.search_neurons,
            silenced_ids=args.silence), indent=2))
        return 0
    if args.validate:
        print(json.dumps(conn.load_report, indent=2))
        return 0 if conn.load_report.get("valid") else 1
    if args.benchmark:
        expect_sample = "SYNTHETIC" in args.source_label.upper()
        report = run_benchmarks(conn, expect_sample=expect_sample)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            for c in report["checks"]:
                print(f"[{'PASS' if c['passed'] else 'FAIL'}] {c['name']}: {c['detail']}")
            print(f"{report['passed']}/{report['total']} checks passed "
                  f"({report['timings_seconds']})")
            print(report["note"])
        return 0 if report["all_passed"] else 1

    scenario = " ".join(args.scenario).strip()
    if args.preset:
        try:
            presets = load_presets(args.presets_file)
        except (ValueError, FileNotFoundError) as exc:
            print(f"Presets failed: {exc}", file=sys.stderr); return 2
        if args.preset not in presets:
            print(f"Unknown preset {args.preset!r}; have {sorted(presets)}",
                  file=sys.stderr); return 2
        scenario = presets[args.preset]["scenario"]
    if not scenario:
        scenario = input("Scenario> ").strip()
    client = None if args.no_llm else OllamaClient(args.ollama_host, args.model)
    if args.ablation:
        from .translator import ScenarioTranslator
        reading = ScenarioTranslator(client).translate(scenario)
        seeds = tuple(cfg["seed"] + i for i in range(args.ablation))
        report = run_ablation(conn, reading.modalities, seeds=seeds,
                              mode=args.ablation_mode,
                              steps=args.steps or 12, decay=cfg["decay"],
                              gain=cfg["gain"],
                              excitatory_gain=cfg["excitatory_gain"],
                              inhibitory_gain=cfg["inhibitory_gain"])
        report["scenario"] = scenario
        report["modality_provenance"] = reading.provenance
        print(json.dumps(report, indent=2, default=str))
        return 0
    result, sim = run_scenario(conn, scenario, steps=args.steps, client=client,
                               use_llm=not args.no_llm, mode=args.mode,
                               return_sim=True, decay=cfg["decay"],
                               gain=cfg["gain"],
                               excitatory_gain=cfg["excitatory_gain"],
                               inhibitory_gain=cfg["inhibitory_gain"],
                               pure_connectome=args.pure_connectome,
                               silenced_ids=args.silence or None)
    if args.run_log:
        rec = append_run_log(args.run_log, result.to_dict(), config=cfg,
                             seed=cfg["seed"])
        print(f"Run log appended: {args.run_log} fingerprint={rec['fingerprint']}",
              file=sys.stderr)
    if args.trace_csv:
        write_trace_csv(args.trace_csv, conn, sim)
        print(f"Trace written: {args.trace_csv}", file=sys.stderr)
    viz_kw = dict(modalities=result.modalities, scenario=scenario,
                  provenance={"modalities": result.modality_provenance,
                              "interpretation": result.interpretation_provenance})
    if args.viz_json:
        write_viz_json(args.viz_json, conn, sim, **viz_kw)
        print(f"Visualisation data written: {args.viz_json}", file=sys.stderr)
    if args.viz_html:
        write_viz_html(args.viz_html, conn, sim, **viz_kw)
        print(f"Visualisation HTML written: {args.viz_html}", file=sys.stderr)
    if args.top_pathways and args.mode == "rate":
        print(json.dumps(top_pathways(conn, sim), indent=2, default=str),
              file=sys.stderr)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2)); return 0
    print(f"Source: {result.source_label} | mode={result.mode} neurons={result.neurons} "
          f"edges={result.edges} steps={result.steps}")
    for w in result.validation_warnings:
        print(f"  validation warning: {w}")
    sensory = ", ".join(f"{k}={v:.2f}" for k, v in result.modalities.items() if v > 0)
    print(f"Sensory ({result.modality_provenance}): {sensory or 'none'}")
    print("Motor readout:")
    for k, v in result.motor.items():
        print(f"  {k:18s} {v:.3f} {'#' * int(max(0.0, v) * 30)}")
    d = result.commands
    print(f"Decoder: turn={d['turn']:+.3f} thrust={d['thrust_signed']:+.3f} "
          f"escape={d['escape']:.3f} climb={d['climb']:+.3f}")
    print(f"Steering mode: {result.steering_mode} "
          f"shares={result.command_shares}")
    print(f"\nInterpretation ({result.interpretation_provenance}):\n{result.interpretation}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
