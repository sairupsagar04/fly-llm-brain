"""Visualisation data export (JSON) + a self-contained HTML viewer.

The JSON is the deliverable other tools can consume (schema_version 1):
nodes with role/modality/action and final activation, directed weighted
edges, per-step activation history (optionally capped to the most active
neurons so real FlyWire-sized graphs stay exportable), motor readout,
sensory modalities and provenance labels. The HTML viewer embeds that same
JSON inline — no CDN, no network — and draws motor bars plus an activation
strip per role group. It is a data viewer, not a brain atlas: node order is
file order, positions carry no anatomical meaning.
"""
from __future__ import annotations
import html, json
from pathlib import Path
from .connectome import Connectome

SCHEMA_VERSION = 1


def viz_data(conn: Connectome, result, modalities=None, scenario="",
             provenance=None, max_history_neurons=2000) -> dict:
    """Build visualisation data from a rate SimResult or SpikeResult."""
    final = list(result.final)
    spike_counts = getattr(result, "spike_counts", None)
    order = sorted(range(conn.n), key=lambda i: -abs(final[i]))
    history_idx = sorted(order[:max_history_neurons]) if conn.n > max_history_neurons \
        else list(range(conn.n))
    nodes = []
    for i, n in enumerate(conn.neurons):
        node = {"id": n.id, "name": n.name, "role": n.role,
                "modality": n.modality, "action": n.action,
                "final_activation": round(final[i], 6)}
        if spike_counts is not None:
            node["spike_count"] = spike_counts[i]
        nodes.append(node)
    edges = []
    for post in range(conn.n):
        for k in range(conn.indptr[post], conn.indptr[post + 1]):
            edges.append({"source": conn.neurons[conn.indices[k]].id,
                          "target": conn.neurons[post].id,
                          "weight": round(conn.weights[k], 6)})
    data = {
        "schema_version": SCHEMA_VERSION,
        "kind": "flybrain_visualisation",
        "source_label": conn.source_label,
        "scenario": scenario,
        "mode": getattr(result, "mode", "rate"),
        "provenance": provenance or {},
        "modalities": modalities or {},
        "motor_readout": result.motor_readout(conn),
        "neurons": conn.n, "edges": conn.edges,
        "steps": len(result.history),
        "nodes": nodes, "edge_list": edges,
        "history_neuron_ids": [conn.neurons[i].id for i in history_idx],
        "history": [[round(step[i], 6) for i in history_idx]
                    for step in result.history],
        "history_truncated": len(history_idx) < conn.n,
        "load_report": conn.load_report,
    }
    if spike_counts is not None:
        data["spike_params"] = getattr(result, "params", {})
        data["raster"] = [[conn.neurons[i].id for i in step]
                          for step in result.raster]
    return data


def write_viz_json(path, conn, result, **kw) -> dict:
    data = viz_data(conn, result, **kw)
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def viz_html(data: dict) -> str:
    """Self-contained viewer; data embedded, everything escaped."""
    payload = json.dumps(data).replace("</", "<\\/")
    title = html.escape(f"Fly Brain — {data.get('scenario') or 'simulation'}")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
body{{font-family:system-ui,sans-serif;margin:2rem;background:#101418;color:#e8edf2}}
.bar{{display:flex;align-items:center;gap:.6rem;margin:.25rem 0}}
.bar span{{width:11rem;text-align:right;font-family:monospace}}
.track{{flex:1;background:#232a31;height:1rem}} .fill{{background:#e0a458;height:100%}}
small{{color:#9fb0bf}} canvas{{background:#171d23;width:100%}}
</style></head><body>
<h1>{title}</h1>
<p><small id="meta"></small></p>
<h2>Motor readout</h2><div id="motor"></div>
<h2>Activation history (rows = neurons in file order, columns = steps)</h2>
<canvas id="heat" height="320"></canvas>
<p><small>Node order is file order — no anatomical layout is implied.
Source label and provenance are in the embedded JSON.</small></p>
<script>
const DATA = {payload};
document.getElementById('meta').textContent =
  DATA.source_label + ' | mode=' + DATA.mode + ' | neurons=' + DATA.neurons +
  ' edges=' + DATA.edges + ' steps=' + DATA.steps;
const motor = document.getElementById('motor');
for (const [k, v] of Object.entries(DATA.motor_readout)) {{
  const row = document.createElement('div'); row.className = 'bar';
  row.innerHTML = '<span></span><div class="track"><div class="fill"></div></div><b></b>';
  row.querySelector('span').textContent = k;
  row.querySelector('.fill').style.width = Math.max(0, Math.min(1, v)) * 100 + '%';
  row.querySelector('b').textContent = v.toFixed(3);
  motor.appendChild(row);
}}
const c = document.getElementById('heat'), ctx = c.getContext('2d');
c.width = c.clientWidth || 900;
const rows = DATA.history_neuron_ids.length, cols = DATA.history.length;
const cw = c.width / Math.max(cols, 1), ch = c.height / Math.max(rows, 1);
DATA.history.forEach((step, x) => step.forEach((v, y) => {{
  const a = Math.max(0, Math.min(1, Math.abs(v)));
  ctx.fillStyle = v < 0 ? `rgba(90,140,220,${{a}})` : `rgba(224,164,88,${{a}})`;
  ctx.fillRect(x * cw, y * ch, Math.ceil(cw), Math.ceil(ch));
}}));
</script></body></html>
"""


def write_viz_html(path, conn, result, **kw) -> dict:
    data = viz_data(conn, result, **kw)
    Path(path).write_text(viz_html(data), encoding="utf-8")
    return data
