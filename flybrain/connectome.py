"""Sparse Drosophila connectome propagation (stdlib only, CSR) + load validation.

Real-data honesty rules carried over from v1 and strengthened:
- Edges to neurons missing from the neuron file are skipped and *counted*,
  never invented or silently dropped.
- Bad / non-finite weights are skipped and counted, never replaced with a
  fabricated value.
- Duplicate edges are merged (summed) and counted.
- The loader returns a validation report (``conn.load_report``) describing
  exactly what was read, kept, skipped and what looks suspicious, so a real
  FlyWire export can be checked before any simulation result is trusted.
"""
from __future__ import annotations
import base64, csv, gzip, io, json, math
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path

ROLES = ("sensory", "interneuron", "motor")
MODALITIES = ("vision", "olfaction", "mechanosensory",
              "gustatory", "thermosensory", "hygrosensory")
# Bilateral / spatial sensory channels. A sensory neuron's ``modality``
# may be a legacy modality above OR one of these channels, so raycast
# vision (left/centre/right), looming and bilateral antennae map onto
# distinct sensory populations instead of one broadcast scalar.
CHANNELS = ("vision_left", "vision_center", "vision_right", "looming",
            "odor_left", "odor_right")
CHANNEL_PARENT = {"vision_left": "vision", "vision_center": "vision",
                  "vision_right": "vision", "looming": "vision",
                  "odor_left": "olfaction", "odor_right": "olfaction"}

# Neurotransmitter -> assumed sign. This is a stated modelling assumption,
# not a measurement: in Drosophila, acetylcholine is the main excitatory
# transmitter, GABA and histamine (photoreceptors) are inhibitory, and
# glutamate is often inhibitory via GluCl channels (unlike vertebrates).
# Monoamines (dopamine/serotonin/octopamine/tyramine) are modulatory: no
# fixed sign is assumed, the signed weight decides and the edge is flagged.
NEUROTRANSMITTER_SIGN = {
    "acetylcholine": 1, "ach": 1, "cholinergic": 1,
    "gaba": -1, "gabaergic": -1,
    "histamine": -1, "histaminergic": -1,
    "glutamate": -1, "glutamatergic": -1,
}
MODULATORY_TRANSMITTERS = {"dopamine", "dopaminergic", "serotonin",
                           "serotonergic", "octopamine", "octopaminergic",
                           "tyramine", "tyraminergic"}


def parse_sign(value):
    """'+1'/'-1'/'excitatory'/'inhibitory'/'E'/'I' -> +1/-1, else None."""
    if value is None:
        return None
    s = str(value).strip().lower()
    if s in ("1", "+1", "+", "excitatory", "exc", "e", "positive"):
        return 1
    if s in ("-1", "-", "inhibitory", "inh", "i", "negative"):
        return -1
    return None


def transmitter_sign(name):
    """(sign_or_None, kind) kind: excitatory|inhibitory|modulatory|unknown."""
    key = str(name or "").strip().lower()
    if not key:
        return None, "unknown"
    if key in MODULATORY_TRANSMITTERS:
        return None, "modulatory"
    sign = NEUROTRANSMITTER_SIGN.get(key)
    if sign is None:
        return None, "unknown"
    return sign, "excitatory" if sign > 0 else "inhibitory"


@dataclass
class Neuron:
    id: str; name: str = ""; role: str = "interneuron"  # sensory|interneuron|motor
    modality: str = ""   # for sensory: vision/olfaction/...
    action: str = ""     # for motor: walk/turn_left/...
    neurotransmitter: str = ""  # optional, e.g. acetylcholine/gaba (Dale)
    # Hemisphere from the source annotation (left|right|center|"").
    # Preserved through the loader (Phase 2): the population decoder's
    # by-side audit readout needs it, and dropping it silently made
    # left/right motor pools indistinguishable downstream.
    side: str = ""
    # Source annotation classes (MaleCNS super_class / cell_class,
    # e.g. ol_intrinsic / ALPN). Preserved 2027-01-02 for the odor
    # + optic audits: dropping them made annotation-defined pools
    # (ALPN, ALLN, MBON, optic intrinsic) invisible downstream.
    # Empty when the source file carries no such annotation.
    super_class: str = ""
    cell_class: str = ""


@dataclass
class Connectome:
    neurons: list[Neuron]
    # CSR by post-synaptic row: for neuron i, incoming (pre_index, weight)
    indptr: list[int]; indices: list[int]; weights: list[float]
    source_label: str = "unknown"
    load_report: dict = field(default_factory=dict)
    index: dict[str, int] = field(default_factory=dict)
    # Per-edge sign (+1/-1) and transmitter, parallel to indices/weights.
    # Empty means "derive sign from the signed weight" (back-compat).
    signs: list[int] = field(default_factory=list)
    transmitters: list[str] = field(default_factory=list)
    def __post_init__(self):
        self.index = {n.id: i for i, n in enumerate(self.neurons)}
        if len(self.signs) != len(self.weights):
            self.signs = [1 if w >= 0 else -1 for w in self.weights]
        if len(self.transmitters) != len(self.weights):
            self.transmitters = [""] * len(self.weights)
    @property
    def n(self): return len(self.neurons)
    @property
    def edges(self): return len(self.indices)
    def by_role(self, role):
        cache = getattr(self, "_by_role_cache", None)
        if cache is None:
            cache = {}
            for n in self.neurons:
                cache.setdefault(n.role, []).append(n)
            self._by_role_cache = cache
        return cache.get(role, [])
    def outgoing(self):
        """Adjacency list pre_index -> [(post_index, weight), ...] (built on demand)."""
        out: list[list[tuple[int, float]]] = [[] for _ in self.neurons]
        for post in range(self.n):
            for k in range(self.indptr[post], self.indptr[post + 1]):
                out[self.indices[k]].append((post, self.weights[k]))
        return out


def load_neurons(path, strict=False) -> list[Neuron]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = data["neurons"] if isinstance(data, dict) else data
    if not isinstance(rows, list) or not rows:
        raise ValueError("neurons file must contain a non-empty list of neurons")
    out, problems = [], []
    for pos, r in enumerate(rows):
        if not isinstance(r, dict) or "id" not in r:
            problems.append(f"neuron row {pos}: missing 'id'")
            continue
        role = str(r.get("role", "interneuron")).strip().lower()
        if role not in ROLES:
            problems.append(f"neuron {r['id']}: unknown role {role!r} (kept as interneuron)")
            role = "interneuron"
        modality = str(r.get("modality", "")).strip().lower()
        if role == "sensory" and modality and modality not in MODALITIES + CHANNELS:
            problems.append(f"neuron {r['id']}: unknown modality {modality!r}")
        nt = str(r.get("neurotransmitter", r.get("transmitter",
                 r.get("nt", ""))) or "").strip().lower()
        side = str(r.get("side", "") or "").strip().lower()
        if side and side not in ("left", "right", "center"):
            problems.append(f"neuron {r['id']}: unknown side {side!r} "
                            "(kept as given)")
        out.append(Neuron(id=str(r["id"]), name=str(r.get("name", "")),
                          role=role, modality=modality,
                          action=str(r.get("action", "")).strip().lower(),
                          neurotransmitter=nt, side=side,
                          super_class=str(r.get("super_class", "")
                                          or "").strip(),
                          cell_class=str(r.get("cell_class", "")
                                         or "").strip()))
    if problems and strict:
        raise ValueError("neuron validation failed: " + "; ".join(problems[:10]))
    if len({n.id for n in out}) != len(out):
        raise ValueError("duplicate neuron id")
    if not out:
        raise ValueError("no valid neurons loaded")
    load_neurons.last_problems = problems  # surfaced via load_report
    return out
load_neurons.last_problems = []


def load_connectome(connections_csv, neurons_json, source_label="unknown",
                    normalize="post", strict=False) -> Connectome:
    """CSV columns: pre,post,weight  (aliases: source/target, synapses/count).

    Streams row-by-row (real FlyWire exports can be large). The returned
    connectome carries ``load_report``; with ``strict=True`` any warning
    (skipped rows, missing role coverage, unreachable motors, ...) raises.
    """
    if normalize not in ("post", "sqrt", "none"):
        raise ValueError(f"normalize must be post|sqrt|none, got {normalize!r}")
    neurons = load_neurons(neurons_json, strict=strict)
    idx = {n.id: i for i, n in enumerate(neurons)}
    incoming: list[list[tuple[int, float]]] = [[] for _ in neurons]
    report = {
        "source_label": source_label, "normalize": normalize,
        "neurons": len(neurons),
        "role_counts": dict(Counter(n.role for n in neurons)),
        "sensory_modalities": dict(Counter(n.modality or "(none)"
                                           for n in neurons if n.role == "sensory")),
        "motor_actions": dict(Counter(n.action or "(none)"
                                      for n in neurons if n.role == "motor")),
        "side_counts": dict(Counter(n.side or "(none)" for n in neurons)),
        "motor_action_sides": dict(Counter(
            f"{n.action or '(none)'}:{n.side or '(none)'}"
            for n in neurons if n.role == "motor")),
        "rows_read": 0, "edges_kept_raw": 0, "edges_final": 0,
        "skipped_unmapped_neuron": 0, "skipped_bad_weight": 0,
        "skipped_blank_row": 0, "duplicate_edges_merged": 0,
        "self_loops": 0, "negative_weights": 0, "zero_weights": 0,
        "weight_min": None, "weight_max": None, "weight_mean": None,
        "neuron_problems": list(load_neurons.last_problems),
        "sign_counts": {"excitatory": 0, "inhibitory": 0,
                        "modulatory": 0, "unknown": 0},
        "sign_source_counts": {"explicit_column": 0, "transmitter_column": 0,
                               "pre_neuron_transmitter": 0, "weight_sign": 0},
        "sign_conflicts": 0, "transmitter_counts": {},
        "warnings": [],
    }
    w_sum = 0.0
    if str(connections_csv).endswith(".gz.b64"):
        # Base64-wrapped gzip CSV (text-safe for GitHub snapshot
        # pushes, which reject binary files).
        raw = base64.b64decode(Path(connections_csv).read_bytes())
        _ctx = io.TextIOWrapper(gzip.GzipFile(fileobj=io.BytesIO(raw)),
                                encoding="utf-8-sig", newline="")
    elif str(connections_csv).endswith(".gz"):
        _ctx = gzip.open(connections_csv, "rt", newline="",
                         encoding="utf-8-sig")
    else:
        _ctx = open(connections_csv, newline="", encoding="utf-8-sig")
    with _ctx as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames: raise ValueError("connections.csv has no header")
        cols = {c.strip().lower(): c for c in reader.fieldnames if c}
        pre_c = next((cols[k] for k in ("pre", "source", "pre_id", "presynaptic",
                                         "pre_root_id", "presynaptic_id") if k in cols), None)
        post_c = next((cols[k] for k in ("post", "target", "post_id", "postsynaptic",
                                          "post_root_id", "postsynaptic_id") if k in cols), None)
        w_c = next((cols[k] for k in ("weight", "synapses", "count", "syn_count",
                                       "synapse_count", "n_synapses") if k in cols), None)
        sign_c = next((cols[k] for k in ("sign", "edge_sign", "ei", "e_i")
                       if k in cols), None)
        nt_c = next((cols[k] for k in ("neurotransmitter", "transmitter",
                                        "nt", "pre_transmitter") if k in cols), None)
        if not pre_c or not post_c:
            raise ValueError(f"need pre/post columns, got {reader.fieldnames}")
        report["columns_used"] = {"pre": pre_c, "post": post_c, "weight": w_c,
                                  "sign": sign_c, "neurotransmitter": nt_c}
        if w_c is None:
            report["warnings"].append("no weight column found; every edge weight = 1.0")
        for row in reader:
            report["rows_read"] += 1
            pre = str(row.get(pre_c) or "").strip()
            post = str(row.get(post_c) or "").strip()
            if not pre or not post:
                report["skipped_blank_row"] += 1; continue
            if pre not in idx or post not in idx:
                report["skipped_unmapped_neuron"] += 1; continue
            raw_w = row.get(w_c) if w_c else None
            if raw_w in (None, ""):
                w = 1.0
            else:
                try:
                    w = float(raw_w)
                except (TypeError, ValueError):
                    report["skipped_bad_weight"] += 1; continue
                if not math.isfinite(w):
                    report["skipped_bad_weight"] += 1; continue
            if pre == post: report["self_loops"] += 1
            if w < 0: report["negative_weights"] += 1
            if w == 0: report["zero_weights"] += 1
            # --- sign / neurotransmitter semantics ---
            # Precedence: explicit sign column > transmitter column >
            # pre-neuron transmitter (Dale) > signed weight. When a sign is
            # known from semantics, magnitude is |weight| so a synapse count
            # can never silently flip an inhibitory edge excitatory.
            nt = str(row.get(nt_c) or "").strip().lower() if nt_c else ""
            explicit = parse_sign(row.get(sign_c)) if sign_c else None
            nt_sign, nt_kind = transmitter_sign(nt)
            pre_nt = neurons[idx[pre]].neurotransmitter
            pre_sign, pre_kind = transmitter_sign(pre_nt)
            if explicit is not None:
                sign, source = explicit, "explicit_column"
                if nt_sign is not None and nt_sign != explicit:
                    report["sign_conflicts"] += 1
            elif nt_sign is not None:
                sign, source = nt_sign, "transmitter_column"
            elif pre_sign is not None:
                sign, source, nt, nt_kind = (pre_sign,
                    "pre_neuron_transmitter", pre_nt, pre_kind)
            else:
                sign, source = (1 if w >= 0 else -1), "weight_sign"
                if nt_kind == "unknown" and pre_kind == "modulatory":
                    nt, nt_kind = pre_nt, "modulatory"
            if source != "weight_sign" and w < 0 and sign > 0:
                report["sign_conflicts"] += 1
            eff_w = sign * abs(w) if source != "weight_sign" else w
            kind = ("modulatory" if nt_kind == "modulatory" else
                    "excitatory" if sign > 0 else "inhibitory")
            if source == "weight_sign" and not nt:
                kind = "unknown" if w >= 0 else "inhibitory"
            report["sign_counts"][kind] += 1
            report["sign_source_counts"][source] += 1
            if nt:
                report["transmitter_counts"][nt] = \
                    report["transmitter_counts"].get(nt, 0) + 1
            w_sum += eff_w
            report["weight_min"] = eff_w if report["weight_min"] is None else min(report["weight_min"], eff_w)
            report["weight_max"] = eff_w if report["weight_max"] is None else max(report["weight_max"], eff_w)
            incoming[idx[post]].append((idx[pre], eff_w, sign, nt))
            report["edges_kept_raw"] += 1
    if report["edges_kept_raw"]:
        report["weight_mean"] = w_sum / report["edges_kept_raw"]
    indptr = [0]; indices = []; weights = []; signs = []; transmitters = []
    for lst in incoming:
        merged = {}
        for j, w, sign, nt in lst:
            if j in merged:
                report["duplicate_edges_merged"] += 1
                if merged[j][1] != sign: report["sign_conflicts"] += 1
                merged[j][0] += w
                if not merged[j][2] and nt: merged[j][2] = nt
            else:
                merged[j] = [w, sign, nt]
        items = sorted(merged.items())  # (pre, [weight, sign, nt])
        if normalize == "post" and items:
            denom = sum(abs(v[0]) for _, v in items) or 1.0
            items = [(j, [v[0] / denom, v[1], v[2]]) for j, v in items]
        elif normalize == "sqrt" and items:
            items = [(j, [math.copysign(math.sqrt(abs(v[0])), v[0]), v[1], v[2]])
                     for j, v in items]
        for j, (w, sign, nt) in items:
            indices.append(j); weights.append(w)
            # After merging, the summed signed weight is the truth.
            signs.append(1 if w >= 0 else -1); transmitters.append(nt)
        indptr.append(len(indices))
    report["edges_final"] = len(indices)
    conn = Connectome(neurons, indptr, indices, weights, source_label, report,
                      signs=signs, transmitters=transmitters)
    report.update(validate_connectome(conn))
    if strict and report["warnings"]:
        raise ValueError("connectome validation warnings (strict): "
                         + "; ".join(report["warnings"][:10]))
    return conn


def validate_connectome(conn: Connectome) -> dict:
    """Structural checks on a loaded graph: coverage, isolation, reachability.

    Reachability is plain BFS over directed edges from every sensory neuron;
    a motor neuron no sensory neuron can reach can never respond, which on
    real data usually means the sensory/motor classification is incomplete.
    """
    warnings = list(conn.load_report.get("warnings", [])) if conn.load_report else []
    roles = Counter(n.role for n in conn.neurons)
    if not roles.get("sensory"): warnings.append("no sensory neurons: nothing can be stimulated")
    if not roles.get("motor"): warnings.append("no motor neurons: no readout possible")
    present = {CHANNEL_PARENT.get(n.modality, n.modality)
               for n in conn.neurons if n.role == "sensory"}
    missing_mod = [m for m in MODALITIES if m not in present]
    if missing_mod and roles.get("sensory"):
        warnings.append("no sensory neurons for modalities: " + ", ".join(missing_mod))
    unnamed_motor = sum(1 for n in conn.neurons if n.role == "motor" and not n.action)
    if unnamed_motor:
        warnings.append(f"{unnamed_motor} motor neuron(s) have no action label")
    out = conn.outgoing()
    indeg = [conn.indptr[i + 1] - conn.indptr[i] for i in range(conn.n)]
    isolated = [conn.neurons[i].id for i in range(conn.n)
                if indeg[i] == 0 and not out[i]]
    if isolated:
        warnings.append(f"{len(isolated)} isolated neuron(s) with no edges")
    seen = set(i for i, n in enumerate(conn.neurons) if n.role == "sensory")
    queue = deque(seen)
    while queue:
        u = queue.popleft()
        for v, _w in out[u]:
            if v not in seen:
                seen.add(v); queue.append(v)
    unreachable_motor = [n.id for i, n in enumerate(conn.neurons)
                         if n.role == "motor" and i not in seen]
    if unreachable_motor:
        warnings.append(f"{len(unreachable_motor)} motor neuron(s) unreachable "
                        "from any sensory neuron")
    if conn.load_report.get("skipped_unmapped_neuron"):
        warnings.append(f"{conn.load_report['skipped_unmapped_neuron']} edge row(s) "
                        "skipped: neuron not in neuron file")
    if conn.load_report.get("skipped_bad_weight"):
        warnings.append(f"{conn.load_report['skipped_bad_weight']} edge row(s) "
                        "skipped: bad/non-finite weight")
    # Dale's law check (informational): a pre neuron emitting both signs.
    out_signs = {}
    for post in range(conn.n):
        for k in range(conn.indptr[post], conn.indptr[post + 1]):
            out_signs.setdefault(conn.indices[k], set()).add(conn.signs[k])
    mixed_sign_pre = sum(1 for v in out_signs.values() if len(v) > 1)
    return {
        "mixed_sign_pre_neurons": mixed_sign_pre,
        "isolated_neurons": len(isolated),
        "reachable_from_sensory": len(seen),
        "unreachable_motor_neurons": len(unreachable_motor),
        "missing_modalities": missing_mod,
        "warnings": warnings,
        "valid": not warnings,
    }


def motor_max_readout(conn: Connectome, final) -> dict:
    """Strongest (largest) motor neuron per action -- audit readout.

    Negative = inhibited, never floored to 0 (that would hide
    inhibitory readouts). This was the pre-Phase-2 steering readout;
    it is kept as ``motor_raw`` for audit because max-per-action lets
    one hot neuron in a 141-neuron flight pool outvote the whole
    2+2-neuron turn pool, which is how turn ended up noise-scale.
    """
    out = {}
    for n in conn.by_role("motor"):
        key = n.action or n.name or n.id
        value = float(final[conn.index[n.id]])
        out[key] = value if key not in out else max(out[key], value)
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def motor_population_readout(conn: Connectome, final) -> dict:
    """Population MEAN activation per motor action (Phase 2 decoder).

    Every neuron labelled with an action contributes equally, so a
    141-neuron flight pool and a 2-neuron turn pool are each one
    population signal instead of a max-statistic race. Means are
    small (most pool members sit near 0); the decoder's labelled
    interface gains, not hidden rescaling here, bring them to
    command scale. Negative means are kept, never floored.
    """
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for n in conn.by_role("motor"):
        key = n.action or n.name or n.id
        sums[key] = sums.get(key, 0.0) + float(final[conn.index[n.id]])
        counts[key] = counts.get(key, 0) + 1
    out = {k: sums[k] / counts[k] for k in sums}
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def motor_population_by_side(conn: Connectome, final) -> dict:
    """Population mean per ``action:side`` (audit of lateralisation).

    On the FlyWire extract this is where odor side actually shows up
    (flight-left vs flight-right means swap with odor side) even
    though the DNa turn pools do not lateralise -- see README
    sensitivity section. Neurons without a side report ``:unknown``.
    """
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for n in conn.by_role("motor"):
        key = f"{n.action or n.name or n.id}:{n.side or 'unknown'}"
        sums[key] = sums.get(key, 0.0) + float(final[conn.index[n.id]])
        counts[key] = counts.get(key, 0) + 1
    out = {k: sums[k] / counts[k] for k in sums}
    return dict(sorted(out.items()))


@dataclass
class SimResult:
    history: list[list[float]]  # activation per step
    final: list[float]
    mode: str = "rate"
    params: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)
    def motor_readout(self, conn: Connectome):
        """Max-per-action readout (audit; pre-Phase-2 steering signal)."""
        return motor_max_readout(conn, self.final)
    def motor_population_readout(self, conn: Connectome):
        """Population-mean-per-action readout (Phase 2 steering signal)."""
        return motor_population_readout(conn, self.final)
    def motor_population_by_side(self, conn: Connectome):
        return motor_population_by_side(conn, self.final)


def silenced_indices(conn: Connectome, silenced_ids) -> list[int]:
    """Validate a silence list -> sorted neuron indices.

    Unknown ids raise KeyError: silently ignoring a typo'd id would
    report a neuron silenced that is still firing (the DNp01
    ablation must never be a no-op in disguise).
    """
    out = []
    for nid in silenced_ids or ():
        nid = str(nid)
        if nid not in conn.index:
            raise KeyError(f"unknown silenced neuron {nid}")
        out.append(conn.index[nid])
    return sorted(set(out))


def simulate(conn: Connectome, sensory: dict[str, float], steps=12,
             decay=0.35, gain=1.6, clamp_input=True,
             excitatory_gain=1.0, inhibitory_gain=1.0,
             initial=None, silenced_ids=None) -> SimResult:
    """Discrete leaky propagation with separate E/I gains.

    a' = decay*a + (1-decay)*tanh(gain * (E/I-weighted W a) + input)
    where each edge contributes excitatory_gain*w*a_pre if w>=0 else
    inhibitory_gain*w*a_pre. decay is the leak/memory term: decay=0 is
    memoryless, decay->1 freezes. tanh bounds every activation to (-1,1),
    so signals cannot run away; diagnostics report how close to saturation
    (|a|>0.95) the network actually got, per the fidelity requirement.
    Sensory input is injected every step (sustained stimulus).

    ``silenced_ids`` zeroes those neurons' activation after every
    step (and in the carried ``initial``), so they neither fire nor
    drive downstream neurons -- a graph-level ablation, stronger
    than zeroing a readout pool after decoding. Labelled in
    ``params["silenced_ids"]``; unknown ids raise.

    ``initial`` carries the activation vector across calls (Phase 1
    persistent state): the live bridge passes the previous tick's
    ``sim.final`` so the network integrates instead of restarting from
    a=0 every tick. ``None`` (default) is the original stateless start.
    The vector is copied, never mutated, and must match ``conn.n``.
    """
    if steps < 1: raise ValueError("steps>=1")
    if not 0.0 <= decay < 1.0: raise ValueError("decay must be in [0,1)")
    if gain < 0 or excitatory_gain < 0 or inhibitory_gain < 0:
        raise ValueError("gains must be >= 0")
    inp = [0.0] * conn.n
    for nid, v in sensory.items():
        if nid not in conn.index: raise KeyError(f"unknown sensory neuron {nid}")
        inp[conn.index[nid]] = max(0.0, min(1.0, float(v))) if clamp_input else float(v)
    if initial is None:
        a = [0.0] * conn.n
    else:
        if len(initial) != conn.n:
            raise ValueError(
                f"initial activation length {len(initial)} != neurons {conn.n}")
        a = [float(v) for v in initial]
        if not all(math.isfinite(v) for v in a):
            raise ValueError("initial activation contains non-finite values")
    silenced = silenced_indices(conn, silenced_ids)
    for i in silenced:
        a[i] = 0.0
        inp[i] = 0.0
    hist = []
    sat_history = []
    for _ in range(steps):
        nxt = [0.0] * conn.n
        for i in range(conn.n):
            s = inp[i]
            for k in range(conn.indptr[i], conn.indptr[i + 1]):
                w = conn.weights[k]
                s += (excitatory_gain if w >= 0 else inhibitory_gain) \
                    * w * a[conn.indices[k]]
            nxt[i] = decay * a[i] + (1 - decay) * math.tanh(gain * s)
        for i in silenced:
            nxt[i] = 0.0
        a = nxt; hist.append(list(a))
        sat_history.append(
            sum(1 for v in a if abs(v) > 0.95) / conn.n if conn.n else 0.0)
    diagnostics = {
        "max_abs_activation": max((abs(v) for v in a), default=0.0),
        "mean_abs_activation": (sum(abs(v) for v in a) / conn.n) if conn.n else 0.0,
        "saturated_fraction_final": sat_history[-1] if sat_history else 0.0,
        "saturated_fraction_history": sat_history,
        "bounded": all(-1.0 <= v <= 1.0 for v in a),
    }
    params = {"steps": steps, "decay": decay, "gain": gain,
              "excitatory_gain": excitatory_gain,
              "inhibitory_gain": inhibitory_gain,
              "persistent_initial": initial is not None,
              "silenced_ids": [conn.neurons[i].id for i in silenced]}
    return SimResult(hist, a, params=params, diagnostics=diagnostics)


def sensory_from_modalities(conn: Connectome, modalities: dict[str, float]) -> dict[str, float]:
    """Legacy modality broadcast. A legacy modality also drives its
    bilateral child channels (vision -> vision_left/center/right/looming,
    olfaction -> odor_left/right) so old scenario code keeps working on
    channel-labelled graphs. Channel keys in ``modalities`` are honoured
    directly and win over the parent broadcast for that channel."""
    out = {}
    for n in conn.by_role("sensory"):
        if n.modality in modalities:
            v = modalities[n.modality]
        elif CHANNEL_PARENT.get(n.modality) in modalities:
            v = modalities[CHANNEL_PARENT[n.modality]]
        else:
            continue
        out[n.id] = max(0.0, min(1.0, float(v)))
    return out


def sensory_from_channels(conn: Connectome, channels: dict[str, float]) -> dict[str, float]:
    """Map bilateral channels onto distinct sensory populations.

    Exact channel-labelled neurons win. On a legacy graph with only
    modality-labelled sensory neurons, the vision population is split
    into left/centre/right thirds (looming drives all of it) and the
    olfaction population into left/right halves -- a stated fallback,
    reported by ``channel_coverage`` so it is never silent.
    """
    out: dict[str, float] = {}
    sensory = conn.by_role("sensory")
    by_mod: dict[str, list] = {}
    for n in sensory:
        by_mod.setdefault(n.modality, []).append(n)
    def put(neurons, v):
        for n in neurons:
            out[n.id] = max(out.get(n.id, 0.0), max(0.0, min(1.0, float(v))))
    for ch, v in channels.items():
        if ch in by_mod:
            put(by_mod[ch], v)
        elif ch == "vision_center" and (by_mod.get("vision_left")
                                        or by_mod.get("vision_right")):
            # No dedicated centre population (e.g. FlyWire LC4 is
            # left/right only): centre stimulus drives both sides.
            put(by_mod.get("vision_left", []) + by_mod.get("vision_right", []), v)
        elif ch in CHANNEL_PARENT:
            parent = by_mod.get(CHANNEL_PARENT[ch], [])
            if not parent:
                continue
            if ch == "looming":
                put(parent, v)
            elif ch.startswith("vision_"):
                third = max(1, len(parent) // 3)
                part = {"vision_left": parent[:third],
                        "vision_center": parent[third:2 * third] or parent,
                        "vision_right": parent[2 * third:] or parent}[ch]
                put(part, v)
            else:  # odor_left / odor_right
                half = max(1, len(parent) // 2)
                put(parent[:half] if ch == "odor_left" else parent[half:] or parent, v)
        elif ch in MODALITIES:
            put(by_mod.get(ch, []), v)
    return out


def channel_coverage(conn: Connectome) -> dict:
    """Which bilateral channels have dedicated neurons vs legacy fallback."""
    mods = {n.modality for n in conn.by_role("sensory")}
    def cov(ch):
        if ch in mods:
            return "dedicated"
        if ch == "vision_center" and ("vision_left" in mods
                                      or "vision_right" in mods):
            return "left_right_fallback"
        return "legacy_split" if CHANNEL_PARENT[ch] in mods else "missing"
    return {ch: cov(ch) for ch in CHANNELS}
