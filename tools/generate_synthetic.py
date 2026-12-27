"""Deterministic generator for the bundled SYNTHETIC sample graph.

Honesty: this is a hand-designed toy circuit, NOT FlyWire data and not
measured biology. It exists so the pipeline (bilateral channels, E/I
competition, decoder, server, UI) can be exercised end to end before a
real FlyWire subcircuit is extracted with tools/extract_flywire.py.

Design (Dale-consistent: sign is a property of the presynaptic neuron):
- Sensory neurons are cholinergic (excitatory) and labelled with
  bilateral channels: vision_left/center/right, looming, odor_left/right
  plus legacy gustatory/mechanosensory/thermosensory/hygrosensory.
- Interneurons are grouped by pathway; ~1/3 are GABAergic inhibitory
  interneurons whose job is opponent competition (e.g. the vision_left
  pathway excites turn_right motor neurons and, via GABA interneurons,
  inhibits turn_left; looming excites escape/flight and inhibits stop).
- Motor neurons: walk, turn_left, turn_right, groom, proboscis_extend,
  escape_jump, flight, stop (3 each).

Run: python3 tools/generate_synthetic.py  (rewrites data/ deterministically)
"""
from __future__ import annotations
import csv, json, random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
rng = random.Random(20261227)

SENSORY = [  # (channel, count)
    ("vision_left", 3), ("vision_center", 3), ("vision_right", 3),
    ("looming", 3), ("odor_left", 3), ("odor_right", 3),
    ("gustatory", 2), ("mechanosensory", 2),
    ("thermosensory", 1), ("hygrosensory", 1),
]
# pathway -> (excitatory interneurons, inhibitory interneurons,
#             motor actions excited, motor actions inhibited)
PATHWAYS = {
    "vision_left":  (4, 2, ["turn_right"], ["turn_left"]),
    "vision_right": (4, 2, ["turn_left"], ["turn_right"]),
    "vision_center": (3, 1, ["flight"], ["stop"]),
    "looming":      (5, 2, ["escape_jump", "flight"], ["stop", "walk", "groom"]),
    "odor_left":    (4, 2, ["turn_left", "walk"], ["turn_right"]),
    "odor_right":   (4, 2, ["turn_right", "walk"], ["turn_left"]),
    "gustatory":    (3, 1, ["proboscis_extend", "walk"], ["flight", "escape_jump"]),
    "mechanosensory": (3, 1, ["flight", "walk"], ["groom"]),
    "thermosensory": (2, 1, ["flight"], ["stop"]),
    "hygrosensory": (2, 1, ["walk"], ["groom"]),
}
MOTOR_ACTIONS = ["walk", "turn_left", "turn_right", "groom",
                 "proboscis_extend", "escape_jump", "flight", "stop"]


def build():
    neurons, edges = [], []  # edges: (pre, post, weight, transmitter)
    sensory_ids = {}
    for channel, count in SENSORY:
        sensory_ids[channel] = []
        for i in range(count):
            nid = f"S_{channel}_{i}"
            sensory_ids[channel].append(nid)
            neurons.append({"id": nid, "name": f"{channel} sensory {i}",
                            "role": "sensory", "modality": channel,
                            "neurotransmitter": "acetylcholine"})
    motor_ids = {}
    for action in MOTOR_ACTIONS:
        motor_ids[action] = []
        for i in range(3):
            nid = f"M_{action}_{i}"
            motor_ids[action].append(nid)
            neurons.append({"id": nid, "name": f"{action} motor {i}",
                            "role": "motor", "action": action,
                            "neurotransmitter": "glutamate"})
    inter = {}  # pathway -> {"exc": [...], "inh": [...]}
    idx = 0
    for pathway, (n_exc, n_inh, _e, _i) in PATHWAYS.items():
        inter[pathway] = {"exc": [], "inh": []}
        for kind, count, nt in (("exc", n_exc, "acetylcholine"),
                                ("inh", n_inh, "gaba")):
            for _ in range(count):
                nid = f"I_{pathway}_{kind}_{idx}"
                idx += 1
                inter[pathway][kind].append(nid)
                neurons.append({"id": nid, "name": f"{pathway} {kind} interneuron",
                                "role": "interneuron", "neurotransmitter": nt})
    # fill to 60 interneurons with recurrent relay neurons (mixed E/I)
    relay = []
    while sum(len(v["exc"]) + len(v["inh"]) for v in inter.values()) + len(relay) < 60:
        nt = "gaba" if len(relay) % 3 == 2 else "acetylcholine"
        nid = f"I_relay_{len(relay)}"
        relay.append((nid, nt))
        neurons.append({"id": nid, "name": "relay interneuron",
                        "role": "interneuron", "neurotransmitter": nt})

    def add(pre, post, w, nt):
        if pre != post:
            edges.append((pre, post, w, nt))

    for pathway, (_ne, _ni, excite, inhibit) in PATHWAYS.items():
        exc, inh = inter[pathway]["exc"], inter[pathway]["inh"]
        # sensory -> pathway interneurons (strong, cholinergic)
        for s in sensory_ids[pathway]:
            for t in exc + inh:
                add(s, t, rng.randint(6, 12), "acetylcholine")
        # excitatory interneurons -> excited motor actions + relay
        for t in exc:
            for action in excite:
                for m in motor_ids[action]:
                    add(t, m, rng.randint(7, 12), "acetylcholine")
            for r, _nt in rng.sample(relay, k=min(3, len(relay))):
                add(t, r, rng.randint(2, 5), "acetylcholine")
            # recurrent excitation within pathway (bounded by tanh/leak)
            for t2 in exc:
                if rng.random() < 0.4:
                    add(t, t2, rng.randint(1, 3), "acetylcholine")
        # inhibitory interneurons -> inhibited motor actions (competition)
        # and onto the opponent pathway's excitatory interneurons.
        for t in inh:
            for action in inhibit:
                for m in motor_ids[action]:
                    add(t, m, rng.randint(8, 13), "gaba")
        # sensory also weakly drives relay (background integration)
        for s in sensory_ids[pathway]:
            for r, _nt in rng.sample(relay, k=min(2, len(relay))):
                add(s, r, rng.randint(1, 4), "acetylcholine")
    # opponent cross-inhibition between lateralised pathways
    for a, b in (("vision_left", "vision_right"), ("odor_left", "odor_right")):
        for t in inter[a]["inh"]:
            for t2 in inter[b]["exc"]:
                add(t, t2, rng.randint(5, 9), "gaba")
        for t in inter[b]["inh"]:
            for t2 in inter[a]["exc"]:
                add(t, t2, rng.randint(5, 9), "gaba")
    # relay -> motor (weak, mixed sign by transmitter) + relay recurrent
    for r, nt in relay:
        for action in rng.sample(MOTOR_ACTIONS, k=3):
            for m in motor_ids[action]:
                add(r, m, rng.randint(1, 4), nt)
        for r2, _nt2 in rng.sample(relay, k=min(4, len(relay))):
            add(r, r2, rng.randint(1, 3), nt)
    # motor -> relay feedback (weak, glutamatergic = inhibitory here)
    for action, ids in motor_ids.items():
        for m in ids:
            for r, _nt in rng.sample(relay, k=min(2, len(relay))):
                add(m, r, rng.randint(1, 2), "glutamate")
    return neurons, edges


def main():
    neurons, edges = build()
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    (data / "neurons.json").write_text(json.dumps({
        "_warning": "SYNTHETIC SAMPLE - NOT FlyWire data. Hand-designed "
                    "toy circuit with bilateral channels and E/I competition; "
                    "see tools/generate_synthetic.py.",
        "neurons": neurons}, indent=1), encoding="utf-8")
    with open(data / "connections.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pre", "post", "weight", "neurotransmitter"])
        for pre, post, weight, nt in edges:
            w.writerow([pre, post, weight, nt])
    print(f"neurons={len(neurons)} edges={len(edges)}")


if __name__ == "__main__":
    main()
