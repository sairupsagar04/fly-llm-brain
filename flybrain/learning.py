"""Odor->food associative learning (modelled plasticity).

Real Drosophila learn odor-reward associations via mushroom-body /
dopaminergic circuits. This extract has no labelled mushroom-body
learning circuit and the rate/spiking dynamics have no synaptic
plasticity, so nothing here is connectome learning. What is
implemented is an explicit, labelled Rescorla-Wagner associative
weight per odor cue:

    w <- w + alpha * (lambda - w)   on rewarded (sugar) trials
    w <- w + alpha * (0 - w)        on unrewarded/extinction trials

with alpha=0.25, lambda=1. The learned weight is reported in every
payload and adds a bounded, labelled interface bias to odor
approach (decoder ``learned_odor_bias`` channel): a cue repeatedly
paired with sugar makes the fly turn toward that odor more strongly,
and extinction decays it. Trial history (cue, reward, weight before/
after) is kept for the learning-curve plot. This is modelled
plasticity, NOT biology and NOT connectome output -- the honesty
panel says so wherever the curve is shown.
"""
from __future__ import annotations

ALPHA = 0.25
LAMBDA = 1.0
# Max interface turn bias at w=1 (bounded, labelled). Applied in
# decode_calibrated as learned_odor_bias * odor side difference
# sign, gated like the odor interface term.
LEARNED_BIAS_MAX = 0.18
CUES = ("odor_a", "odor_b")


class AssociativeMemory:
    """Two-cue Rescorla-Wagner memory with auditable trial history."""

    def __init__(self, alpha=ALPHA, lam=LAMBDA):
        self.alpha = float(alpha)
        self.lam = float(lam)
        self.weights = {c: 0.0 for c in CUES}
        self.history: list[dict] = []

    def reset(self):
        self.weights = {c: 0.0 for c in CUES}
        self.history = []

    def trial(self, cue: str, rewarded: bool) -> dict:
        if cue not in self.weights:
            raise ValueError(f"unknown cue {cue!r}; valid {CUES}")
        before = self.weights[cue]
        target = self.lam if rewarded else 0.0
        after = before + self.alpha * (target - before)
        self.weights[cue] = after
        row = {
            "trial": len(self.history) + 1,
            "cue": cue,
            "rewarded": bool(rewarded),
            "weight_before": round(before, 4),
            "weight_after": round(after, 4),
            "weights": {k: round(v, 4) for k, v in self.weights.items()},
        }
        self.history.append(row)
        return row

    def run_conditioning(self, trials: int = 20,
                         extinction: int = 6) -> dict:
        """Paired vs unpaired cues, then extinction of the paired cue.

        Deterministic protocol (no RNG): odor_a rewarded every trial,
        odor_b presented unrewarded, alternating; then odor_a
        extinction trials. Returns the full curve for plotting.
        """
        self.reset()
        for _ in range(max(0, int(trials))):
            self.trial("odor_a", True)
            self.trial("odor_b", False)
        for _ in range(max(0, int(extinction))):
            self.trial("odor_a", False)
        return self.payload()

    def bias(self, cue: str = "odor_a") -> float:
        """Bounded interface turn bias from the learned weight."""
        return LEARNED_BIAS_MAX * self.weights.get(cue, 0.0)

    def payload(self) -> dict:
        return {
            "kind": "modelled_rescorla_wagner_plasticity_not_biology",
            "alpha": self.alpha,
            "lambda": self.lam,
            "weights": {k: round(v, 4) for k, v in self.weights.items()},
            "learned_odor_bias": round(self.bias(), 4),
            "bias_max": LEARNED_BIAS_MAX,
            "history": list(self.history),
            "honesty": "Associative weight is a labelled "
                       "Rescorla-Wagner model, not mushroom-body "
                       "plasticity and not connectome output. It "
                       "adds a bounded interface bias to odor "
                       "approach; extinction decays it.",
        }


def learning_info() -> dict:
    return {
        "kind": "modelled_rescorla_wagner_plasticity_not_biology",
        "alpha": ALPHA,
        "lambda": LAMBDA,
        "bias_max": LEARNED_BIAS_MAX,
        "cues": list(CUES),
        "note": "No mushroom-body learning circuit is labelled in "
                "the extract and sim dynamics have no plasticity; "
                "learning is an explicit associative-weight model "
                "with auditable trial history, not biology.",
    }
