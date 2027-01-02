# Odor lateralisation deep dive — pre-registered protocol

Written 2027-01-02 **before** running the candidate readout sweep.
Results are appended below after the run; the protocol above the
results line must not be edited to fit them.

## Question

The shipped pure-connectome turn readout does not lateralise odor
(pure odor ~0/100, null p≈0.43–0.54; docs/null-models.md). Do any
annotation-defined olfactory pathway pools in the MaleCNS extract
(ORN → ALPN/ALLN → LH/MBON → descending) carry a lateralised signal
that a *pre-registered* readout could use, or is odor steering
still interface-carried?

## Candidate readouts (fixed in advance, no sign flipping)

For each pool P, score = mean activation of right-side members −
mean of left-side members, cruise-baseline-subtracted per trial.
Positive score is read as "turn right". Candidates:

1. `orn` — sensory neurons labelled odor_left/right (input control;
   must lateralise trivially, never adoptable as a readout).
2. `alpn` — cell_class ALPN (antennal-lobe projection neurons).
3. `alln` — cell_class ALLN (antennal-lobe local neurons).
4. `alpn_alln` — ALPN+ALLN combined.
5. `lh` — name prefix LH (lateral horn).
6. `mbon` — cell_class MBON (mushroom-body output; only 4 in extract).
7. `lh_mbon` — LH+MBON combined.
8. `dna01`, `dna02` — descending turn types by name.
9. `composite` — shipped evoked composite turn_connectome (control).

No other pools, no per-candidate sign flips, no gain tuning:
sign correctness is scale-free, so gains cannot rescue a candidate.

## Metric and trial design

- Conditions per trial: cruise {vision_center 0.255}, odor_left,
  odor_right (peak sampled per seed, see below), same warm state.
- Dynamics identical to shuffle bench: 32-step cruise warm-up,
  40 ticks × 4 rate steps, mean of last 10 ticks, inhibitory
  gain 0.6, excitatory 1.0, decay 0.35, gain 1.6.
- Trial variation (modelled, paired across conditions): Gaussian
  sd 0.01 on warm activation; odor peak uniform 0.7–1.0.
- **Train seeds 0–49** select at most one candidate (highest
  paired sign-correct rate; ties broken by larger mean
  lateralisation index). **Held-out seeds 1000–1099** evaluate the
  selected candidate and every candidate for the record.
- Paired sign-correct: odor_right score > 0 AND odor_left
  score < 0 in the same seed. Lateralisation index per seed:
  (score_right − score_left) / 2.

## Adoption gate (all required)

1. Held-out paired sign-correct rate > 80% (≥81/100).
2. Dale-preserving sign-preserving-degree null (N=100, seeds
   2000–2099, deterministic peak 1.0): empirical one-sided
   p < 0.05 for the candidate's lateralisation index.
3. Candidate is not the ORN input control.

If the gate fails, the negative result is reported, the decoder
is unchanged, and odor steering stays labelled interface-carried.

## Caveats fixed in advance

- Extract is 7,998 of ~165k neurons; KC (Kenyon cells) are absent
  and MBON is 4 neurons, so the mushroom-body route is mostly
  missing by construction. ALPN/ALLN/LH pools are present.
- Channel injection drives all ORN types on one side equally —
  a modelled interface mapping, not odorant-specific tuning.
- Rate dynamics are abstract; a positive result would be a
  readout candidate for this simulator, not biological proof.

<!-- RESULTS BELOW THIS LINE (appended after the run) -->

## Results (run 2027-01-02, `tools/odor_lateralisation.py`)

Full JSON: `docs/odor-audit-results.json`. Pool sizes: ORN
209L/212R, ALPN 169L/190R, ALLN 109L/118R, LH 15L/13R, MBON
2L/2R, DNa01/DNa02 1L/1R each.

| candidate | train paired | held-out paired | held-out mean lateralisation | mean score odor-L | mean score odor-R |
|---|---|---|---|---|---|
| orn (control) | 50/50 | 100/100 | +0.859 | −0.855 | +0.863 |
| **alpn (selected)** | **50/50** | **100/100** | **+0.084** | **−0.153** | **+0.015** |
| alln | 50/50 | 100/100 | +0.064 | −0.121 | +0.008 |
| alpn_alln | 50/50 | 100/100 | +0.077 | −0.142 | +0.012 |
| lh | 0/50 | 0/100 | +0.028 | −0.083 | −0.028 |
| mbon | 1/50 | 0/100 | +0.007 | +0.001 | +0.015 |
| lh_mbon | 0/50 | 0/100 | 0.000* | −0.075 | −0.025 |
| dna01 | 49/50 | 100/100 | +0.0003 | −0.0003 | +0.0003 |
| dna02 | 0/50 | 0/100 | +0.00003 | −0.0033 | −0.0033 |
| composite (shipped) | 0/50 | 0/100 | +0.002 | −0.025 | −0.020 |

\*lh_mbon mean lateralisation +0.0249; sign never correct because
both scores stay left-signed.

Null for selected ALPN (sign-preserving-degree, Dale-preserving,
N=100): real lateralisation +0.0877 (deterministic peak 1.0),
null mean −0.00014, sd 0.0035, z=+24.9, empirical p=0.0099.
**The pre-registered gate passed**: held-out 100/100 > 80%,
p < 0.05, not the ORN control. The antennal-lobe pools (ALPN,
ALLN) genuinely lateralise one-sided odor in this extract, and
DNa01 carries a tiny correctly-signed signal (+0.0003) that the
shipped composite dilutes away. LH/MBON do not lateralise sign.

### Validity check that blocks steering adoption

The gate used one-sided channel stimuli (odor on one antenna,
zero on the other). Real sensing is bilateral. Post-hoc validity
sweep (same dynamics, deterministic; NOT part of the gate):
ALPN right−left score stays left-signed for every bilateral
gradient tested — 0.8/0.8: −0.059; 0.6/0.8: −0.053; 0.4/0.8:
−0.040; 0.2/0.8: −0.019; 0.45/0.50: −0.061. Magnitude is also
asymmetric one-sided (−0.153 left vs +0.015 right): contralateral
ALPN activation is high on both sides (odor-right: L 0.424 vs
R 0.441) and the left pool wins whenever both antennae are
driven. A steering readout built on this score would turn left
toward almost any real food plume.

**Decision:** ALPN is adopted as a *measured causality-trace pool*
(ALPN L/R shown live), not as a steering readout. Decoder
unchanged; odor approach sign remains labelled interface-carried.
Next validity gate for any future odor readout: bilateral
gradient sign correctness (both antennae driven, small side
difference) on held-out seeds, plus magnitude symmetry bounds.
The pre-registered protocol's one-sided design is recorded here
as its flaw — the gate passing does not override the bilateral
failure.
