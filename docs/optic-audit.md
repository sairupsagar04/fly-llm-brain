# Optic-column vision audit (2027-01-02)

Question: can the shipped MaleCNS extract support real
optic-column vision (retinotopy: photoreceptor → lamina →
medulla column → lobula/LC), instead of injecting vision
channels directly into LC4/LPLC2 pools?

## What the extract actually contains

Annotation census of `data-malecns/neurons.json` (7,998 neurons):

| group | count | L/R |
|---|---|---|
| super_class `visual_projection` | 2,286 | 1,071 / 1,215 |
| super_class `ol_intrinsic` | 950 | 424 / 526 |
| super_class `visual_centrifugal` | 146 | 72 / 74 |
| LC* types | 893 | 409 / 484 |
| LPLC* (LPLC1/2/4) | 412 | 206 / 206 |
| Tm* (medulla transmedullary) | 380 | 168 / 212 |
| Me*/Lo* types | 258 / 193 | — |
| T4 / T5 (motion) | 9 / 11 | 2/7, 3/8 |
| **R1–R8 photoreceptors** | **0** | — |
| **L1–L5 lamina** | **0** | — |
| **Mi* medulla intrinsic** | **0** | — |

Sensory-labelled vision neurons are exactly LPLC2 (185,
looming) + LC4 (126, vision L/R). There is no column/coordinate
annotation per neuron in the extract (`super_class`/`cell_class`
only; pack v2 now preserves both). The optic-column type
assignments spreadsheet is pinned in provenance
(`data-malecns/provenance.json`) but was reference-only at
extraction; no single column was faked.

## Measured consequence

Same protocol as the odor audit (32-step warm-up, 40×4 rate
steps, last-10 mean). Pool means:

| condition | LC4 L | LC4 R | LPLC2 | ol_intrinsic L/R | Tm L/R |
|---|---|---|---|---|---|
| cruise | 0.481 | 0.450 | −0.016 | 0.001 / 0.001 | −0.003 / −0.001 |
| vision_left=1 | 0.951 | 0.441 | −0.026 | 0.002 / 0.002 | −0.006 / 0.000 |
| vision_right=1 | 0.470 | 0.944 | −0.019 | 0.001 / 0.002 | −0.002 / −0.003 |
| looming=1 | 0.494 | 0.467 | 0.980 | −0.001 / 0.004 | −0.005 / 0.005 |

The optic-lobe intrinsic/Tm pools barely move: channel injection
drives LC4/LPLC2 directly, downstream of the optic lobe, so
upstream columns receive only weak recurrent feedback. Vision in
the shipped sim is therefore *pool injection*, not retinotopic
processing — labelled as such; the LC4/LPLC2 lateralisation and
looming escape are real graph responses to that injection.

## What real optic-column vision would require

1. Re-extract from the raw MaleCNS feather (outside repo,
   md5-pinned) including R1–R8/L1–L5/Mi/Tm/T4/T5 with the
   optic-column assignments joined per neuron, keeping whole
   columns (not type caps) for a bounded patch of columns.
2. A retinotopic input mapping (ray directions → column
   coordinates) — modelled interface geometry, labelled.
3. Re-run parity/calibration: extract size, tick budget
   (worker + Python), cruise baselines and nulls all change.

That is a re-extract phase, not a readout tweak; faking columns
from type names alone would be dishonest. This phase ships the
audit + live `ol_intrinsic`/`Tm` causality pools so the bypass
is visible in the trace, and keeps vision labelling honest.
