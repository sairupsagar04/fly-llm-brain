# Data license & attribution

## Licence split (read this first)

This repo is **not** under one licence. Code and data are split:

| Part | Licence | Where |
|---|---|---|
| Source code (`flybrain/`, `frontend/`, `tools/`, `tests/`) and docs | MIT — Copyright (c) 2026 Kunuku Sai Rup Sagar. **Assumption stated 2026-12-31:** this is Arc's project and MIT is the intended code licence; if Arc wants a different code licence, replace `LICENSE` and this row together. | [`LICENSE`](LICENSE) |
| MaleCNS v1.0 extract (`data-malecns/`, the default brain) | **CC BY 4.0** — attribution required, commercial use permitted under the licence terms | below |
| FlyWire FAFB v783 extract (`data-flywire/`, selectable) | **CC BY-NC 4.0** — attribution required, **non-commercial use only** | below |
| Synthetic sample (`data/`, 108 neurons) | No external licence applies; hand-designed toy circuit, covered by the MIT code licence above | below |

Practical consequence: the MIT code licence does **not** grant
commercial rights over the FlyWire extract. Anyone redistributing
this repo commercially must drop `data-flywire/` (or get FlyWire's
permission) and keep the MaleCNS CC BY 4.0 attribution. The MIT
licence also does not cover the upstream datasets themselves — only
the code and documentation written for this project.

Per-directory notices: [`data-malecns/NOTICE.md`](data-malecns/NOTICE.md) (CC BY 4.0) and [`data-flywire/NOTICE.md`](data-flywire/NOTICE.md) (CC BY-NC 4.0) travel with the extracts if they are copied alone.

## FlyWire FAFB v783 subcircuit (`data-flywire/`)

`data-flywire/connections.csv`, `data-flywire/neurons.json` and
`data-flywire/provenance.json` are derived from the FlyWire public
release:

- **Connectivity:** Zenodo record 10676866
  (DOI 10.5281/zenodo.10676866), file
  `proofread_connections_783.feather`
  (md5 `f48f972d262323a102aed49af1396b8a`, verified on download
  2026-12-27). 16,847,997 pair×neuropil rows.
- **Annotations:** `flyconnectome/flywire_annotations`,
  `supplemental_files/Supplemental_file1_neuron_annotations.tsv`
  (139,248 annotated neurons; cell type, side, super-class, predicted
  neurotransmitter).
- **Extract:** 1,447 neurons / 23,324 edges (≥5 synapses), selected
  deterministically by `tools/extract_flywire.py` — see
  `data-flywire/provenance.json` for the exact selection, counts and
  input checksums. The full 852 MB source file is **not** in this repo.

**License: CC BY-NC 4.0** (Creative Commons Attribution-NonCommercial
4.0 International), per FlyWire public-release guidelines.
Attribution required; **non-commercial use only**. If you redistribute
this extract or build on it, keep this notice and cite:

- Dorkenwald et al., *Nature* 2024 — FlyWire whole-brain connectome.
- Schlegel et al., *Nature* 2024 — systematic cell-type annotations.
- Eckstein, Bates et al., *Cell* 2024 — neurotransmitter predictions.

Honesty notes: cell types, sides and synapse counts are real FlyWire
data. Neurotransmitter labels are argmax **predictions**. Sensory
channel / motor action labels (e.g. DNp* → "flight") are a documented
simulator-interface heuristic in the extractor, not measured function
for every neuron. The rate/LIF dynamics are an abstraction; readouts
are not biological measurements.

## MaleCNS v1.0 subcircuit (`data-malecns/`, default since 2026-12-30)

`data-malecns/connections.csv.gz.b64`, `neurons.json` and
`provenance.json` are derived from MaleCNS v1.0 (adult **male**
Drosophila central nervous system; Janelia FlyEM, Google Research,
University of Cambridge, MRC LMB), public GCS bucket
`flyem-male-cns/v1.0/connectome-data/flat-connectome/`:

- **Weights:** `connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather`
  (508,025,642 bytes, md5 `6601d4ad0afa99fd03eb087965ef2423`,
  verified against GCS ETag/x-goog-hash 2026-12-30).
- **Annotations:** `body-annotations-male-cns-v1.0-minconf-0.5.feather`
  (md5 `50a7718770c57220f160ba4f431ab89e`).
- **Neurotransmitters:** `body-neurotransmitters-male-cns-v1.0.feather`
  (md5 `3d842b12fe5c49eefade528d7dd24a1f`) -- consensus
  **predictions**, not measurements.
- **Extract:** 7,998 neurons / 327,173 edges (>=5 synapses) by
  `tools/extract_malecns.py`; see `data-malecns/provenance.json`.
  Raw feathers are **not** in this repo. Foma is absent from MaleCNS
  v1.0 type annotations and was not invented. Per-neuron dimorphism
  annotation is preserved when present; this is male CNS data, do
  not mix silently with female FlyWire FAFB.

**License: CC BY 4.0** (Creative Commons Attribution 4.0
International). Attribution required; commercial use permitted under
the licence terms. Cite Berg et al., *Cell* 2026 (MaleCNS v1.0) and
male-cns.janelia.org.

Honesty notes: sensory/motor action labels are a documented
simulator-interface heuristic; dynamics are an abstraction;
escape readout uses a measured MaleCNS cruise-baseline calibration
(interface calibration, not biology; decoder.MALECNS_ESCAPE_CALIBRATION,
re-derive via tools/measure_escape_baseline.py). Sensitivity parity
passed 2026-12-30; see docs/UPGRADE_PLAN.md Phase 6.

## Synthetic sample (`data/`)

Hand-designed toy circuit generated by `tools/generate_synthetic.py`
(108 neurons). Not FlyWire data; kept as a labelled fallback and for
benchmarks. No external license applies.
