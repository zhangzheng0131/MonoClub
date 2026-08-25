# MonoClub minimal reproducibility package

This small package accompanies **“MonoClub: Pose-Guided Joint Localisation of Golf Clubhead and Shaft in Monocular Swing Video.”** It provides a rights-safe, dependency-light implementation of the paper's central *inference* idea:

1. represent a club as a joint grip--shaft--clubhead candidate;
2. score candidate-aligned shaft support, endpoint evidence, and a body-scaled length prior; and
3. select temporally coherent candidates with dynamic programming.

## Quick start

```bash
python -m pip install -r requirements.txt
python scripts/generate_demo_data.py
python scripts/run_demo.py
python scripts/evaluate_demo.py
```

Expected output:

```text
Wrote 8 predictions to outputs/predictions.json
{
  "frames": 8,
  "MHE_px": 0.0,
  "PCK@10": 1.0
}
```

`outputs/overlays/` contains visualisations: yellow is the supplied grip anchor, cyan is the selected shaft, and red is the selected clubhead.

## Contents

- `src/monoclub_minimal.py` — minimal joint candidate scoring and temporal Viterbi inference.
- `scripts/generate_demo_data.py` — creates the bundled CC0 synthetic sequence and annotations.
- `scripts/run_demo.py` and `scripts/evaluate_demo.py` — inference and evaluation entry points.
- `data/demo/` — eight synthetic frames with grip anchors, candidate endpoints, and ground truth.
- `docs/REPRODUCIBILITY_SCOPE.md` — exact correspondence and boundaries relative to the manuscript.
- `docs/DATA_CODE_AVAILABILITY.md` — journal-ready availability wording and release checklist.

## Important scope

This is a **minimal inference demonstration**, not the full experimental release. It deliberately excludes third-party/in-house source videos, manual annotations, training intermediates, heavy checkpoints, and the learned pose/segmentation networks. Therefore, the included synthetic example verifies the data format and inference logic only; it must not be used to reproduce or substantiate the manuscript's reported metrics. See `docs/REPRODUCIBILITY_SCOPE.md` before public release.

Before depositing this package publicly, select a licence in `LICENSE_PENDING.md`, complete the data-rights checklist, and replace the manuscript's “available upon reasonable request” statement with a permanent repository DOI/URL if applicable.
