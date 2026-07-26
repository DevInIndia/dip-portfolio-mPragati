# Project 10 — Fingerprint Enhancement

Stage IV, Feature Extraction.

Raw fingerprint scans are rarely clean: ridges break, smudges bridge neighbouring
lines, and contrast varies across the print. This notebook implements the classical
enhancement pipeline of Hong, Wan and Jain (1998) to recover a continuous ridge
structure suitable for minutiae extraction.

## Pipeline

| Step | Purpose |
|---|---|
| CLAHE | Raise local ridge and valley contrast without amplifying background noise |
| Segmentation | Isolate the print from the background using block variance |
| Normalisation | Fix a common mean and variance so later stages behave predictably |
| Orientation estimation | Compute local ridge flow direction across the print |
| Ridge frequency estimation | Measure local ridge spacing by ridge projection |
| Gabor filtering | Enhance ridges with filters tuned to the local orientation and frequency |
| Binarisation | Reduce the Gabor response to a two-level ridge map |
| Morphological cleaning | Remove specks and repair short breaks |
| Thinning | Reduce ridges to single-pixel width, the form minutiae detectors expect |

The orientation and frequency stages are what make the enhancement adaptive: the
Gabor filter is retuned per block, so a filter that suits a tightly curved core also
suits the flatter periphery.

## Running it

```bash
pip install numpy opencv-python scikit-image matplotlib
jupyter lab fingerprint-enhancement.ipynb
```

The sample print `fingerprint.jpg` sits alongside the notebook, so it runs top to
bottom without any setup. `IMAGE_PATH` in the load cell accepts any other grayscale
fingerprint image.

## Notes

Every tunable value is collected in a single parameters cell, so changing one number
and rerunning isolates its effect.

Two settings matter more than the rest. `ORIENT_BLKSIG` controls how much the
orientation field is smoothed — too little and the field is noisy, too much and
genuine curvature near the core is flattened. The `MIN_WAVELENGTH` and
`MAX_WAVELENGTH` bounds constrain the ridge frequency search, and should match the
resolution of the scan being processed.

Prints stored with inverted polarity (white ridges on a dark background) produce a
negated binary map; the binarisation cell documents the one-character fix.

The closing section assesses the skeleton against the four criteria that decide
whether it is usable downstream: ridge continuity, ridge separation, spurious
structure, and mask coverage.
