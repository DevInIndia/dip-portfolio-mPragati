# Project 12 — Panorama Stitching

Stage IV, Feature Extraction.

Combining two overlapping photographs into a single wider view. This is the first
project that assembles earlier pieces into a complete system: feature detection and
matching from Project 11 estimate the geometry, and the rest of the notebook deals
with what happens after the images are aligned.

## Pipeline

1. **Feature detection and matching** — SIFT keypoints, ratio-tested matches.
2. **Homography estimation** — RANSAC fits the projective transform mapping one
   image plane onto the other.
3. **Canvas computation** — project both images' corners to find the bounding box
   the panorama needs.
4. **Warping** — move both images into that shared coordinate system.
5. **Naive stitch** — overlay them, producing a hard seam. This is the baseline.
6. **Exposure compensation** — match brightness across the overlap region.
7. **Feather blending** — weight each pixel by its distance from the seam.

Steps 5 to 7 exist because alignment is only half the problem. Two photographs of
the same scene are taken with slightly different auto-exposure, so even a perfect
homography leaves a visible brightness step. Blending without correcting exposure
first only smears that step across a wider band rather than removing it — the
notebook shows both, side by side.

The final section runs OpenCV's built-in `Stitcher` on the same input as a reference
point.

## Running it

```bash
pip install numpy opencv-python matplotlib
jupyter lab panorama-stitching.ipynb
```

The sample pair `left.jpg` and `right.jpg` ships with the notebook, but the images
are only a starting point — `IMAGE_LEFT` and `IMAGE_RIGHT` accept any overlapping
photographs.

The right image is optional. Setting `IMAGE_RIGHT = None` synthesizes an overlapping
right view by cutting two windows from the left image and applying a known
perspective, which guarantees overlap and gives the homography estimation something
non-trivial to solve.

## Notes

Stitching fails in specific, diagnosable ways, and the closing section covers them:
insufficient overlap starves RANSAC of correspondences; moving objects between the
two exposures produce ghosts in the blend; parallax from a camera that translated
rather than rotated cannot be resolved by a homography at all, since a single
projective transform only describes rotation about a fixed viewpoint.

For real captures, roughly 30% overlap and rotation about a fixed point are the two
conditions that matter most.
