# Project 11 — Feature Matching

Stage IV, Feature Extraction.

Detecting distinctive points in two images and establishing correspondences between
them, then measuring how well each method holds up under rotation and scale change.
Feature matching is the machinery behind panorama stitching (Project 12), visual
odometry and augmented reality.

## Methods compared

| Method | Detector | Descriptor | Matching |
|---|---|---|---|
| Harris | Yes | None | Cannot match alone |
| SIFT | Yes | 128-dimensional float | L2, ratio test |
| ORB | Yes | 256-bit binary | Hamming, ratio test |

Harris is included precisely because it cannot match on its own — it locates corners
but describes nothing, which is what motivates descriptors in the first place.

Matches are filtered by Lowe's ratio test, then geometrically verified with RANSAC
homography estimation to separate inliers from outliers.

## Why the synthetic mode matters

The notebook can build the second view itself by warping the first through a known
rotation and scale. Because that homography is known exactly, every proposed match
can be checked against where the keypoint *should* have landed.

That turns match quality from a visual impression into a measured precision figure,
and it is the only stage in the notebook that produces an objective number. Supplying
a real second photograph instead exercises genuine viewpoint change, but the
ground-truth check is skipped because the true transform is unknown.

## Running it

```bash
pip install numpy opencv-python matplotlib
jupyter lab feature-matching.ipynb
```

The sample pair `left.jpg` and `right.jpg` ships with the notebook so it runs
immediately, but the images are only a starting point — `IMAGE_A` and `IMAGE_B`
accept any photographs.

The second image is optional. Setting `IMAGE_B = None`, or simply pointing it at a
file that does not exist, falls back to synthetic mode, which warps the first image
by a known transform and enables the ground-truth correctness check.

SIFT and ORB both ship with `opencv-python` 4.4 and later. An older install will
report `cv2.SIFT_create` as missing.

## Notes

`RATIO` (Lowe's ratio threshold) and `RANSAC_THRESH` are the two parameters worth
sweeping. Tightening the ratio test discards more ambiguous matches and raises
precision at the cost of recall; loosening the RANSAC threshold admits more inliers
but tolerates a sloppier homography.

Outliers cluster where they would be expected — repetitive texture, low-contrast
regions where descriptors carry little information, and areas that fall outside the
overlap altogether. The inlier/outlier figure is worth reading alongside the counts
table rather than instead of it.
