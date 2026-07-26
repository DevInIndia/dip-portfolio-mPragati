"""Shared helpers for the Stage III segmentation projects (Coins, Cells).

This module has a leading underscore so the package __init__ does not try to
register it as a project — it holds no @operation functions, only the building
blocks that the coin- and cell-counting pipelines have in common: channel
selection, polarity detection, multi-level Otsu, per-object measurement, and a
distance-transform colour map for display.
"""
from __future__ import annotations

import cv2
import numpy as np

# Display name -> how to pull the channel out of a BGR uint8 image.
CHANNEL_CHOICES = ("auto", "Grayscale", "Red", "Green", "Blue")


def split_channels(color_bgr: np.ndarray, gray: np.ndarray) -> dict:
    """Return the candidate single-channel sources keyed by display name."""
    b, g, r = cv2.split(color_bgr)
    return {"Grayscale": gray, "Red": r, "Green": g, "Blue": b}


def select_channel(color_bgr: np.ndarray, gray: np.ndarray, choice: str):
    """Pick the working channel.

    'auto' selects the highest-contrast channel (largest standard deviation),
    which best separates objects of a given colour from the background.
    Returns (src_uint8, used_name, auto_name).
    """
    channels = split_channels(color_bgr, gray)
    auto_name = max(channels, key=lambda k: float(channels[k].std()))
    used_name = choice if choice in channels else auto_name
    return channels[used_name].copy(), used_name, auto_name


def detect_polarity(src: np.ndarray) -> bool:
    """Decide whether the background is light (objects darker) using Otsu.

    Objects of interest are the minority intensity class. If the minority class
    is darker than the majority, the field is light (return True); if brighter,
    the field is dark (return False, e.g. fluorescence).
    """
    _, otsu = cv2.threshold(src, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    frac_above = float(np.mean(otsu > 0))
    minority_is_bright = frac_above <= 0.5
    return not minority_is_bright  # dark minority -> light background


def multi_otsu_thresholds(image: np.ndarray, classes: int = 3):
    """(classes-1) thresholds maximising between-class variance (NumPy-only).

    Only 3 classes are supported here; the exhaustive search is bounded to keep
    the request fast on large images.
    """
    if classes != 3:
        raise ValueError("multi_otsu_thresholds supports classes == 3 only")
    hist = cv2.calcHist([image], [0], None, [256], [0, 256]).ravel()
    total = hist.sum()
    if total <= 0:
        return (85, 170)
    prob = hist / total
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(256))
    mu_t = mu[-1]

    def class_stats(lo, hi):
        w = omega[hi] - (omega[lo - 1] if lo > 0 else 0.0)
        m = mu[hi] - (mu[lo - 1] if lo > 0 else 0.0)
        return w, m

    best_var, best_thr = -1.0, (85, 170)
    for t1 in range(1, 254):
        for t2 in range(t1 + 1, 255):
            var, ok = 0.0, True
            for lo, hi in ((0, t1), (t1 + 1, t2), (t2 + 1, 255)):
                w, m = class_stats(lo, hi)
                if w <= 0:
                    ok = False
                    break
                var += w * (m / w - mu_t) ** 2
            if ok and var > best_var:
                best_var, best_thr = var, (t1, t2)
    return best_thr


def measure_region(mask_single: np.ndarray):
    """Area, perimeter, equivalent radius, and centroid of a single object mask."""
    area = int(np.count_nonzero(mask_single))
    contours, _ = cv2.findContours(mask_single, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    perim = cx = cy = 0.0
    if contours:
        c = max(contours, key=cv2.contourArea)
        perim = float(cv2.arcLength(c, closed=True))
        M = cv2.moments(c)
        if M["m00"] > 0:
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
    radius = float(np.sqrt(area / np.pi)) if area > 0 else 0.0
    return area, perim, radius, cx, cy


def circularity(area: float, perim: float) -> float:
    """4*pi*area / perimeter^2.  A perfect circle scores 1.0."""
    return float(4 * np.pi * area / (perim ** 2)) if perim > 1 else 0.0


def distance_heatmap(dist: np.ndarray) -> np.ndarray:
    """Colourise a distance transform as an RGB image for display."""
    norm = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    bgr = cv2.applyColorMap(norm, cv2.COLORMAP_HOT)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
