"""Project 8: Cell Counting System (Stage III — Segmentation).

Extends the coin-counting pipeline to biological microscopy, where cells vary in
size and brightness, boundaries are weak, and cells often touch. Adds brightness
normalisation to flatten uneven illumination, a min/max-area filter to reject
debris and unsplit clumps, and an optional comparison against a manual count.
"""
import cv2
import numpy as np

from ..registry import Context, Param, Result, operation
from ._seg_utils import (
    CHANNEL_CHOICES,
    circularity,
    detect_polarity,
    distance_heatmap,
    measure_region,
    multi_otsu_thresholds,
    select_channel,
)

PROJECT = "Cell Counting System"
ORDER = 8


def _odd(n: int, lo: int = 1) -> int:
    n = max(lo, int(n))
    return n if n % 2 == 1 else n + 1


@operation(
    id="p8.cells",
    project_order=ORDER, project=PROJECT,
    name="Cell Counter",
    description=(
        "Segments, counts, and characterises cells in a microscopy image. "
        "Brightness normalisation removes uneven illumination before thresholding; "
        "a distance-transform watershed separates touching cells; and area filters "
        "reject debris and unsplit clumps. An optional manual count gives the "
        "counting error and detection rate."
    ),
    math=(
        "Brightness normalisation:\n"
        "  I_norm = I / (B + eps) * mean(B),   B = large Gaussian blur (illumination)\n\n"
        "Segmentation: threshold -> morphology -> distance transform -> watershed.\n"
        "Per cell:  radius r = sqrt(A/pi),  circularity C = 4*pi*A / P^2\n"
        "Density = N / image_area.\n\n"
        "Evaluation (when a manual count is given):\n"
        "  counting error = N_auto - N_manual\n"
        "  detection rate = min(N_auto, N_manual) / N_manual"
    ),
    params=[
        Param("channel", "Channel", "select", "auto", options=list(CHANNEL_CHOICES),
              help="Grayscale source for segmentation. 'auto' picks the highest-contrast "
                   "channel; stained nuclei often separate best in the complementary channel."),
        Param("polarity", "Field", "select", "auto", options=["auto", "light", "dark"],
              help="'light' = dark cells on a light field; 'dark' = bright cells on a dark "
                   "field (typical of fluorescence). 'auto' detects it."),
        Param("bg_ksize", "Illumination kernel", "slider", 101, 11, 251, 2,
              help="Size of the blur that estimates background illumination for normalisation. "
                   "Must exceed the largest cell diameter. Forced to the nearest odd value."),
        Param("thresh_mode", "Threshold mode", "select", "auto",
              options=["auto", "otsu", "adaptive", "manual", "multiotsu"],
              help="'auto' fuses Otsu and adaptive (falling back to Otsu if adaptive floods "
                   "the background). 'multiotsu' splits the histogram into 3 brightness bands."),
        Param("manual_thresh", "Manual threshold", "slider", 127, 0, 255, 1,
              help="Fixed intensity cutoff used only when threshold mode is 'manual'."),
        Param("adapt_block", "Adaptive block size", "slider", 51, 3, 151, 2,
              help="Neighbourhood size for adaptive thresholding; a few times the typical cell "
                   "diameter. Forced to the nearest odd value."),
        Param("morph_ksize", "Cleaning element size", "slider", 3, 1, 15, 1,
              help="Size of the elliptical structuring element. Kept small so closely spaced "
                   "cells are not merged together."),
        Param("seed_threshold", "Split sensitivity", "slider", 0.4, 0.05, 0.9, 0.01,
              help="Fraction of the maximum distance used to seed cell centres. Lower over-"
                   "segments single cells; higher merges touching cells."),
        Param("min_area", "Min cell area (px)", "slider", 20, 5, 2000, 5,
              help="Regions smaller than this are rejected as debris or noise."),
        Param("max_area", "Max cell area (px)", "slider", 6000, 0, 40000, 100,
              help="Regions larger than this are rejected as merged clumps watershed failed to "
                   "split. Set to 0 to disable the upper limit."),
        Param("manual_count", "Manual count (eval)", "slider", 0, 0, 2000, 1,
              help="Optional reference count for evaluation. Leave at 0 to skip; any positive "
                   "value reports the counting error and detection rate."),
    ],
)
def cells(ctx: Context) -> Result:
    src, used_channel, auto_channel = select_channel(ctx.color, ctx.gray, ctx.s("channel", "auto"))

    pol = ctx.s("polarity", "auto")
    if pol == "auto":
        light_bg = detect_polarity(src)
    else:
        light_bg = (pol == "light")

    # Brightness normalisation: divide out the slow illumination gradient.
    bg_k = _odd(ctx.i("bg_ksize", 101), lo=3)
    background = cv2.GaussianBlur(src, (bg_k, bg_k), 0).astype(np.float32)
    bg_mean = float(background.mean())
    normalized = np.clip(
        src.astype(np.float32) / (background + 1e-6) * bg_mean, 0, 255
    ).astype(np.uint8)

    blur = cv2.GaussianBlur(normalized, (5, 5), 0)
    tflag = cv2.THRESH_BINARY_INV if light_bg else cv2.THRESH_BINARY
    mode = ctx.s("thresh_mode", "auto")

    otsu_val, otsu_mask = cv2.threshold(blur, 0, 255, tflag + cv2.THRESH_OTSU)
    block = _odd(ctx.i("adapt_block", 51), lo=3)
    adaptive_mask = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, tflag, block, 5
    )
    adaptive_fraction = float(np.mean(adaptive_mask > 0))

    if mode == "otsu":
        combined = otsu_mask
    elif mode == "adaptive":
        combined = adaptive_mask
    elif mode == "manual":
        _, combined = cv2.threshold(blur, ctx.i("manual_thresh", 127), 255, tflag)
    elif mode == "multiotsu":
        t1, t2 = multi_otsu_thresholds(blur, 3)
        regions = np.digitize(blur, bins=[t1, t2])
        cell_class = 0 if light_bg else 2
        combined = np.where(regions == cell_class, 255, 0).astype(np.uint8)
    else:  # auto
        combined = cv2.bitwise_or(otsu_mask, adaptive_mask)
        if adaptive_fraction > 0.50:
            combined = otsu_mask

    # Morphological cleaning (small element to avoid merging close cells).
    ksize = _odd(ctx.i("morph_ksize", 3))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    opened = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel, iterations=2)
    cleaned = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Distance transform + watershed.
    dist = cv2.distanceTransform(cleaned, cv2.DIST_L2, 5)
    seed_t = ctx.f("seed_threshold", 0.4)
    _, sure_fg = cv2.threshold(dist, seed_t * dist.max(), 255, cv2.THRESH_BINARY)
    sure_fg = sure_fg.astype(np.uint8)
    sure_bg = cv2.dilate(cleaned, kernel, iterations=3)
    unknown = cv2.subtract(sure_bg, sure_fg)

    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    cv2.watershed(ctx.color.copy(), markers)

    # Count and measure each cell, applying the area filters.
    min_area = ctx.i("min_area", 20)
    max_area = ctx.i("max_area", 6000)
    cells_found = []
    for lbl in np.unique(markers):
        if lbl <= 1:
            continue
        mask = np.where(markers == lbl, 255, 0).astype(np.uint8)
        area, perim, radius, cx, cy = measure_region(mask)
        if area < min_area:
            continue
        if max_area > 0 and area > max_area:
            continue
        cells_found.append({
            "area": area, "radius": round(radius, 1),
            "circularity": round(circularity(area, perim), 3),
            "cx": int(cx), "cy": int(cy),
        })

    annotated = cv2.cvtColor(ctx.color, cv2.COLOR_BGR2RGB)
    for cell in cells_found:
        cx, cy = cell["cx"], cell["cy"]
        cv2.circle(annotated, (cx, cy), max(2, int(cell["radius"])), (0, 220, 90), 1)
        cv2.circle(annotated, (cx, cy), 2, (255, 40, 40), -1)

    images = [
        ("Normalised", normalized),
        ("Selected mask", cleaned),
        (f"Detected cells: {len(cells_found)}", annotated),
    ]

    metrics = {
        "cells_detected": len(cells_found),
        "channel_used": f"{used_channel} (auto: {auto_channel})",
        "field": "light" if light_bg else "dark",
        "threshold_mode": mode,
    }
    if cells_found:
        areas = np.array([c["area"] for c in cells_found], dtype=np.float64)
        radii = np.array([c["radius"] for c in cells_found], dtype=np.float64)
        circs = np.array([c["circularity"] for c in cells_found], dtype=np.float64)
        image_area = int(ctx.gray.shape[0] * ctx.gray.shape[1])
        density = len(cells_found) / image_area if image_area else 0.0
        metrics.update({
            "mean_area_px": int(areas.mean()),
            "mean_radius_px": round(float(radii.mean()), 1),
            "mean_circularity": round(float(circs.mean()), 3),
            "density_per_10k_px": round(density * 1e4, 2),
        })

    manual = ctx.i("manual_count", 0)
    if manual > 0:
        auto = len(cells_found)
        error = auto - manual
        detection = min(auto, manual) / manual * 100.0
        metrics["evaluation"] = {
            "manual_count": manual,
            "automated_count": auto,
            "counting_error": f"{error:+d}",
            "detection_rate": f"{detection:.1f}%",
        }

    return Result(images=images, metrics=metrics)
