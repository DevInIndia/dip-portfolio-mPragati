"""Project 7: Coin Counting System (Stage III — Segmentation).

A full segment-and-count pipeline: pick the highest-contrast channel, optionally
correct uneven illumination, threshold foreground coins from the background, clean
the mask with morphology, split touching coins with a distance-transform watershed,
then count and measure each coin. Works on light- or dark-background images and on
grayscale uploads.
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

PROJECT = "Coin Counting System"
ORDER = 7


def _odd(n: int, lo: int = 1) -> int:
    n = max(lo, int(n))
    return n if n % 2 == 1 else n + 1


@operation(
    id="p7.coins",
    project_order=ORDER, project=PROJECT,
    name="Coin Counter",
    description=(
        "Detects, separates, and counts coins, then reports each coin's measured "
        "size. The pipeline selects the best channel, corrects uneven illumination, "
        "thresholds the coins from the background, cleans the mask, and uses a "
        "distance-transform watershed to split touching coins before counting and "
        "measuring them. Reports count, area, perimeter, radius, and circularity "
        "for every detected coin."
    ),
    math=(
        "Illumination correction (optional):\n"
        "  I_norm = I / (B + eps) * mean(B),   B = large Gaussian blur\n\n"
        "Pipeline:\n"
        "  1. channel selection (max contrast) + polarity from Otsu\n"
        "  2. threshold (Otsu / adaptive / manual / multi-Otsu)\n"
        "  3. morphological open+close, then fill holes (solid coins)\n"
        "  4. distance transform d(p) = min dist to background\n"
        "     seeds = d > t*max(d);  watershed splits touching coins\n"
        "  5. per coin:  radius r = sqrt(A/pi),  circularity C = 4*pi*A / P^2\n\n"
        "Accept a region when  min_area <= area <= max_area  and  C >= min_circularity."
    ),
    params=[
        Param("channel", "Channel", "select", "auto", options=list(CHANNEL_CHOICES),
              help="Grayscale source for segmentation. 'auto' picks the highest-contrast "
                   "channel; gold coins often stand out best in blue, silver in grayscale."),
        Param("polarity", "Background", "select", "auto", options=["auto", "light", "dark"],
              help="'light' = dark coins on a light background; 'dark' = light coins on a dark "
                   "background. 'auto' detects it from the image."),
        Param("illum_ksize", "Illumination kernel", "slider", 0, 0, 251, 2,
              help="Blur size for background illumination correction. Set to a value larger than "
                   "the biggest coin diameter to flatten shadows. 0 disables correction."),
        Param("thresh_mode", "Threshold mode", "select", "auto",
              options=["auto", "otsu", "adaptive", "manual", "multiotsu"],
              help="'auto' fuses Otsu and adaptive (falling back to Otsu if adaptive floods "
                   "the background). 'multiotsu' splits the histogram into 3 brightness bands."),
        Param("manual_thresh", "Manual threshold", "slider", 127, 0, 255, 1,
              help="Fixed intensity cutoff used only when threshold mode is 'manual'."),
        Param("adapt_block", "Adaptive block size", "slider", 71, 3, 151, 2,
              help="Neighbourhood size for adaptive thresholding. Should exceed the largest "
                   "coin diameter. Forced to the nearest odd value."),
        Param("morph_ksize", "Cleaning element size", "slider", 5, 1, 21, 1,
              help="Size of the elliptical structuring element used to remove specks and fill "
                   "small holes before the distance transform."),
        Param("seed_threshold", "Split sensitivity", "slider", 0.1, 0.02, 0.9, 0.01,
              help="Fraction of the maximum distance used to seed coin centres. Lower splits "
                   "touching coins more aggressively; higher merges them."),
        Param("min_area", "Min coin area (px)", "slider", 600, 50, 8000, 10,
              help="Regions smaller than this are rejected as noise. Set just below the "
                   "smallest real coin's pixel area."),
        Param("max_area", "Max coin area (px)", "slider", 0, 0, 100000, 100,
              help="Regions larger than this are rejected as merged clumps. Set to 0 to "
                   "disable the upper limit."),
        Param("min_circularity", "Min circularity", "slider", 0.35, 0.0, 1.0, 0.05,
              help="Lowest roundness accepted (1.0 = perfect circle). Kept low so partially "
                   "overlapping coins still count, while rejecting shadows and debris."),
    ],
)
def coins(ctx: Context) -> Result:
    src, used_channel, auto_channel = select_channel(ctx.color, ctx.gray, ctx.s("channel", "auto"))

    pol = ctx.s("polarity", "auto")
    if pol == "auto":
        light_bg = detect_polarity(src)
    else:
        light_bg = (pol == "light")

    # Optional illumination correction: flatten shadows caused by uneven lighting.
    illum_k = ctx.i("illum_ksize", 0)
    if illum_k >= 3:
        bg_k = _odd(illum_k, lo=3)
        background = cv2.GaussianBlur(src, (bg_k, bg_k), 0).astype(np.float32)
        bg_mean = float(background.mean())
        src = np.clip(
            src.astype(np.float32) / (background + 1e-6) * bg_mean, 0, 255
        ).astype(np.uint8)

    blur = cv2.GaussianBlur(src, (5, 5), 0)
    tflag = cv2.THRESH_BINARY_INV if light_bg else cv2.THRESH_BINARY
    mode = ctx.s("thresh_mode", "auto")

    _, otsu_mask = cv2.threshold(blur, 0, 255, tflag + cv2.THRESH_OTSU)
    block = _odd(ctx.i("adapt_block", 71), lo=3)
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
        coin_class = 0 if light_bg else 2  # darkest band on light bg, brightest on dark bg
        combined = np.where(regions == coin_class, 255, 0).astype(np.uint8)
    else:  # auto
        combined = cv2.bitwise_or(otsu_mask, adaptive_mask)
        if adaptive_fraction > 0.50:
            combined = otsu_mask

    # Morphological cleaning, then fill internal holes so each coin is solid.
    ksize = _odd(ctx.i("morph_ksize", 5))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    opened = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel, iterations=1)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=1)
    filled = closed.copy()
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        cv2.drawContours(filled, [c], -1, 255, -1)

    # Distance transform + watershed to split touching coins.
    dist = cv2.distanceTransform(filled, cv2.DIST_L2, 5)
    seed_t = ctx.f("seed_threshold", 0.1)
    _, sure_fg = cv2.threshold(dist, seed_t * dist.max(), 255, cv2.THRESH_BINARY)
    sure_fg = sure_fg.astype(np.uint8)
    sure_bg = cv2.dilate(filled, kernel, iterations=3)
    unknown = cv2.subtract(sure_bg, sure_fg)

    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    cv2.watershed(ctx.color.copy(), markers)

    # Count and measure each watershed region, applying both area bounds.
    min_area = ctx.i("min_area", 600)
    max_area = ctx.i("max_area", 0)
    min_circ = ctx.f("min_circularity", 0.35)
    coins_found = []
    for lbl in np.unique(markers):
        if lbl <= 1:  # 0 = boundary, 1 = background
            continue
        mask = np.where(markers == lbl, 255, 0).astype(np.uint8)
        area, perim, radius, cx, cy = measure_region(mask)
        circ = circularity(area, perim)
        if area < min_area:
            continue
        if max_area > 0 and area > max_area:
            continue
        if circ < min_circ:
            continue
        coins_found.append({
            "id": len(coins_found) + 1,
            "area": area, "perimeter": round(perim, 1),
            "radius": round(radius, 1), "circularity": round(circ, 3),
            "cx": int(cx), "cy": int(cy),
        })

    # Annotated result (RGB for the encoder).
    annotated = cv2.cvtColor(ctx.color, cv2.COLOR_BGR2RGB)
    for coin in coins_found:
        cx, cy, rad = coin["cx"], coin["cy"], int(coin["radius"])
        cv2.circle(annotated, (cx, cy), rad, (0, 200, 80), 2)
        cv2.circle(annotated, (cx, cy), 3, (255, 40, 40), -1)
        cv2.putText(annotated, str(coin["id"]), (cx - 10, cy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 20, 20), 2, cv2.LINE_AA)

    # Cross-checks: connected components and area-filtered contours.
    n_cc, _ = cv2.connectedComponents(filled)
    cc_count = max(0, n_cc - 1)
    cnts, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour_count = sum(1 for c in cnts if cv2.contourArea(c) >= min_area)

    images = [
        ("Selected mask", filled),
        ("Distance transform", distance_heatmap(dist)),
        (f"Detected coins: {len(coins_found)}", annotated),
    ]

    metrics = {
        "coins_detected": len(coins_found),
        "channel_used": f"{used_channel} (auto: {auto_channel})",
        "background": "light" if light_bg else "dark",
        "threshold_mode": mode,
        "illumination_correction": "on" if illum_k >= 3 else "off",
    }
    if coins_found:
        areas = np.array([c["area"] for c in coins_found], dtype=np.float64)
        radii = np.array([c["radius"] for c in coins_found], dtype=np.float64)
        # Estimate distinct coin sizes (denominations) from gaps in the radii.
        groups = 1
        if len(radii) > 1:
            order = np.sort(radii)
            gaps = np.diff(order)
            if len(gaps):
                groups = int(np.count_nonzero(gaps > gaps.mean() + gaps.std())) + 1
        metrics.update({
            "mean_area_px": int(areas.mean()),
            "mean_radius_px": round(float(radii.mean()), 1),
            "distinct_size_groups": groups,
            "count_cross_check": {
                "watershed": len(coins_found),
                "connected_components": cc_count,
                "contours": contour_count,
            },
        })

    # Per-coin table: each coin becomes its own metric card with 4 clean rows.
    for c in coins_found:
        metrics[f"coin_{c['id']}"] = {
            "area": f"{c['area']} px²",
            "radius": f"{c['radius']} px",
            "perimeter": f"{c['perimeter']} px",
            "circularity": str(c['circularity']),
        }

    return Result(images=images, metrics=metrics)
