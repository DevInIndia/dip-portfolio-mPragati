"""Project 9: Smart Document Scanner (Stage III — Segmentation).

Turns a photograph of a document into a clean, flattened "scanned" page:
detect the page edges, find the four-corner boundary, warp it to a straight
top-down view, then enhance it for readability. The corrected page can be
downloaded as a PNG from the result view (PDF export is a notebook-side step).
"""
import base64
import zlib

import cv2
import numpy as np

from ..registry import Context, Param, Result, operation

PROJECT = "Smart Document Scanner"
ORDER = 9

_MODES = ["scanned B&W", "grayscale", "enhanced gray", "color"]


def _odd(n: int, lo: int = 1) -> int:
    n = max(lo, int(n))
    return n if n % 2 == 1 else n + 1


def _order_points(quad: np.ndarray) -> np.ndarray:
    """Order four points as top-left, top-right, bottom-right, bottom-left."""
    pts = quad.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([
        pts[np.argmin(s)],  # top-left has the smallest x+y
        pts[np.argmin(d)],  # top-right has the smallest x-y
        pts[np.argmax(s)],  # bottom-right has the largest x+y
        pts[np.argmax(d)],  # bottom-left has the largest x-y
    ], dtype=np.float32)


def _angle_range(quad: np.ndarray) -> float:
    """Spread (max - min) of the quad's interior angles, in degrees.

    A page photographed at any reasonable angle keeps its corners near 90°, so
    a large spread means the quad is not a document boundary.
    """
    def angle(a, b, c):
        u, v = a - b, c - b
        cosang = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)
        return np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
    tl, tr, br, bl = quad
    angles = [angle(bl, tl, tr), angle(tl, tr, br), angle(tr, br, bl), angle(br, bl, tl)]
    return float(np.ptp(angles))


_MAX_ANGLE_RANGE = 40.0  # degrees; larger spreads are not page-like


def _find_document(gray: np.ndarray, blur_k: int, low: int, high: int, img_area: int):
    """Locate the best convex 4-corner contour with a page-like shape.

    Candidates must have four corners, a realistic aspect ratio, and near-equal
    interior angles; among valid candidates the most rectangular one (smallest
    angle spread) wins. Returns (quad|None, edges).
    """
    g = cv2.GaussianBlur(gray, (_odd(blur_k, 3), _odd(blur_k, 3)), 0) if blur_k >= 3 else gray
    # Close small gaps (text, texture) so the page border forms one contour.
    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, close_k)
    edges = cv2.Canny(g, low, high)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
        if cv2.contourArea(c) < 0.15 * img_area:
            break  # remaining contours are even smaller
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            quad = _order_points(approx)
            w, h = _quad_size(quad)
            ratio = w / h
            if not (0.2 <= ratio <= 5.0):  # plausible page shape only
                continue
            spread = _angle_range(quad)
            if spread <= _MAX_ANGLE_RANGE:
                candidates.append((spread, quad))
    if candidates:
        # Most rectangular candidate, not merely the largest one.
        return min(candidates, key=lambda t: t[0])[1], edges
    return None, edges


def _quad_size(quad: np.ndarray):
    """Target rectangle size from a quad: (width, height) in pixels."""
    width = max(int(np.linalg.norm(quad[2] - quad[3])), int(np.linalg.norm(quad[1] - quad[0])), 1)
    height = max(int(np.linalg.norm(quad[1] - quad[2])), int(np.linalg.norm(quad[0] - quad[3])), 1)
    return width, height


def _warp(image: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Perspective-warp the quad into a straight rectangle.

    Uses cubic interpolation to keep text edges sharp during the transform.
    """
    width, height = _quad_size(quad)
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
                   dtype=np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(image, M, (width, height), flags=cv2.INTER_CUBIC)


def _enhance(warp_bgr: np.ndarray, mode: str, block: int, c: int) -> np.ndarray:
    """Produce the final scan in the requested style."""
    if mode == "color":
        return cv2.cvtColor(warp_bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(warp_bgr, cv2.COLOR_BGR2GRAY)
    if mode == "grayscale":
        return gray
    # Unsharp mask: sharpened = 1.5*gray - 0.5*blur. Crisper text strokes for
    # the enhanced modes without amplifying noise the way a Laplacian would.
    soft = cv2.GaussianBlur(gray, (0, 0), 3)
    sharp = cv2.addWeighted(gray, 1.5, soft, -0.5, 0)
    if mode == "enhanced gray":
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(sharp)
    # default: crisp black-on-white scan via adaptive threshold
    return cv2.adaptiveThreshold(
        sharp, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, c
    )


def _build_pdf(img: np.ndarray) -> bytes:
    """Wrap a single image (gray 2D or RGB 3D) into a minimal one-page PDF.

    Pure standard-library: pixels are Flate(zlib)-compressed into an image
    XObject, so no extra imaging/PDF dependency is required.
    """
    a = img
    if a.dtype != np.uint8:
        a = cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if a.ndim == 2:
        h, w = a.shape
        colorspace, raw = b"/DeviceGray", np.ascontiguousarray(a).tobytes()
    else:
        h, w = a.shape[:2]
        colorspace, raw = b"/DeviceRGB", np.ascontiguousarray(a[:, :, :3]).tobytes()
    stream = zlib.compress(raw)

    content = b"q %d 0 0 %d 0 0 cm /Im0 Do Q" % (w, h)
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %d %d] "
        b"/Resources << /XObject << /Im0 5 0 R >> >> /Contents 4 0 R >>" % (w, h),
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(content), content),
        b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace %s "
        b"/BitsPerComponent 8 /Filter /FlateDecode /Length %d >>\nstream\n%s\nendstream"
        % (w, h, colorspace, len(stream), stream),
    ]

    pdf = b"%PDF-1.4\n"
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(pdf))
        pdf += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref_pos = len(pdf)
    count = len(objs) + 1
    pdf += b"xref\n0 %d\n0000000000 65535 f \n" % count
    for off in offsets:
        pdf += b"%010d 00000 n \n" % off
    pdf += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (count, xref_pos)
    return pdf


@operation(
    id="p9.scanner",
    project_order=ORDER, project=PROJECT,
    name="Document Scanner",
    description=(
        "Converts a photographed document into a clean scanned-style page. It "
        "detects the page boundary with edge and contour analysis, warps the four "
        "corners to a straight top-down view, and enhances the result for "
        "readability. If no page is detected it falls back to the full frame. "
        "Download any output as PNG from the result view."
    ),
    math=(
        "Pipeline (detection runs on a <=500px copy, corners scaled back up):\n"
        "  1. blur -> morphological close -> Canny edges -> dilate -> contours\n"
        "  2. convex 4-point candidates (approxPolyDP), each must satisfy:\n"
        "       0.2 <= aspect <= 5.0   and   angle spread <= 40 deg\n"
        "     the most rectangular candidate (min angle spread) = page\n"
        "  3. order corners (tl, tr, br, bl), then perspective warp:\n"
        "       M = getPerspectiveTransform(src_quad, rect)\n"
        "       out = warpPerspective(image, M, (W, H))  [cubic]\n"
        "  4. unsharp mask: s = 1.5*g - 0.5*blur(g)  (crisper text)\n"
        "  5. enhance: adaptive threshold (B&W) / CLAHE / grayscale / color"
    ),
    params=[
        Param("output_mode", "Output style", "select", "scanned B&W", options=_MODES,
              help="Final look. 'scanned B&W' gives crisp black text on white (adaptive "
                   "threshold); 'enhanced gray' uses CLAHE; 'color' keeps the warped photo."),
        Param("blur", "Pre-blur", "slider", 5, 0, 15, 1,
              help="Smoothing before edge detection to suppress texture/noise. 0 disables it. "
                   "Odd sizes only."),
        Param("canny_low", "Edge threshold (low)", "slider", 50, 0, 255, 1,
              help="Lower Canny threshold for finding the page border. Lower values keep more "
                   "faint edges (helpful for low-contrast pages)."),
        Param("canny_high", "Edge threshold (high)", "slider", 150, 0, 255, 1,
              help="Upper Canny threshold. Strong edges above this always count. A 1:3 low:high "
                   "ratio is a good starting point."),
        Param("adapt_block", "Scan block size", "slider", 21, 3, 51, 2,
              help="Neighbourhood size for the 'scanned B&W' adaptive threshold. Larger keeps "
                   "more background; smaller sharpens text. Forced to the nearest odd value."),
        Param("adapt_c", "Scan brightness", "slider", 10, 0, 40, 1,
              help="Constant subtracted from the local mean in 'scanned B&W' mode. Higher makes "
                   "the page whiter (removes shadows); too high erases faint text."),
    ],
)
def scanner(ctx: Context) -> Result:
    h, w = ctx.gray.shape

    # Detect on a downscaled copy (faster, more stable page edges on large
    # photos), then scale the found corners back to full resolution for the warp.
    target = 500.0
    scale = target / max(h, w) if max(h, w) > target else 1.0
    if scale < 1.0:
        small = cv2.resize(ctx.gray, (int(round(w * scale)), int(round(h * scale))),
                           interpolation=cv2.INTER_AREA)
    else:
        small = ctx.gray
    quad, edges = _find_document(
        small, ctx.i("blur", 5), ctx.i("canny_low", 50), ctx.i("canny_high", 150),
        small.shape[0] * small.shape[1],
    )
    if scale < 1.0:
        edges = cv2.resize(edges, (w, h), interpolation=cv2.INTER_NEAREST)
        if quad is not None:
            quad = (quad / scale).astype(np.float32)

    boundary = cv2.cvtColor(ctx.color, cv2.COLOR_BGR2RGB)
    detected = quad is not None
    if detected:
        thick = max(2, int(min(h, w) / 250))
        cv2.polylines(boundary, [quad.astype(np.int32)], True, (0, 200, 80), thick)
        for p in quad.astype(int):
            cv2.circle(boundary, (int(p[0]), int(p[1])), thick * 2, (255, 40, 40), -1)
        warp_bgr = _warp(ctx.color, quad)
    else:
        warp_bgr = ctx.color.copy()  # no page found — enhance the whole frame

    mode = ctx.s("output_mode", "scanned B&W")
    scan = _enhance(warp_bgr, mode, _odd(ctx.i("adapt_block", 21), lo=3), ctx.i("adapt_c", 10))

    oh, ow = warp_bgr.shape[:2]
    images = [
        ("Original", cv2.cvtColor(ctx.color, cv2.COLOR_BGR2RGB)),
        ("Detected boundary", boundary),
        ("Detected edges", edges),
        ("Perspective corrected", cv2.cvtColor(warp_bgr, cv2.COLOR_BGR2RGB)),
        (f"Scanned ({mode})", scan),
    ]
    metrics = {
        "document_detected": "yes" if detected else "no (used full frame)",
        "output_mode": mode,
        "output_size": f"{ow}×{oh}",
        "aspect_ratio": round(ow / oh, 2) if oh else 0,
    }

    # Step 5 — PDF generation: export the enhanced scan as a shareable file.
    pdf_uri = "data:application/pdf;base64," + base64.b64encode(_build_pdf(scan)).decode("ascii")
    files = [("Scanned document (PDF)", "scanned-document.pdf", pdf_uri)]

    return Result(images=images, metrics=metrics, files=files)
