"""
License Plate Detection & Recognition — YOLO + OCR (Project 14).

A pretrained YOLO model locates the license plate (robust to angle, lighting,
and clutter), then OCR reads the characters. Every stage is shown.

First run downloads the plate-detection model weights from Hugging Face
(a few MB) automatically; subsequent runs load them from cache.

Setup:
    pip install -r requirements.txt
    streamlit run app.py

OCR backend: uses EasyOCR if installed (best for real plates), otherwise
falls back to Tesseract (requires the Tesseract engine installed separately).
"""
import os

import cv2
import numpy as np
import streamlit as st
from PIL import Image

# ── Detection backend (YOLO via ultralytics) ───────────────────────────────
from ultralytics import YOLO
from huggingface_hub import hf_hub_download

# A community pretrained YOLO license-plate detector on Hugging Face.
# Sizes available: v1n (nano, fastest) through v1x (largest, most accurate).
HF_REPO = "morsetechlab/yolov11-license-plate-detection"
HF_FILE = "license-plate-finetune-v1n.pt"


@st.cache_resource
def load_detector():
    """Download (first run) and load the pretrained plate-detection model."""
    weights = hf_hub_download(repo_id=HF_REPO, filename=HF_FILE)
    return YOLO(weights)


# ── OCR backend: fast-plate-ocr preferred (plate-specialized), then EasyOCR,
#    then Tesseract ───────────────────────────────────────────────────────────
@st.cache_resource
def load_ocr():
    """Return (ocr_callable, backend_name).

    Prefers fast-plate-ocr, a model trained specifically on license plates that
    reads the whole plate as one sequence (no character segmentation), which
    avoids the phantom-character and lowercase errors general OCR makes on
    real plates. Falls back to EasyOCR, then Tesseract.
    """
    try:
        from fast_plate_ocr import LicensePlateRecognizer
        recognizer = LicensePlateRecognizer("cct-s-v2-global-model")

        def _fast(img):
            # Returns a list of PlatePrediction objects, each with a .plate str.
            out = recognizer.run(img)
            if not out:
                return ""
            pred = out[0]
            text = getattr(pred, "plate", pred)  # PlatePrediction.plate, or str
            return str(text).replace("_", "").strip()
        return _fast, "fast-plate-ocr"
    except Exception:
        pass

    try:
        import easyocr
        reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        ALLOW = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

        def _easy(img):
            out = reader.readtext(img, detail=0, allowlist=ALLOW)
            return " ".join(out).strip()
        return _easy, "EasyOCR"
    except Exception:
        pass

    try:
        import pytesseract
        # On Windows the engine path may need setting explicitly:
        # pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

        def _tess(img):
            cfg = ("--psm 7 -c tessedit_char_whitelist="
                   "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
            return pytesseract.image_to_string(img, config=cfg).strip()
        return _tess, "Tesseract"
    except Exception:
        return None, "none"


# ── Post-processing: correct common OCR errors using Indian plate format ────
import re

_DIGIT_TO_LETTER = {"0": "O", "1": "I", "8": "B", "5": "S", "2": "Z", "6": "G", "4": "A"}
_LETTER_TO_DIGIT = {"O": "0", "I": "1", "B": "8", "S": "5", "Z": "2", "G": "6",
                    "D": "0", "Q": "0", "A": "4"}


def correct_plate(raw):
    """Fix likely OCR character-type errors using the Indian plate layout
    (2 letters, 2 digits, 1-2 letters, 4 digits). Returns (corrected, applied).

    If the text does not match the expected length/shape, the cleaned raw
    string is returned unchanged so nothing is corrupted.
    """
    s = re.sub(r"[^A-Z0-9]", "", raw.upper())
    m = re.match(r"^([A-Z0-9]{2})([A-Z0-9]{2})([A-Z0-9]{1,2})([A-Z0-9]{4})$", s)
    if not m or len(s) not in (9, 10):
        return s, False
    state, rto, series, number = m.groups()
    to_letters = lambda c: "".join(_DIGIT_TO_LETTER.get(ch, ch) for ch in c)
    to_digits  = lambda c: "".join(_LETTER_TO_DIGIT.get(ch, ch) for ch in c)
    fixed = to_letters(state) + to_digits(rto) + to_letters(series) + to_digits(number)
    return fixed, True


def preprocess_for_ocr(plate_bgr):
    """Upscale, grayscale, denoise, and threshold the plate crop for OCR."""
    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
    # Upscale more aggressively (3x): small plates lack pixels per character.
    gray = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh


# ── UI ──────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="License Plate Reader (YOLO)", page_icon="🚗", layout="centered")
st.title("🚗 License Plate Detection & Recognition")
st.caption("Pretrained YOLO plate detector + OCR. Robust to angle, lighting, and clutter.")

detector = load_detector()
ocr_fn, ocr_name = load_ocr()

st.caption(f"OCR backend: **{ocr_name}**")
if ocr_fn is None:
    st.warning("No OCR backend available. Install EasyOCR (`pip install easyocr`) "
               "or Tesseract to read the detected plates.")

CONF = st.slider("Detection confidence threshold", 0.10, 0.90, 0.25, 0.05)

uploaded = st.file_uploader("Upload a vehicle image", type=["jpg", "jpeg", "png", "bmp"])

if uploaded is None:
    st.info("Upload a car image to detect and read its license plate.")
    st.stop()

pil = Image.open(uploaded).convert("RGB")
rgb = np.array(pil)
bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

# Run detection.
results = detector(bgr, conf=CONF, verbose=False)
boxes = []
for r in results:
    if r.boxes is not None:
        for b in r.boxes:
            x1, y1, x2, y2 = b.xyxy[0].cpu().numpy().astype(int)
            conf = float(b.conf[0])
            boxes.append((x1, y1, x2, y2, conf))

st.subheader("Stage 1: Plate detection (YOLO)")
vis = rgb.copy()
for (x1, y1, x2, y2, conf) in boxes:
    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 80), 3)
    cv2.putText(vis, f"{conf:.2f}", (x1, max(0, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 80), 2)
st.image(vis, caption=f"{len(boxes)} plate(s) detected", use_container_width=True)

if not boxes:
    st.warning("No plate detected. Lower the confidence threshold, or try another image.")
    st.stop()

# Read each detected plate.
st.subheader("Stage 2-3: Crop, normalise, and read")
for i, (x1, y1, x2, y2, conf) in enumerate(boxes, start=1):
    plate = bgr[y1:y2, x1:x2]
    if plate.size == 0:
        continue
    thresh = preprocess_for_ocr(plate)

    # Each backend prefers a different input: fast-plate-ocr and EasyOCR read the
    # raw colour crop well (they do their own preprocessing), while Tesseract does
    # best on the thresholded binary image.
    if ocr_fn:
        text = ocr_fn(thresh) if ocr_name == "Tesseract" else ocr_fn(plate)
    else:
        text = ""

    corrected, applied = correct_plate(text) if text else ("", False)

    c1, c2 = st.columns(2)
    c1.image(cv2.cvtColor(plate, cv2.COLOR_BGR2RGB), caption=f"Plate {i} (conf {conf:.2f})",
             use_container_width=True)
    c2.image(thresh, caption="Normalised (OCR input)", use_container_width=True, clamp=True)

    if text:
        st.success(f"### Plate {i}: {corrected or text}")
        if applied and corrected != re.sub(r'[^A-Z0-9]', '', text.upper()):
            st.caption(f"Raw OCR: `{text}`  →  format-corrected: `{corrected}`")
        else:
            st.caption(f"Raw OCR: `{text}`")
    else:
        st.warning(f"Plate {i}: OCR could not read the characters.")

with st.sidebar:
    st.header("About")
    st.write(
        "Project 14 — License Plate Detection.\n\n"
        "A pretrained YOLO model (auto-downloaded from Hugging Face on first run) "
        "detects the plate region, then a plate-specialized OCR model "
        "(fast-plate-ocr) reads the text. Both stages use models trained on "
        "license plates, far more robust than classical methods or general OCR."
    )
    st.write("Practical challenges still affect the OCR step: reflections, motion "
             "blur, plate-style variation, and low resolution.")