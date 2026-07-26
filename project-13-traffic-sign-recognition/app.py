"""
Traffic Sign Classifier — HOG+SVM vs CNN comparison app.

Upload an image of a traffic sign and see both models' predictions side by side.

Setup:
    1. Place this file, requirements.txt, traffic_sign_svm.joblib, and
       traffic_sign_cnn.keras all in the same folder.
    2. pip install -r requirements.txt
    3. streamlit run app.py
"""
import os

import cv2
import numpy as np
import streamlit as st
from PIL import Image

IMG_SIZE = 32
SVM_MODEL_PATH = "traffic_sign_svm.joblib"
CNN_MODEL_PATH = "traffic_sign_cnn.keras"

GTSRB_NAMES = {
    0: "Speed limit 20", 1: "Speed limit 30", 2: "Speed limit 50",
    3: "Speed limit 60", 4: "Speed limit 70", 5: "Speed limit 80",
    6: "End of speed limit 80", 7: "Speed limit 100", 8: "Speed limit 120",
    9: "No passing", 10: "No passing >3.5t", 11: "Right-of-way at intersection",
    12: "Priority road", 13: "Yield", 14: "Stop", 15: "No vehicles",
    16: "No vehicles >3.5t", 17: "No entry", 18: "General caution",
    19: "Dangerous curve left", 20: "Dangerous curve right", 21: "Double curve",
    22: "Bumpy road", 23: "Slippery road", 24: "Road narrows right",
    25: "Road work", 26: "Traffic signals", 27: "Pedestrians",
    28: "Children crossing", 29: "Bicycles crossing", 30: "Beware of ice/snow",
    31: "Wild animals crossing", 32: "End of all limits", 33: "Turn right ahead",
    34: "Turn left ahead", 35: "Ahead only", 36: "Go straight or right",
    37: "Go straight or left", 38: "Keep right", 39: "Keep left",
    40: "Roundabout mandatory", 41: "End of no passing",
    42: "End of no passing >3.5t",
}

# The CNN's output index i corresponds to class ID CNN_CLASS_IDS[i]. This
# assumes training used all 43 GTSRB folders (0..42) in sorted order, which
# is how the training notebook builds its class list. Training on a subset
# instead requires replacing this with the `class_ids` list the notebook printed.
CNN_CLASS_IDS = list(range(43))


# ── Model loading (cached so the app doesn't reload on every interaction) ───
@st.cache_resource
def load_svm():
    import joblib
    if not os.path.isfile(SVM_MODEL_PATH):
        return None
    bundle = joblib.load(SVM_MODEL_PATH)
    return bundle["model"], bundle["scaler"]


@st.cache_resource
def load_cnn():
    if not os.path.isfile(CNN_MODEL_PATH):
        return None
    from tensorflow import keras
    return keras.models.load_model(CNN_MODEL_PATH)


# ── Preprocessing, exactly matching each model's training pipeline ──────────
def prepare_for_svm(img_rgb_uint8):
    """Grayscale -> equalize -> HOG, matching the SVM notebook exactly."""
    from skimage.feature import hog
    img = cv2.resize(img_rgb_uint8, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)
    feat = hog(gray, orientations=9, pixels_per_cell=(8, 8),
               cells_per_block=(2, 2), block_norm="L2-Hys")
    return feat.reshape(1, -1)


def prepare_for_cnn(img_rgb_uint8):
    """Resize -> scale to 0..1, matching the CNN notebook exactly."""
    img = cv2.resize(img_rgb_uint8, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return (img.astype(np.float32) / 255.0)[None, ...]


def predict_svm(clf, scaler, img_rgb_uint8):
    feat = prepare_for_svm(img_rgb_uint8)
    feat_s = scaler.transform(feat)
    pred_class = int(clf.predict(feat_s)[0])
    conf = None
    if hasattr(clf, "predict_proba"):
        try:
            probs = clf.predict_proba(feat_s)[0]
            conf = float(probs[list(clf.classes_).index(pred_class)])
        except Exception:
            conf = None
    return pred_class, conf


def predict_cnn(model, img_rgb_uint8):
    x = prepare_for_cnn(img_rgb_uint8)
    probs = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    pred_class = CNN_CLASS_IDS[idx] if idx < len(CNN_CLASS_IDS) else idx
    conf = float(probs[idx])
    return pred_class, conf, probs


# ── UI ────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Traffic Sign Classifier", page_icon="🚦", layout="centered")
st.title("🚦 Traffic Sign Classifier")
st.caption("HOG + SVM vs CNN — upload a traffic sign image and compare both models.")

svm_bundle = load_svm()
cnn_model = load_cnn()

col1, col2 = st.columns(2)
col1.metric("HOG + SVM model", "loaded" if svm_bundle else "not found")
col2.metric("CNN model", "loaded" if cnn_model else "not found")

if not svm_bundle and not cnn_model:
    st.error(
        f"Neither model file was found in this folder.\n\n"
        f"Expected `{SVM_MODEL_PATH}` and/or `{CNN_MODEL_PATH}` next to app.py."
    )
    st.stop()

uploaded = st.file_uploader("Upload a traffic sign image", type=["jpg", "jpeg", "png", "bmp"])

if uploaded is not None:
    pil_img = Image.open(uploaded).convert("RGB")
    img_rgb = np.array(pil_img)

    st.image(pil_img, caption="Uploaded image", width=250)
    st.divider()

    res_col1, res_col2 = st.columns(2)

    with res_col1:
        st.subheader("HOG + SVM")
        if svm_bundle:
            clf, scaler = svm_bundle
            pred_class, conf = predict_svm(clf, scaler, img_rgb)
            st.success(GTSRB_NAMES.get(pred_class, f"Class {pred_class}"))
            if conf is not None:
                st.progress(conf, text=f"Confidence: {conf*100:.1f}%")
            else:
                st.caption("Confidence unavailable (model trained without probability=True)")
        else:
            st.info(f"Place `{SVM_MODEL_PATH}` in this folder to enable.")

    with res_col2:
        st.subheader("CNN")
        if cnn_model:
            pred_class, conf, probs = predict_cnn(cnn_model, img_rgb)
            st.success(GTSRB_NAMES.get(pred_class, f"Class {pred_class}"))
            st.progress(conf, text=f"Confidence: {conf*100:.1f}%")

            top5 = np.argsort(probs)[::-1][:5]
            with st.expander("Top 5 predictions"):
                for i in top5:
                    cid = CNN_CLASS_IDS[i] if i < len(CNN_CLASS_IDS) else i
                    st.write(f"{GTSRB_NAMES.get(cid, cid)} — {probs[i]*100:.1f}%")
        else:
            st.info(f"Place `{CNN_MODEL_PATH}` in this folder to enable.")

else:
    st.info("Upload an image above to get predictions from both models.")

with st.sidebar:
    st.header("About")
    st.write(
        "This app loads the HOG+SVM and CNN classifiers trained in the "
        "Project 13 notebooks and runs both on the uploaded image, so their "
        "predictions can be compared directly."
    )
    st.write("Model files expected in this folder:")
    st.code(f"{SVM_MODEL_PATH}\n{CNN_MODEL_PATH}")
