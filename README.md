# Digital Image Processing — Portfolio

Work from the **Digital Image Processing Portfolio Development Program**, a set of
capstone projects assigned during an internship with **mPragati – AI at the Indian
Institute of Technology, Delhi**.

The programme is structured as a portfolio rather than a course: twenty projects
grouped into seven stages, each building on the last, moving from reading pixel
values through segmentation and feature extraction into full computer-vision
systems. The brief that defines it is included at
[`docs/DIP_Projects.pdf`](docs/DIP_Projects.pdf).

This repository holds **Projects 1–14**. Stages VI and VII, which move into medical
and biomedical imaging, are not implemented here yet.

Everything is built on NumPy, OpenCV, scikit-image and scikit-learn. The algorithms
are written out rather than called from a black box wherever doing so is the point
of the exercise.

---

## Layout

The work takes two forms, and the split is deliberate.

| Path | Projects | Form |
|---|---|---|
| [`dip-studio/`](dip-studio/) | 1–9 | A web application. One upload, any operation, live parameter sliders. |
| [`project-10-fingerprint-enhancement/`](project-10-fingerprint-enhancement/) | 10 | Notebook |
| [`project-11-feature-matching/`](project-11-feature-matching/) | 11 | Notebook |
| [`project-12-panorama-stitching/`](project-12-panorama-stitching/) | 12 | Notebook |
| [`project-13-traffic-sign-recognition/`](project-13-traffic-sign-recognition/) | 13 | Two notebooks + Streamlit app |
| [`project-14-license-plate-detection/`](project-14-license-plate-detection/) | 14 | Streamlit app |

The early projects share a common shape — take an image, apply an operation,
show the result — so they were folded into one catalog-driven application instead
of nine near-identical notebooks. Adding a project there means adding one backend
module; the interface builds itself from what the backend registers.

From Project 10 onward each project has its own pipeline, its own dataset and its
own evaluation, and a notebook that shows the intermediate stages is the more
honest record. Projects 13 and 14 also ship a small app, because a classifier is
easier to judge when arbitrary images can be thrown at it.

---

## Progress against the programme

### Stage I — Fundamentals
| # | Project | Status |
|---|---|---|
| 1 | Image Explorer | Done — `dip-studio` |
| 2 | Image Enhancement Studio | Done — `dip-studio` |
| 3 | Noise Laboratory | Done — `dip-studio` |

### Stage II — Image Analysis
| # | Project | Status |
|---|---|---|
| 4 | Edge Detection Benchmark | Done — `dip-studio` |
| 5 | Fourier Transform Explorer | Done — `dip-studio` |
| 6 | Morphological Operations | Done — `dip-studio` |

### Stage III — Segmentation
| # | Project | Status |
|---|---|---|
| 7 | Coin Counting System | Done — `dip-studio` |
| 8 | Cell Counting System | Done — `dip-studio` |
| 9 | Smart Document Scanner | Done — `dip-studio` |

### Stage IV — Feature Extraction
| # | Project | Status |
|---|---|---|
| 10 | Fingerprint Enhancement | Done — notebook |
| 11 | Feature Matching | Done — notebook |
| 12 | Panorama Stitching | Done — notebook |

### Stage V — Computer Vision Systems
| # | Project | Status |
|---|---|---|
| 13 | Traffic Sign Recognition | Done — notebooks + app |
| 14 | License Plate Detection | Done — app |

### Stage VI — Medical Imaging
| # | Project | Status |
|---|---|---|
| 15 | Lung Nodule Detection | Not started |
| 16 | Bone Fracture Analysis | Not started |
| 17 | Retinal Vessel Segmentation | Not started |

### Stage VII — Biomedical Engineering
| # | Project | Status |
|---|---|---|
| 18 | CT to STL Pipeline | Not started |
| 19 | Cranial Defect Detection | Not started |
| 20 | Implant Reconstruction Assistant | Not started |

---

## Running things

Each project directory has its own README with the specific steps. In outline:

**The web application (Projects 1–9)** needs two processes, a FastAPI backend and
a Next.js frontend. See [`dip-studio/README.md`](dip-studio/README.md).

**The notebooks (Projects 10–12)** are self-contained. Each one ships with the
sample images it refers to, so they run top to bottom straight after cloning:

```bash
pip install numpy opencv-python scikit-image matplotlib
jupyter lab
```

**Projects 13 and 14** need a dataset and pretrained weights respectively, both
fetched on demand. Their READMEs cover it.

---

## What is not in this repository

Datasets, trained models and third-party installers are deliberately excluded. The
GTSRB dataset alone is around 300 MB and over fifty thousand files, and the trained
SVM is 65 MB — none of that belongs in version control, and all of it is either
downloadable or reproducible by running the notebooks.

Concretely, the following are ignored and must be obtained locally:

- **GTSRB dataset** (Project 13) — downloaded by the notebook's first cell via the
  Kaggle API, or manually from Kaggle. It is training data: the notebooks read only
  `gtsrb/Train/` and split it internally. A few sample signs are committed so the app
  can be tried without the full 300 MB download.
- **`traffic_sign_svm.joblib` and `traffic_sign_cnn.keras`** (Project 13) — produced
  by running the two notebooks. Both cache to disk and are reused on later runs.
- **YOLO plate-detection weights and the OCR model** (Project 14) — downloaded
  automatically on first run and cached.
- **Tesseract OCR engine** (Project 14, optional fallback) — installed from its
  official distribution.
- **Kaggle API credentials** (`kaggle.json`) — personal, and never committed.

---

## A note on the notebooks

Outputs are committed on purpose. The point of a portfolio notebook is that someone
can read what happened without installing anything or waiting for a training run, so
the figures, metrics and confusion matrices are left in place.

---

## Licence

[MIT](LICENSE).

Datasets and pretrained models retain their own licences and are the property of
their respective publishers.
