# Digital Image Processing — Portfolio

Capstone projects from the **Digital Image Processing Portfolio Development
Program**, assigned during an internship with **mPragati – AI at the Indian
Institute of Technology, Delhi**. The brief is at
[`docs/DIP_Projects.pdf`](docs/DIP_Projects.pdf).

Twenty projects across seven stages, each building on the last: reading pixel
values, then segmentation and feature extraction, then full computer-vision
systems. Projects 1–14 are here. Stages VI and VII, which move into medical and
biomedical imaging, aren't implemented yet.

Built on NumPy, OpenCV, scikit-image and scikit-learn. Algorithms are written out
directly where that's the point of the exercise.

---

## Layout

| Path | Projects | Form |
|---|---|---|
| [`dip-studio/`](dip-studio/) | 1–9 | Web app. One upload, any operation, live parameter sliders. |
| [`project-10-fingerprint-enhancement/`](project-10-fingerprint-enhancement/) | 10 | Notebook |
| [`project-11-feature-matching/`](project-11-feature-matching/) | 11 | Notebook |
| [`project-12-panorama-stitching/`](project-12-panorama-stitching/) | 12 | Notebook |
| [`project-13-traffic-sign-recognition/`](project-13-traffic-sign-recognition/) | 13 | Two notebooks + Streamlit app |
| [`project-14-license-plate-detection/`](project-14-license-plate-detection/) | 14 | Streamlit app |

Projects 1–9 all have the same shape: take an image, apply an operation, show the
result. So they're one catalog-driven app. Adding a project there means adding one
backend module, and the interface builds itself from what the backend registers.

From Project 10 on, every project has its own pipeline, dataset and evaluation, so
each gets a notebook where the intermediate stages are visible. Projects 13 and 14
also ship a small app for throwing arbitrary images at the classifier.

---

## Progress against the programme

### Stage I — Fundamentals
| # | Project | Status |
|---|---|---|
| 1 | Image Explorer | Done (dip-studio) |
| 2 | Image Enhancement Studio | Done (dip-studio) |
| 3 | Noise Laboratory | Done (dip-studio) |

### Stage II — Image Analysis
| # | Project | Status |
|---|---|---|
| 4 | Edge Detection Benchmark | Done (dip-studio) |
| 5 | Fourier Transform Explorer | Done (dip-studio) |
| 6 | Morphological Operations | Done (dip-studio) |

### Stage III — Segmentation
| # | Project | Status |
|---|---|---|
| 7 | Coin Counting System | Done (dip-studio) |
| 8 | Cell Counting System | Done (dip-studio) |
| 9 | Smart Document Scanner | Done (dip-studio) |

### Stage IV — Feature Extraction
| # | Project | Status |
|---|---|---|
| 10 | Fingerprint Enhancement | Done (notebook) |
| 11 | Feature Matching | Done (notebook) |
| 12 | Panorama Stitching | Done (notebook) |

### Stage V — Computer Vision Systems
| # | Project | Status |
|---|---|---|
| 13 | Traffic Sign Recognition | Done (notebooks + app) |
| 14 | License Plate Detection | Done (app) |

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

Every project directory has its own README with the specific steps. In outline:

**Projects 1–9** need two processes, a FastAPI backend and a Next.js frontend. See
[`dip-studio/README.md`](dip-studio/README.md).

**Projects 10–12** are self-contained. Each ships with the sample images it refers
to, so the notebooks run top to bottom straight after cloning:

```bash
pip install numpy opencv-python scikit-image matplotlib
jupyter lab
```

**Project 13** runs on sample images out of the box. Retraining needs the GTSRB
dataset, which the notebook's first cell pulls through the Kaggle API — that needs
a `kaggle.json` token, and [the project README](project-13-traffic-sign-recognition/README.md)
walks through getting one. The trained SVM and CNN are produced by running the
notebooks and cached to disk.

**Project 14** downloads its YOLO weights and OCR model on first run and caches
them. Tesseract is an optional third OCR fallback and needs its engine installed
separately.

Datasets, trained models and third-party installers are not committed — GTSRB alone
is 300 MB across 50,000 files.

---

## A note on the notebooks

Outputs are committed, so the figures, metrics and confusion matrices can be read
without installing anything or waiting for a training run.

---

## Licence

[MIT](LICENSE).

Datasets and pretrained models retain their own licences and are the property of
their respective publishers.
