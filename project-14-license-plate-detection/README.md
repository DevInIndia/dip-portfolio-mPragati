# Project 14 — License Plate Detection and Recognition

Stage V, Computer Vision Systems.

Locating a licence plate in a photograph of a vehicle and reading the characters off
it. A Streamlit app runs the full pipeline and displays every intermediate stage, so
a failure can be traced to the step that caused it.

## Pipeline

1. **Detection** — a pretrained YOLOv11 plate detector finds the plate region.
2. **Normalisation** — the crop is upscaled 3×, bilaterally filtered, and Otsu
   thresholded. Small plates simply do not have enough pixels per character for OCR,
   so upscaling before recognition matters more than it looks like it should.
3. **Recognition** — a plate-specialised OCR model reads the characters.
4. **Format correction** — the result is checked against the Indian plate layout
   (two letters, two digits, one or two letters, four digits) and character-type
   confusions are repaired.

## Why a learned detector

The brief describes a classical route: find rectangular regions, filter them by
aspect ratio and edge density. That works on clean, front-on photographs and falls
apart on the rest — a plate at an angle is not a rectangle, and a real street scene
is full of rectangles with high edge density.

A detector trained on plates handles angle, lighting and clutter directly, so the
interesting engineering moves to the recognition stage, which is where the errors
actually are.

## Why format correction

OCR confuses characters that look alike: `0` against `O`, `1` against `I`, `8`
against `B`. On free text there is no way to resolve that, but a plate has a known
layout, so each position is known to be a letter or a digit. Applying that constraint
fixes a class of error the OCR cannot fix on its own.

The correction only applies when the string matches the expected length and shape.
Anything else is returned untouched rather than mangled into a plausible-looking
guess.

## Running it

```bash
pip install -r requirements.txt
streamlit run app.py
```

`ultralytics` and `easyocr` both pull in PyTorch, so the first install is a few
hundred megabytes.

On first run the app downloads the YOLO plate weights from Hugging Face (a few MB)
and the OCR recognition model (around 100 MB on first use). Both are cached, so later
runs start quickly. Neither is stored in this repository.

Sample vehicle photographs are in [`samples/`](samples/).

## Notes

Three OCR backends are tried in order: `fast-plate-ocr` first, since it is trained on
plates and reads the whole plate as one sequence rather than segmenting characters,
then EasyOCR, then Tesseract. Tesseract needs its engine installed separately from
the [official distribution](https://github.com/UB-Mannheim/tesseract/wiki), and on
Windows may need `tesseract_cmd` set explicitly in `app.py`.

The confidence-threshold slider controls detection: lower it when plates are missed,
raise it when false boxes appear.

Recognition accuracy still depends on plate resolution, reflections and motion blur.
The displayed crops show which of those is responsible in any given failure.
