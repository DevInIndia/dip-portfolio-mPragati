# DIP Studio — Projects 1 to 9

A Next.js and FastAPI application that runs the first nine portfolio projects on an
uploaded image. Pick a stage, pick an operation, move the sliders, press Run.

These nine projects all share the same shape: one image in, one or more images and
some numbers out. Rather than write nine near-identical notebooks, they are exposed
through a single catalog-driven interface. The backend is a registry of operations
and the frontend renders itself from whatever the backend advertises, so adding a
project means adding one Python module and nothing else.

```
dip-studio/
  backend/    FastAPI service — all image processing lives here
  frontend/   Next.js UI — builds its controls from the API catalog
```

## Quick start

Two processes, in two terminals.

### Backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

The API is then on http://localhost:8000, with the operation catalog at
`/api/catalog`.

### Frontend

```bash
cd frontend
npm install
cp .env.local.example .env.local    # only needed if the backend is not on :8000
npm run dev
```

Open http://localhost:3000.

Note that Next.js inlines `NEXT_PUBLIC_*` variables at build time, so the dev server
has to be restarted after changing `.env.local`.

## Projects

**Stage I — Fundamentals**

1. **Image Explorer** — channel separation, grayscale conversion, per-channel
   statistics and histograms.
2. **Image Enhancement Studio** — brightness and contrast, gamma correction,
   contrast stretching, histogram equalisation, CLAHE.
3. **Noise Laboratory** — Gaussian, salt-and-pepper and speckle noise against mean,
   median and Gaussian filters, scored with MSE and PSNR.

**Stage II — Image Analysis**

4. **Edge Detection Benchmark** — Roberts, Prewitt, Sobel, Laplacian and Canny,
   plus a side-by-side compare view.
5. **Fourier Transform Explorer** — magnitude spectrum, low-pass, high-pass and
   band-pass filtering with reconstruction.
6. **Morphological Operations** — erosion, dilation, opening, closing, gradient,
   top-hat and black-hat across different structuring elements.

**Stage III — Segmentation**

7. **Coin Counting System** — channel selection, illumination correction,
   thresholding, morphological cleaning, distance-transform watershed to split
   touching coins, and per-coin area, perimeter and radius.
8. **Cell Counting System** — brightness normalisation for uneven microscopy
   illumination, watershed segmentation, cell statistics, and evaluation against a
   manual count.
9. **Smart Document Scanner** — page-edge detection, four-corner contour extraction
   with shape validation, perspective correction, readability enhancement, and PDF
   export.

## Supported input

PNG, JPEG and TIFF, decoded with OpenCV alone. Grayscale, RGB, RGBA and 16-bit
inputs are all handled. The upload limit defaults to 600 MB, and images larger than
a 2000 px longest edge are downsampled before processing so the heavier operations
stay responsive. Both limits are environment variables — see
`backend/app/config.py`.

## How the registry works

Every project is a module under `backend/app/operations/`, and every operation is a
decorated function:

```python
@operation(
    id="p7.coins",
    project_order=7, project="Coin Counting System",
    name="Coin Counter",
    description="...",     # shown in the info popup
    math="...",            # the formulae behind it
    params=[Param(...)],   # sliders and selects
)
def coins(ctx: Context) -> Result:
    ...
    return Result(images=[(label, array), ...], metrics={...})
```

The decorator records everything the interface needs. `/api/catalog` serialises it,
and the frontend turns each `Param` into a control. Adding Project 10 means creating
`backend/app/operations/p10_fingerprint.py` and adding one import to
`operations/__init__.py`. The stage tab, the sidebar entry, the sliders and the info
popup all appear on their own.

## API

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Liveness check |
| `GET /api/catalog` | Stages, projects, operations and parameter definitions |
| `POST /api/process` | Multipart: `file`, `operation_id`, `params` (JSON). Returns base64 PNG images, any downloadable files, metrics and detected image info. |
