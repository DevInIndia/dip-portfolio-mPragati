# Project 13 — Traffic Sign Recognition

Stage V, Computer Vision Systems.

Classifying German traffic signs into 43 categories, solved twice: once with a
classical hand-engineered pipeline and once with a convolutional network. Running
both is the point — the comparison is what makes the trade-off concrete.

| Notebook | Approach | Test accuracy |
|---|---|---|
| `traffic-sign-hog-svm.ipynb` | HOG descriptors + RBF SVM | 95.08% |
| `traffic-sign-cnn.ipynb` | Convolutional network | 99.94% |

Both train on the same 39,209 images across 43 classes and are evaluated on the same
held-out 20% split.

## What the gap shows

The classical pipeline reaches 95% with features that were designed rather than
learned, on a CPU, in minutes. Nearly all of its remaining errors are between signs
of identical outline — the speed-limit family shares a red circle and differs only in
its digits, and at 32×32 those strokes span very few pixels for a gradient histogram
to resolve.

The CNN closes almost exactly that gap, because it learns filters sensitive to the
fine detail HOG discards. It costs a training run and gives up interpretability in
return: the HOG visualisation shows precisely what the SVM sees, which is harder to
extract from a learned convolutional filter.

GTSRB is also heavily imbalanced, which is why the SVM uses balanced class weights.
Without them the rarer warning signs are largely absorbed into their more frequent
neighbours.

## Getting the dataset

GTSRB is roughly 300 MB across more than 50,000 files and is not stored in this
repository. The first cell of either notebook downloads it through the Kaggle API and
arranges it as `gtsrb/Train/<class_id>/`.

That requires a Kaggle API token:

1. Create one at <https://www.kaggle.com/settings> → **API** → *Create New API Token*.
2. Save the downloaded `kaggle.json` to `~/.kaggle/kaggle.json`
   (`%USERPROFILE%\.kaggle\kaggle.json` on Windows).
3. `pip install kaggle`

Without a token, download the dataset manually from
[Kaggle](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign)
and place the extracted `Train/` folder inside `gtsrb/`. The notebooks detect an
existing dataset and skip the download.

The API token is personal and is excluded from version control.

The notebooks read only `gtsrb/Train/`, splitting it 80/20 into training and test
sets internally, so the full download is needed only to train. A handful of sample
sign images covering eight classes is included in [`samples/`](samples/) for trying
the app without fetching the whole dataset.

> Sample images are taken from the GTSRB dataset (J. Stallkamp, M. Schlipsing,
> J. Salmen, C. Igel, *The German Traffic Sign Recognition Benchmark*, IJCNN 2011)
> and are included here for demonstration only.

## Running the notebooks

```bash
pip install numpy opencv-python scikit-image scikit-learn matplotlib tensorflow
jupyter lab
```

Run `traffic-sign-hog-svm.ipynb` first — the CNN notebook's final section loads the
SVM's saved model for a side-by-side comparison if it finds one.

Both notebooks cache their trained model to disk and load it instead of retraining on
later runs. The saved files are excluded from version control; deleting one forces a
fresh train. In the CNN notebook, `FORCE_RETRAIN = True` does the same.

## Running the app

A Streamlit app loads both trained models and runs them on an uploaded image so their
predictions can be compared directly.

```bash
pip install -r requirements.txt
streamlit run app.py
```

It expects `traffic_sign_svm.joblib` and `traffic_sign_cnn.keras` in this folder,
both produced by running the notebooks. The app works with only one of the two
present — it reports which models loaded and skips the other.

Preprocessing in the app mirrors each notebook's training pipeline exactly: grayscale
plus histogram equalisation plus HOG (9 orientations, 8×8 cells, 2×2 blocks) for the
SVM path, RGB scaled to 0–1 for the CNN path, both resized to 32×32. A mismatch here
is the usual cause of a model that scores well in training and poorly in use.

The CNN's output index is mapped back to a GTSRB class ID assuming training used all
43 folders in sorted order. Training on a subset instead requires editing
`CNN_CLASS_IDS` near the top of `app.py` to match the `class_ids` list the notebook
printed.
