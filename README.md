# Sign Language Recognition

Real-time hand-sign recognition using MediaPipe hand landmarks and classical machine-learning models.

The project converts each hand image/frame into 21 hand landmarks (42 x/y features), normalizes them relative to the wrist landmark, and trains classifiers to recognize letters and numbers.

![Sign Language Recognition cover](images/01_cover.png)

## Preview

![Model comparison](images/02_model_comparison.png)

![Confusion matrix](images/03_confusion_matrix.png)

![Dataset and landmarks](images/04_dataset_and_landmarks.png)

## Dataset

`data/dataset.csv` contains 2,641 samples with 42 landmark features (`x1, y1, ..., x21, y21`) and one `label` column.

Labels cover 36 classes: digits `0-9` and letters `A-Z`.

## Models compared

- K-Nearest Neighbors (KNN) with scaling and grid-search tuning
- Random Forest
- Support Vector Machine (SVM) with scaling and grid-search tuning

The real-time camera demo uses the trained SVM pipeline.

## Results

Evaluated on a stratified 80/20 train/test split (529 test samples):

| Model | Test accuracy |
|---|---:|
| SVM (RBF, grid-search tuned) | **97.35%** |
| Random Forest | 92.82% |
| KNN | 85.44% |

## Project structure

```text
.
├── data/
│   └── dataset.csv
├── models/
│   └── .gitkeep
├── prepare_data.py
├── train_knn.py
├── train_random_forest.py
├── train_svm.py
├── realtime_camera.py
├── requirements.txt
└── README.md
```

Trained `.pkl` model files and demo videos are not committed to the repository. Run the training scripts to regenerate the models locally.

## How to run

Install dependencies:

```bash
pip install -r requirements.txt
```

Prepare the train/test split:

```bash
python prepare_data.py
```

Train a model:

```bash
python train_svm.py
python train_knn.py
python train_random_forest.py
```

Run the real-time camera demo after training the SVM model:

```bash
python realtime_camera.py
```

Camera controls:

- `l` = letters mode
- `n` = numbers mode
- `b` = both mode
- `q` = quit

## Notes

- Landmarks are normalized by subtracting the wrist landmark coordinates, which reduces dependence on hand position in the frame.
- The camera demo maps some similar letter signs to number meanings in numbers/both mode.
