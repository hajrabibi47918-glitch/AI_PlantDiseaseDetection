# Apple Leaf Disease Detection Using Traditional Machine Learning

Final project for **CIS-315 Introduction to Artificial Intelligence**.

**Group members:** [FILL: Name 1 (Roll No.)], [FILL: Name 2 (Roll No.)]
**Semester:** [FILL]

A web application that takes a photo of an apple leaf and predicts whether it is **healthy**, has **apple scab**, or has **cedar apple rust**. The project uses **supervised machine learning without deep learning**: we extract colour and texture features from each image ourselves and train classical classifiers (Random Forest, SVM, KNN).

---

## Table of contents

1. [Features of the application](#features-of-the-application)
2. [Dataset](#dataset)
3. [Method](#method)
4. [Results](#results)
5. [Project structure](#project-structure)
6. [Setup and run](#setup-and-run)
7. [Retraining the models](#retraining-the-models)
8. [Limitations](#limitations)
9. [Acknowledgements and references](#acknowledgements-and-references)

---

## Features of the application

- Upload a JPG or PNG photo of an apple leaf.
- Choose three classes (healthy, rust, scab) or four classes (adds "multiple diseases").
- Choose the algorithm: Random Forest, SVM or KNN.
- See the predicted disease, the model's confidence, and a Matplotlib chart of the probability for each class.
- Read symptom and prevention notes for the predicted condition.
- A warning is shown when the model's confidence is low.
- Extra tabs show the evaluation results and explain the pipeline.

### Screenshots

*[FILL: add your screenshots to a `screenshots/` folder and uncomment these lines]*

<!--
![Input screen](screenshots/input.png)
![Prediction result](screenshots/result.png)
![Model performance tab](screenshots/performance.png)
-->

---

## Dataset

**Plant Pathology 2020 - FGVC7** (Kaggle), released with: Thapa et al., "The Plant Pathology Challenge 2020 data set to classify foliar disease of apples", *Applications in Plant Sciences*, 2020.

- 1,821 labelled photos of apple leaves taken in real orchards (varied lighting, angles and backgrounds).
- Classes: healthy, rust, scab, multiple diseases.
- **Main experiment:** three classes (healthy, rust, scab). The "multiple diseases" class has only 91 images, so it is tested separately as a four-class extension.
- The dataset is **not included in this repository**. Download it from the Kaggle competition page "Plant Pathology 2020 - FGVC7" and follow the competition's terms.

**Data cleaning.** All images were audited before training: [FILL: unreadable files], [FILL: exact-duplicate handling], [FILL: images removed after visual inspection and the reason, or "none"]. Removed image ids are listed in `report_figures/removed_images.csv`. Only exact duplicates were checked, not near-duplicates.

**Split.** Stratified 70% train / 15% validation / 15% test.

---

## Method

**Problem type:** supervised multi-class classification (every training image has a known label).

**Preprocessing:** resize to 256x256, 3x3 Gaussian blur, conversion to HSV, Lab and grayscale.

**Features (128 per image):**

| Feature group | Count | What it captures |
| --- | --- | --- |
| HSV colour histogram (16 bins x 3) | 48 | Distribution of colours |
| Colour statistics (mean and std of HSV and Lab channels) | 12 | Overall colour level and variation |
| Lesion-colour ratios | 4 | Fraction of green, yellow-orange, brown and very dark pixels |
| Multi-scale uniform LBP | 54 | Surface texture and spot patterns |
| GLCM texture properties | 10 | Contrast, homogeneity, energy and related measures |

A coarse HOG (edge) feature group was tested and **excluded**, because it lowered the validation score of all three models.

**Models:** Random Forest (main model), SVM (RBF kernel) and KNN, all trained on the same features.

**Tuning:** Random Forest parameters (`class_weight`, `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`) were tuned one at a time over [FILL: 10] random splits on validation data, choosing the simplest value within one standard deviation of the best mean validation F1. Final parameters: [FILL: from `report_figures/final_params.json`]. SVM and KNN were tuned by 3-fold cross-validated grid search on the training data only.

**Architecture:**

```
Leaf image -> Preprocessing -> Feature extraction (128 features) -> Scaler (SVM/KNN)
           -> Model (Random Forest / SVM / KNN) -> Prediction + class probabilities -> Streamlit interface
```

The backend is object-oriented:

| Class | File | Role |
| --- | --- | --- |
| `FeatureExtractor` | `src/feature_extractor.py` | Preprocessing and feature extraction |
| `DatasetLoader` | `src/dataset.py` | Reads labels, builds stratified splits |
| `ModelTrainer` | `src/trainer.py` | Tuning, repeated runs and metrics |
| `DiseasePredictor` | `src/predictor.py` | Loads a saved model and predicts for one image |

---

## Results

Each experiment was repeated for [FILL: 10] runs. Every run uses a different random stratified 70/15/15 split, retrains the models and evaluates on that run's test set. Values are **mean +/- standard deviation**. Precision, Recall and F1 are macro-averaged.

**Three classes (main experiment):**

| Model | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Random Forest | [FILL] | [FILL] | [FILL] | [FILL] |
| SVM | [FILL] | [FILL] | [FILL] | [FILL] |
| KNN | [FILL] | [FILL] | [FILL] | [FILL] |

**Four classes (extension):**

| Model | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Random Forest | [FILL] | [FILL] | [FILL] | [FILL] |
| SVM | [FILL] | [FILL] | [FILL] | [FILL] |
| KNN | [FILL] | [FILL] | [FILL] | [FILL] |

**Charts** (generated by the notebook, stored in `report_figures/`):

![Model comparison, three classes](report_figures/comparison_3class.png)
![Confusion matrix, final Random Forest](report_figures/cm_final_3class.png)
![Default vs tuned Random Forest](report_figures/versions_3class.png)

Key findings: [FILL: 3 to 4 sentences in your own words, for example which model was best, how much feature engineering helped, and why the four-class macro-F1 is lower].

---

## Project structure

```
plant-disease-detection/
|-- app.py                  # Streamlit web application
|-- requirements.txt
|-- README.md
|-- src/
|   |-- feature_extractor.py
|   |-- dataset.py
|   |-- trainer.py
|   `-- predictor.py
|-- models/                 # saved models (3class_*.pkl, 4class_*.pkl) and config files
|-- notebooks/              # training and evaluation notebook (Kaggle)
|-- report_figures/         # charts and result tables
`-- screenshots/            # application screenshots
```

---

## Setup and run

Requires Python 3.10 to 3.12.

```bash
git clone https://github.com/[FILL: YOUR_USERNAME]/plant-disease-detection.git
cd plant-disease-detection

python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`. The saved models were trained with scikit-learn 1.6.1, so keep that version (it is pinned in `requirements.txt`).

---

## Retraining the models

1. Create a Kaggle notebook and attach the "Plant Pathology 2020 - FGVC7" competition data.
2. Upload or paste the files from `src/` and open `notebooks/[FILL: notebook file name].ipynb`.
3. Run all cells. The notebook audits and cleans the data, extracts features, runs the experiments and saves the models and figures.
4. Copy the generated `models/` and `report_figures/` folders into this project.

---

## Limitations

- About 1,800 images and a single crop (apple).
- Real field photos are harder for handcrafted features than clean laboratory images, so accuracy is moderate.
- Model confidence is an estimate, not a guarantee. Always confirm a diagnosis with an expert before treating a crop.
- The "multiple diseases" class is too small for reliable results.
- Test sets overlap between runs, so the standard deviation shows sensitivity to the split rather than a formal confidence interval.
- Tested on [FILL: number] leaf photos we took ourselves, with [FILL: result].

---

## Acknowledgements and references

- Dataset: Thapa, R., Zhang, K., Snavely, N., Belongie, S., Khan, A. (2020). *The Plant Pathology Challenge 2020 data set to classify foliar disease of apples.* Applications in Plant Sciences.
- Libraries: scikit-learn, scikit-image, OpenCV, NumPy, pandas, Matplotlib, Streamlit, joblib.
- Symptom and prevention text checked against: [FILL: your source].
- AI assistance: [FILL: describe how AI tools were used, as agreed with your instructor].
