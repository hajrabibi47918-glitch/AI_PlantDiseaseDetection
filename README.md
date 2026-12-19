# Plant Leaf Disease Detection Using Traditional Machine Learning

This project is a web application that identifies apple leaf conditions from uploaded images. It classifies leaves into three main categories: **Healthy, Apple Scab and Cedar Apple Rust**.

We use traditional supervised machine learning instead of deep learning. Colour and texture features are extracted from images and classified using Random Forest, SVM and KNN.

## 1. Application Features

- Upload apple leaf images (JPG/PNG).
- Select three-class or four-class classification.
- Choose Random Forest, SVM or KNN.
- View predicted disease and class probabilities.
- See Matplotlib probability charts.
- Read disease symptoms and prevention information.
- View model evaluation results and pipeline information.

## 2. Dataset

**Source:** [Plant Pathology 2020 – FGVC7 (Kaggle)](https://www.kaggle.com/competitions/plant-pathology-2020-fgvc7)

The dataset contains 1,821 labelled apple leaf images.

| Class | Images |
|---|---:|
| Healthy | 516 |
| Rust | 622 |
| Scab | 592 |
| Multiple Diseases | 91 |
| **Total** | **1,821** |

The main experiment uses three classes. Multiple Diseases is included separately in the four-class experiment because of its smaller size.

**Preprocessing:** Images are resized to 256 × 256, lightly blurred and converted into HSV, Lab and grayscale.

## 3. Methodology

We extracted 128 features from each image:

| Feature Group | Features |
|---|---:|
| HSV Colour Histogram | 48 |
| Colour Statistics | 12 |
| Lesion Colour Ratios | 4 |
| LBP Texture | 54 |
| GLCM Texture | 10 |
| **Total** | **128** |

HOG features were also tested but excluded because they reduced validation performance.

**Models Used:**
- Random Forest
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)

The dataset was divided into 70% training, 15% validation and 15% testing using stratified splitting. Models were evaluated over 10 runs using Accuracy, Precision, Recall and Macro F1-score.

## 4. Results

**Three-Class Classification**

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Random Forest | 0.716 ± 0.021 | 0.716 ± 0.022 | 0.714 ± 0.021 | 0.714 ± 0.021 |
| SVM | 0.688 ± 0.024 | 0.687 ± 0.025 | 0.688 ± 0.024 | 0.687 ± 0.025 |
| KNN | 0.612 ± 0.027 | 0.621 ± 0.025 | 0.605 ± 0.028 | 0.606 ± 0.028 |

**Four-Class Classification**

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Random Forest | 0.689 ± 0.026 | 0.577 ± 0.102 | 0.547 ± 0.023 | 0.538 ± 0.028 |
| SVM | 0.651 ± 0.020 | 0.562 ± 0.030 | 0.551 ± 0.028 | 0.554 ± 0.028 |
| KNN | 0.588 ± 0.019 | 0.558 ± 0.085 | 0.481 ± 0.018 | 0.486 ± 0.020 |

**Key Findings:**

Random Forest performed best in both experiments. Colour and texture features helped distinguish different leaf conditions. Performance decreased in the four-class experiment, mainly because the multiple_diseases class has fewer training images.

**Evaluation Graphs:**

![Three-class model comparison](report_figures/comparison_3class.png)

![Random Forest confusion matrix](report_figures/cm_final_3class.png)

![Default vs tuned Random Forest](report_figures/versions_3class.png)

## 5. Project Structure

```text
AI_PlantDiseaseDetection/
│
├── app.py
├── requirements.txt
├── README.md
│
├── src/
│   ├── feature_extractor.py
│   ├── dataset.py
│   ├── trainer.py
│   └── predictor.py
│
├── models/
├── notebooks/
├── report_figures/
└── screenshots/
```

## 6. Installation and Setup

**Requirements:** Python 3.10–3.12

```bash
git clone https://github.com/hajrabibi47918-glitch/AI_PlantDiseaseDetection.git

cd AI_PlantDiseaseDetection

python -m venv venv

venv\Scripts\activate

pip install -r requirements.txt

streamlit run app.py
```

The application opens at:

`http://localhost:8501`

**Note:** The dataset must be downloaded separately from Kaggle. The saved models use scikit-learn 1.6.1.

## 7. Retraining Models

1. Download the Plant Pathology 2020 dataset from Kaggle.
2. Open the training notebook in Kaggle.
3. Run the preprocessing, feature extraction and training cells.
4. Save the trained models and evaluation graphs.
5. Place the generated files in the project's `models/` and `report_figures/` folders.

## 8. Limitations

- Currently supports apple leaf diseases only.
- Performance depends on image quality and lighting.
- The multiple_diseases class has limited images.
- Predictions are not a replacement for expert diagnosis.
- Test sets overlap across repeated runs, so standard deviation reflects variation between splits.

We also tested the application on an apple rust leaf photo taken by us. The model predicted the class with **76.6% confidence**.

## 9. Acknowledgements and References

1. Thapa, R. et al. (2020). *The Plant Pathology Challenge 2020 Data Set to Classify Foliar Disease of Apples.* Applications in Plant Sciences, 8(9).
2. [University of Minnesota Extension – Apple Scab](https://extension.umn.edu/plant-diseases/apple-scab).
3. [University of Minnesota Extension – Cedar-Apple Rust](https://extension.umn.edu/plant-diseases/cedar-apple-rust).
4. Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research, 12.

**Libraries:** Scikit-learn, scikit-image, OpenCV, NumPy, pandas, Matplotlib, Streamlit and joblib.

**AI Assistance:** AI tools were used for understanding concepts, troubleshooting errors and improving documentation. The group reviewed and tested the project components.
