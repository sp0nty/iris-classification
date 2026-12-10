# Iris Classification using Random Forest

A supervised multi-class machine learning project that classifies three species of Iris flowers (**Iris-setosa**, **Iris-versicolor**, and **Iris-virginica**) using a `RandomForestClassifier` in Python.

## Project Structure

```text
iris-classification/
├── data/
│   ├── data.csv
│   ├── train_data.csv
│   └── test_data.csv
├── iris_classification.ipynb   # Main notebook with EDA, theory, training, evaluation & interpretability
├── ml_iris.py                  # Standalone training and inference script
├── accuracy.py                 # Standalone evaluation and tree-rule script
├── requirements.txt            # Python dependencies
└── README.md
```

## Dataset

The project uses the classic Iris dataset with 4 numerical input features (in cm) and 1 categorical target label:

- **Features (`X`):** `sepallength`, `sepalwidth`, `petallength`, `petalwidth`
- **Target (`y`):** `class` (`Iris-setosa`, `Iris-versicolor`, `Iris-virginica`)

## Notebook Workflow (`iris_classification.ipynb`)

1. **Introduction & Problem Statement:** Defines the supervised multi-class classification task.
2. **Data Loading & Exploration (EDA):** Inspects data types, missing values, summary statistics, class balance, pairplots, and feature correlations.
3. **How Random Forest Works:** Explains Decision Trees, Bootstrap Aggregating (Bagging), random feature selection, and majority voting.
4. **Data Preparation & Model Training:** Splits features and target labels and fits a `RandomForestClassifier(random_state=42)`.
5. **Model Evaluation:** Evaluates performance using a classification report and an annotated confusion matrix.
6. **Model Interpretability:** Visualizes `feature_importances_` and inspects individual decision tree rules via `export_text`.
7. **Conclusion & Next Steps:** Summarizes key takeaways and future improvements.

## Key Results

- **Overall Accuracy:** **97%** (33 out of 34 test samples classified correctly).
- **Strongest Feature Correlations:** `petallength` and `petalwidth` (`0.95`), followed by `petallength` and `sepallength` (`0.86`).
- **Class Separation:** *Iris-setosa* is linearly separable from the other species, while *Iris-versicolor* and *Iris-virginica* show slight overlap.
- **Error Analysis:** The model's only error was misclassifying the single *Iris-virginica* sample in the test set as *Iris-versicolor*, highlighting the importance of inspecting a confusion matrix and classification report alongside accuracy.

## Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/sp0nty/iris-classification.git
cd iris-classification
```

### 2. Set Up a Virtual Environment & Install Dependencies
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run the Notebook
```bash
jupyter lab iris_classification.ipynb
```

## Next Steps

- Use `train_test_split(..., stratify=y)` on the full dataset to ensure balanced class representation across train and test splits.
- Apply $k$-fold cross-validation for a more robust performance estimate.
- Benchmark `RandomForestClassifier` against other classifiers such as Logistic Regression or Support Vector Machines (SVM).
