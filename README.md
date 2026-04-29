# Titanic Survival Prediction – Logistic Regression Model

## Overview
This project uses the famous Titanic passenger dataset to build a **Logistic Regression** model that predicts whether a passenger survived the disaster. The notebook covers the complete machine learning pipeline:

- Data loading and exploration
- Handling missing values
- Feature selection and engineering
- One‑hot encoding and scaling
- Train‑test splitting
- Model training and hyperparameter tuning
- Evaluation with accuracy, precision, recall, F1‑score, confusion matrix, and ROC curve
- Threshold adjustment to balance precision/recall

The final model achieves **~81% accuracy** on the test set.

## Dataset
The dataset is the built‑in `titanic` dataset from the `seaborn` library. It contains 891 passenger records with the following key features:

- `survived` – target variable (0 = No, 1 = Yes)
- `pclass` – passenger class (1st, 2nd, 3rd)
- `sex` – male/female
- `age` – age in years
- `sibsp` – number of siblings/spouses aboard
- `parch` – number of parents/children aboard
- `fare` – ticket fare
- `embarked` – port of embarkation (C, Q, S)

## Requirements
Install the required Python packages:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
