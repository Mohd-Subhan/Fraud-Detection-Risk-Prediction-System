# 🛡️ Fraud Detection & Risk Prediction System

An end-to-end Machine Learning system for detecting fraudulent
credit card transactions using XGBoost, SMOTE, and optimized
decision thresholding.

## 🚀 Project Overview

This project builds a complete fraud detection pipeline including:

- Data Understanding
- Exploratory Data Analysis
- Data Preprocessing
- Feature Scaling
- SMOTE-based Class Imbalance Handling
- Baseline Logistic Regression
- Random Forest
- XGBoost
- Hyperparameter Tuning
- Threshold Optimization
- Final Model Evaluation
- Streamlit Deployment

## 🤖 Machine Learning Model

The final model is a tuned XGBoost classifier.

Class imbalance is handled using SMOTE, and the classification
threshold is optimized to improve fraud detection performance.

## 📊 Model Performance

| Metric | Score |
|---|---:|
| Precision | 95.95% |
| Recall | 74.74% |
| F1-Score | 0.8402 |
| ROC-AUC | 0.9642 |
| PR-AUC | 0.8082 |

## 🛠️ Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Imbalanced-learn
- Matplotlib
- Seaborn
- Joblib
- Streamlit

## 🌐 Application

The Streamlit application supports:

- Single transaction prediction
- Fraud probability estimation
- Optimized threshold-based classification
- Batch CSV prediction
- Downloadable prediction results

## 📁 Project Structure

```text
Fraud-Detection-ML-Project/
├── app.py
├── requirements.txt
├── README.md
├── models/
├── data/
├── notebooks/
└── reports/