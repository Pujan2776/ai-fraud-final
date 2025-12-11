# AI-Based Financial Fraud Detection System

This is a final-year BSc Computer Science project that uses machine learning to detect fraudulent financial transactions.

## The  Project Overview

The system uses a large dataset of financial transactions (from Kaggle) to build predictive models. It supports:

- Binary classification (fraud / not fraud)
- Feature engineering and threshold tuning
- A Streamlit web app for real-time predictions
- Model explainability using SHAP

## //Models Used

- Logistic Regression (baseline)
- Random Forest (main supervised model)
- XGBoost (boosting classifier)
- Isolation Forest (unsupervised anomaly detection)

## ;; Project Structure

```
app/                → Streamlit frontend app  
data/               → Raw and processed datasets  
models/             → Saved ML models (.joblib)  
notebooks/          → Development and analysis notebooks  
report/assets/      → Plots and evaluation outputs  
```

## [[]] Running the App

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

##  Author

Pujan Adhikari (University of Wolverhampton)

