# app.py

# This is The fraud detection web app built with Streamlit..
# It uses Random Forest (and optionally Isolation Forest) to detect fraud..
import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
from pathlib import Path

# here are  paths to models (relative to project root)
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

# setup the streamlit page settings 
st.set_page_config(page_title="AI Fraud Detection System (Proto)", page_icon="🛡️")

# now lets load Random Forest model bundle from joblib
@st.cache_resource
def load_rf_bundle():
    return joblib.load(MODELS_DIR / "random_forest_bundle.joblib")

# loadins  Isolation Forest model  
@st.cache_resource
def load_iforest():
    try:
        return joblib.load(MODELS_DIR / "isolation_forest.joblib")
    except:
        return None

# Load the models
rf_bundle = load_rf_bundle()
rf_model = rf_bundle["model"]
rf_cols = rf_bundle["columns"]
rf_thr = float(rf_bundle.get("threshold", 0.30))  # default threshold
iforest = load_iforest()

#  transaction types
TYPE_OPTIONS = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]

# Preprocess input data to match training format
def to_model_space(df_in: pd.DataFrame) -> pd.DataFrame:
    df = df_in.copy()
    for col in ["oldbalanceOrg", "newbalanceOrig", "amount", "oldbalanceDest", "newbalanceDest", "step"]:
        if col not in df:
            df[col] = 0.0
    df["deltaOrig"] = df["oldbalanceOrg"] - df["newbalanceOrig"] - df["amount"]
    df["deltaDest"] = df["newbalanceDest"] - df["oldbalanceDest"] - df["amount"]
    if "type" not in df:
        df["type"] = "PAYMENT"
    df = pd.get_dummies(df, columns=["type"], drop_first=False)
    df = df.reindex(columns=rf_cols, fill_value=0)
    return df

#  predicting  using Random Forest
def predict_rf(df_ms: pd.DataFrame):
    probs = rf_model.predict_proba(df_ms)[:, 1]
    preds = (probs >= rf_thr).astype(int)
    return probs, preds

# Anomaly score using Isolation Forest (Hybrid mode)
def score_if(df_ms: pd.DataFrame, quantile: float = 0.896):
    if iforest is None:
        return None, None, None
    raw = iforest.score_samples(df_ms)
    anom = -raw
    thr = float(np.quantile(anom, quantile))
    flags = (anom >= thr).astype(int)
    return anom, thr, flags

#  Show top contributing features
def tiny_why(sample_row: pd.Series, k=5):
    nz = sample_row[sample_row != 0].abs().sort_values(ascending=False)
    return nz.head(k).to_dict()

# ================================
# 🖥️ Streamlit App Interface
# ================================

st.title("🛡️ AI Fraud Detection — Student Demo App")
st.caption("Choose prediction mode below:")

# --- Sidebar ---
mode = st.sidebar.radio("Choose Mode", ["RF only", "Hybrid (RF ∪ IF)"])
if_q = st.sidebar.slider("IF Quantile (Hybrid only)", 0.80, 0.995, 0.896, 0.001) if mode != "RF only" else None
st.sidebar.markdown(f"**RF Threshold:** {rf_thr:.2f}")
st.sidebar.markdown("---")
st.sidebar.markdown("📁 **Model Check**")
st.sidebar.write("RF model:", (MODELS_DIR / "random_forest_bundle.joblib").exists())
st.sidebar.write("IF model:", (MODELS_DIR / "isolation_forest.joblib").exists())

# --- Single Transaction Prediction ---
st.subheader("🔎 Try One Transaction")

c1, c2, c3 = st.columns(3)
with c1:
    step = st.number_input("Step (hour)", min_value=0, value=1)
    ttype = st.selectbox("Transaction Type", TYPE_OPTIONS)
    amount = st.number_input("Amount", min_value=0.0, value=100.0)
with c2:
    old_org = st.number_input("Sender's Old Balance", min_value=0.0, value=500.0)
    new_org = st.number_input("Sender's New Balance", min_value=0.0, value=400.0)
with c3:
    old_dst = st.number_input("Receiver's Old Balance", min_value=0.0, value=0.0)
    new_dst = st.number_input("Receiver's New Balance", min_value=0.0, value=100.0)

if st.button("// PREDIT //"):
    sample = pd.DataFrame({
        "step": [step], "type": [ttype], "amount": [amount],
        "oldbalanceOrg": [old_org], "newbalanceOrig": [new_org],
        "oldbalanceDest": [old_dst], "newbalanceDest": [new_dst]
    })
    Xs = to_model_space(sample)
    rf_prob, rf_pred = predict_rf(Xs)
    rf_prob, rf_pred = float(rf_prob[0]), int(rf_pred[0])

    if mode == "RF only" or iforest is None:
        st.write(f"🧠 RF Probability: **{rf_prob:.3f}** (Threshold: {rf_thr})")
        st.write("✅ Prediction:", "⚠️ FRAUD" if rf_pred else "✔️ OK")
    else:
        anom, thr, if_flags = score_if(Xs, if_q)
        union = 1 if (rf_pred == 1 or int(if_flags[0]) == 1) else 0
        st.write(f"RF: {rf_prob:.3f} | IF Score: {anom[0]:.3f} (IF Thr: {thr:.3f})")
        st.write("✅ Final Prediction:", "⚠️ FRAUD" if union else "✔️ OK")

    st.caption("🔍 Top contributing features")
    st.json(tiny_why(Xs.iloc[0], 5))

# --- Sample CSV Download ---
st.subheader("📁 Try a Sample File")
sample_csv = pd.DataFrame({
    "step": [1, 2],
    "type": ["PAYMENT", "TRANSFER"],
    "amount": [100.0, 2500.0],
    "oldbalanceOrg": [500.0, 2000.0],
    "newbalanceOrig": [400.0, 500.0],
    "oldbalanceDest": [0.0, 0.0],
    "newbalanceDest": [100.0, 2500.0]
})
st.download_button(
    label="📥 Download Sample CSV",
    data=sample_csv.to_csv(index=False).encode("utf-8"),
    file_name="sample_transactions.csv",
    mime="text/csv"
)

# --- Batch Prediction ---
st.subheader("📄 Upload CSV for Batch Prediction")
uploaded = st.file_uploader("Upload CSV file", type=["csv"])
if uploaded:
    try:
        raw = pd.read_csv(uploaded)
        Xb = to_model_space(raw)
        rf_probs, rf_preds = predict_rf(Xb)

        if mode == "RF only" or iforest is None:
            out = raw.copy()
            out["rf_probability"] = rf_probs
            out["prediction"] = rf_preds
        else:
            anom, thr, if_flags = score_if(Xb, if_q)
            union = ((rf_preds == 1) | (if_flags == 1)).astype(int)
            out = raw.copy()
            out["rf_probability"] = rf_probs
            out["if_score"] = anom
            out["prediction"] = union

        st.write("🔍 Predictions Preview")
        st.dataframe(out.head())

        st.download_button(
            "📥 Download Predictions CSV",
            data=out.to_csv(index=False).encode("utf-8"),
            file_name="fraud_predictions.csv",
            mime="text/csv"
        )
    except Exception as e:
        st.error(f"❌ Error while processing file: {e}")