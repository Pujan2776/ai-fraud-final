# app/app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

# Resolve paths relative to the project root (…/ai-financial-fraud-detection)
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"


st.set_page_config(page_title="AI Fraud Detection (Student Build)", page_icon="🛡️")

@st.cache_resource
def load_rf_bundle():
    return joblib.load(MODELS_DIR / "random_forest_bundle.joblib")

@st.cache_resource
def load_iforest():
    try:
        return joblib.load(MODELS_DIR / "isolation_forest.joblib")
    except Exception:
        return None


rf_bundle = load_rf_bundle()
rf_model = rf_bundle["model"]
rf_cols  = rf_bundle["columns"]
rf_thr   = float(rf_bundle.get("threshold", 0.5))
iforest  = load_iforest()

TYPE_OPTIONS = ["PAYMENT","TRANSFER","CASH_OUT","DEBIT","CASH_IN"]

def to_model_space(df_in: pd.DataFrame) -> pd.DataFrame:
    df = df_in.copy()
    for c in ["oldbalanceOrg","newbalanceOrig","amount","oldbalanceDest","newbalanceDest","step"]:
        if c not in df: df[c] = 0.0
    if "deltaOrig" not in df:
        df["deltaOrig"] = df["oldbalanceOrg"] - df["newbalanceOrig"] - df["amount"]
    if "deltaDest" not in df:
        df["deltaDest"] = df["newbalanceDest"] - df["oldbalanceDest"] - df["amount"]
    if "type" not in df: df["type"] = "PAYMENT"
    onehot = pd.get_dummies(df, columns=["type"], drop_first=False)
    onehot = onehot.reindex(columns=rf_cols, fill_value=0)
    return onehot

def predict_rf(df_ms: pd.DataFrame):
    probs = rf_model.predict_proba(df_ms)[:, 1]
    preds = (probs >= rf_thr).astype(int)
    return probs, preds

def score_if(df_ms: pd.DataFrame, quantile: float = 0.896):
    if iforest is None:
        return None, None, None
    raw = iforest.score_samples(df_ms)   # higher = more normal
    anom = -raw                          # invert
    thr  = float(np.quantile(anom, quantile))
    flags = (anom >= thr).astype(int)
    return anom, thr, flags

def tiny_why(sample_row: pd.Series, k=5):
    nz = sample_row[sample_row != 0].abs().sort_values(ascending=False)
    return nz.head(k).to_dict()

st.title("🛡️ AI Fraud Detection — Student Demo")
st.caption("Mode: **RF only** (clean alerts) or **Hybrid (RF ∪ IF)** for higher recall but more alerts.")

mode = st.sidebar.radio("Mode", ["RF only", "Hybrid (RF ∪ IF)"])
if_q = st.sidebar.slider("IF quantile (hybrid only)", 0.80, 0.995, 0.896, 0.001) if mode != "RF only" else None
st.sidebar.markdown(f"**RF threshold:** {rf_thr:.2f}")

# --- DEBUG: show where the app is looking for models ---
st.sidebar.write("Models dir:", str(MODELS_DIR))
st.sidebar.write("RF bundle exists:", (MODELS_DIR / "random_forest_bundle.joblib").exists())
st.sidebar.write("IF model exists:", (MODELS_DIR / "isolation_forest.joblib").exists())


st.subheader("🔎 Single Transaction")
c1, c2, c3 = st.columns(3)
with c1:
    step = st.number_input("Step (hour)", min_value=0, value=1)
    ttype = st.selectbox("Type", TYPE_OPTIONS, index=0)
    amount = st.number_input("Amount", min_value=0.0, value=100.0)
with c2:
    old_org = st.number_input("Old Balance (Sender)", min_value=0.0, value=500.0)
    new_org = st.number_input("New Balance (Sender)", min_value=0.0, value=400.0)
with c3:
    old_dst = st.number_input("Old Balance (Receiver)", min_value=0.0, value=0.0)
    new_dst = st.number_input("New Balance (Receiver)", min_value=0.0, value=100.0)

if st.button("Predict single"):
    sample = pd.DataFrame({
        "step":[step], "type":[ttype], "amount":[amount],
        "oldbalanceOrg":[old_org], "newbalanceOrig":[new_org],
        "oldbalanceDest":[old_dst], "newbalanceDest":[new_dst],
    })
    Xs = to_model_space(sample)
    rf_prob, rf_pred = predict_rf(Xs)
    rf_prob, rf_pred = float(rf_prob[0]), int(rf_pred[0])

    if mode == "RF only" or iforest is None:
        st.write(f"**RF probability:** {rf_prob:.3f} (threshold {rf_thr:.2f})")
        st.write("**Decision:** ", "⚠️ FRAUD" if rf_pred==1 else "✅ OK")
    else:
        anom, thr, if_flags = score_if(Xs, if_q)
        union = 1 if (rf_pred==1 or int(if_flags[0])==1) else 0
        st.write(f"**RF prob:** {rf_prob:.3f} (thr {rf_thr:.2f})  |  **IF score:** {anom[0]:.3f} (thr {thr:.3f})")
        st.write("**Decision (RF ∪ IF):** ", "⚠️ FRAUD" if union==1 else "✅ OK")

    st.caption("Why flagged (heuristic): top non-zero features")
    st.json(tiny_why(Xs.iloc[0], 5))

st.subheader("📄 Batch CSV Prediction")
st.caption("Columns: step,type,amount,oldbalanceOrg,newbalanceOrig,oldbalanceDest,newbalanceDest (deltas auto).")
up = st.file_uploader("Upload CSV", type=["csv"])
if up is not None:
    try:
        raw = pd.read_csv(up)
        Xb = to_model_space(raw)
        rf_probs, rf_preds = predict_rf(Xb)

        if mode == "RF only" or iforest is None:
            out = raw.copy()
            out["rf_probability"] = rf_probs
            out["prediction"] = rf_preds
        else:
            anom, thr, if_flags = score_if(Xb, if_q)
            union = ((rf_preds==1) | (if_flags==1)).astype(int)
            out = raw.copy()
            out["rf_probability"] = rf_probs
            out["if_score"] = anom
            out["prediction"] = union

        st.write("Preview:", out.head())
        st.download_button(
            "Download predictions CSV",
            data=out.to_csv(index=False).encode("utf-8"),
            file_name="predictions.csv",
            mime="text/csv"
        )
    except Exception as e:
        st.error(f"Failed to process CSV: {e}")

