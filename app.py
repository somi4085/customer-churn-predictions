import streamlit as st
import pandas as pd
import pickle
import shap
import matplotlib.pyplot as plt

st.set_page_config(page_title="Churn Risk Dashboard", layout="wide")
st.title("Customer Churn Risk Dashboard")

MODEL_PATH = "models/churn_model.pkl"


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


pipeline = load_model()

uploaded = st.file_uploader("Upload customer CSV", type="csv")

if uploaded:
    df_new = pd.read_csv(uploaded)

    df_clean = df_new.copy()
    if "Churn" in df_clean.columns:
        df_clean = df_clean.drop("Churn", axis=1)
    if "customerID" in df_clean.columns:
        ids = df_clean["customerID"]
        df_clean = df_clean.drop("customerID", axis=1)
    else:
        ids = pd.Series(range(len(df_clean)))

    if "TotalCharges" in df_clean.columns:
        df_clean["TotalCharges"] = pd.to_numeric(df_clean["TotalCharges"], errors="coerce")
        df_clean["TotalCharges"] = df_clean["TotalCharges"].fillna(df_clean["TotalCharges"].median())

    probs = pipeline.predict_proba(df_clean)[:, 1]
    df_new["churn_risk"] = probs
    df_new["risk_label"] = pd.cut(
        probs, bins=[0, 0.4, 0.7, 1.0], labels=["Low", "Medium", "High"]
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Total customers", len(df_new))
    col2.metric("High risk", int((df_new["risk_label"] == "High").sum()))
    col3.metric("Avg churn probability", f"{probs.mean():.1%}")

    st.subheader("High-risk customers")
    high_risk = df_new[df_new["risk_label"] == "High"].sort_values(
        "churn_risk", ascending=False
    )
    display_cols = [c for c in ["churn_risk", "Contract", "tenure", "MonthlyCharges"] if c in df_new.columns]
    st.dataframe(high_risk[display_cols] if display_cols else high_risk)

    if len(high_risk) > 0:
        st.subheader("Explain a customer's risk")
        idx = st.selectbox("Select customer row", high_risk.index)

        preprocessor = pipeline.named_steps["preprocessor"]
        xgb_model    = pipeline.named_steps["model"]

        row_transformed = preprocessor.transform(df_clean.loc[[idx]])
        feature_names   = preprocessor.get_feature_names_out()

        explainer = shap.TreeExplainer(xgb_model)
        sv = explainer.shap_values(row_transformed)

        fig, ax = plt.subplots()
        shap.waterfall_plot(
            shap.Explanation(
                values=sv[0],
                base_values=explainer.expected_value,
                data=row_transformed[0],
                feature_names=feature_names,
            ),
            show=False,
        )
        st.pyplot(fig)
else:
    st.info("Upload a CSV of customers to see churn risk predictions.")