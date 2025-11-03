import streamlit as st
import pandas as pd
import joblib
import json
import matplotlib.pyplot as plt
from pathlib import Path

st.set_page_config(page_title="Churn Predictor", page_icon="📉", layout="wide")
st.title("📉 Customer Churn Prediction")

model_path = Path("artifacts/model.joblib")
schema_path = Path("artifacts/feature_schema.json")

if not model_path.exists():
    st.warning("Model not found. Please run the training step first to generate artifacts/model.joblib.")
else:
    model = joblib.load(model_path)
    with open(schema_path, "r") as f:
        schema = json.load(f)

    st.sidebar.header("Sample Data")
    if st.sidebar.button("Load Sample (first 200 rows)"):
        df_sample = pd.read_csv("data/raw/telecom_churn_synthetic.csv").head(200)
        st.dataframe(df_sample)

    st.write("Upload a CSV with the following columns:")
    st.code(", ".join(schema["all_features"]))

    file = st.file_uploader("Upload CSV", type=["csv"])
    if file is not None:
        df = pd.read_csv(file)

        # === 1) Add engineered features FIRST (same logic as training) ===
        if "tenure" in df.columns:
            df["tenure_group"] = pd.cut(
                df["tenure"],
                bins=[0, 12, 24, 48, 72],
                labels=["<1yr", "1-2yrs", "2-4yrs", "4-6yrs"]
            )

        if "TotalCharges" in df.columns and "tenure" in df.columns:
            # ensure numeric (some datasets have blanks/strings)
            df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
            df["charges_per_tenure"] = df["TotalCharges"] / (df["tenure"] + 1)

        if "Contract" in df.columns:
            df["is_long_contract"] = df["Contract"].apply(
                lambda x: 1 if "year" in str(x).lower() else 0
            )
        # =================================================================

        # === 2) NOW check that all expected features exist ===
        missing = [c for c in schema["all_features"] if c not in df.columns]
        if missing:
            st.error(f"Missing required columns: {missing}")
        else:
            # optional: order columns to schema order (helps avoid surprises)
            df = df[schema["all_features"]]

            proba = model.predict_proba(df)[:, 1]
            pred = (proba >= 0.5).astype(int)

            out = df.copy()
            out["churn_probability"] = proba
            out["churn_pred"] = pred

            # === Summary & Charts ===
            st.subheader("Summary")

            # Counts
            churn_counts = out["churn_pred"].value_counts().reindex([0, 1], fill_value=0)
            nonchurn = int(churn_counts[0])
            churn = int(churn_counts[1])

            # KPIs
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Predicted churners (Yes)", churn)
            with c2:
                st.metric("Predicted non-churners (No)", nonchurn)
            with c3:
                st.metric("Average churn probability", f"{out['churn_probability'].mean():.2%}")

            # Bar chart
            st.write("**Distribution**")
            fig1, ax1 = plt.subplots()
            ax1.bar(["No", "Yes"], [nonchurn, churn])
            ax1.set_xlabel("Churn")
            ax1.set_ylabel("Count")
            ax1.set_title("Predicted Churn vs Non-Churn (Bar)")
            st.pyplot(fig1)

            # Pie chart
            fig2, ax2 = plt.subplots()
            ax2.pie([nonchurn, churn], labels=["No", "Yes"], autopct="%1.1f%%", startangle=90)
            ax2.axis("equal")
            ax2.set_title("Predicted Churn Share (Pie)")
            st.pyplot(fig2)
            # === End summary ===


            st.success("Predictions computed!")
            st.dataframe(out.head(50))

            csv_bytes = out.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download predictions as CSV",
                data=csv_bytes,
                file_name="predictions.csv"
            )
