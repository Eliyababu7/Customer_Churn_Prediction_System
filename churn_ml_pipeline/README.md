# Customer Churn Prediction — End-to-End ML Pipeline

This is a complete, portfolio-ready project showing an end-to-end ML workflow on structured data:
data → EDA → feature engineering → model training & evaluation → Streamlit app → (optional) deployment.

## Quickstart

```bash
# 1) Create & activate a virtual environment (example: venv)
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 2) Install requirements
pip install -r requirements.txt

# 3) Explore the dataset (optional): open notebooks/1_eda.ipynb

# 4) Train & evaluate
python src/train.py --config config/config.yaml

# 5) Run the Streamlit app
streamlit run app/app_streamlit.py
```

The training script saves the best model to `artifacts/model.joblib` and evaluation metrics to `artifacts/metrics.json`.
The Streamlit app lets you upload a CSV with the same schema and returns churn probabilities & labels.
