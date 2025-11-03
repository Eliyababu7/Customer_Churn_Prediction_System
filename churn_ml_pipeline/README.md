# 📉 Customer Churn Prediction System

An end-to-end **Machine Learning project** that predicts customer churn using telecom data.  
It includes full data preprocessing, model training, SMOTE balancing, and a beautiful **Streamlit dashboard**.

---

## 🚀 Features
 Data preprocessing (imputation, scaling, encoding)
 Class imbalance handled with **SMOTE**
 Models used: Logistic Regression, Random Forest, XGBoost
 Auto feature engineering:
   `charges_per_tenure`
   `is_long_contract`
   `tenure_group`
 Visual reports: ROC Curve, Confusion Matrix, Feature Importance
 Interactive **Streamlit web app**

---

## 📊 Model Performance (Best Model: Logistic Regression)
| Metric | Score |
|---------|-------|
| ROC-AUC | **0.702** |
| Accuracy | **65.8%** |
| Precision | 0.67 |
| Recall | 0.66 |
| F1-Score | 0.66 |

📈 Model Performance


🧠 Models Compared

  Logistic Regression ✅ (best performer)
  Random Forest
  XGBoost

## 🧩 Folder Structure
Customer_Churn_Prediction_System/
│
├── app/ → Streamlit dashboard
├── src/ → Training scripts
├── config/ → Config file (YAML)
├── data/raw/ → Dataset samples
├── artifacts/ → Model, metrics, schema
├── reports/ → Visual reports (ROC, Confusion Matrix)
└── requirements.txt → Dependencies


## 💻 How to Run Locally
bash
# 1. Create virtual environment
python -m venv .venv
.venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train model (optional, only if retraining)
python -m src.train --config config/config.yaml

# 4. Run the Streamlit dashboard
python -m streamlit run app/app_streamlit.py

📈 Sample Output
<img width="1031" height="821" alt="Pridicted_Church_share_(Pie)" src="https://github.com/user-attachments/assets/e1fe7d15-92b7-4165-99a8-e52f455565d8" />

🧠 Tech Stack

  Python 3.11
  
  Pandas, NumPy, Scikit-learn, XGBoost
  
  Imbalanced-learn (SMOTE)
  
  Matplotlib, Streamlit

  💡 Key Features

  ✅ SMOTE balancing for imbalanced data
  ✅ End-to-End ML pipeline (Data → Model → App)
  ✅ ROC-AUC & Confusion Matrix visualizations
  ✅ Downloadable CSV predictions
  ✅ Interactive dashboard via Streamlit

  ✨ Author

  Eliya Babu Yallamelli
  MSc Data Science & AI – University of Liverpool
  GitHub: Eliyababu7


  🖥️ Streamlit App Preview
  ![App Preview](screenshots/Summary.png)
  ![App Summary](screenshots/Pridicted_Church_share_(Pie).png)
  ![App Preview](screenshots/Pridicted_churn_vs_Non-Churn_(Bar).png)
