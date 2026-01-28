import streamlit as st
import pandas as pd
import joblib
import os

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(
    page_title="HR Job Analytics & Attrition Prediction",
    layout="centered"
)

st.title("HR Job Analytics & Employee Attrition Prediction")
st.write("Upload HR employee data to predict whether an employee is likely to leave.")

# -------------------------------
# Load Trained Model
# -------------------------------
MODEL_PATH = "rf_model.pickle"

if not os.path.exists(MODEL_PATH):
    st.error("❌ Model file not found. Please ensure rf_model.pickle exists in the project folder.")
    st.stop()

model = joblib.load(MODEL_PATH)

# -------------------------------
# File Upload
# -------------------------------
uploaded_file = st.file_uploader("Upload HR CSV File", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Raw Data")
    st.dataframe(df.head())

    # -------------------------------
    # PREPROCESSING (MATCH TRAINING)
    # -------------------------------

    # 1️⃣ Drop target column if present
    if "left" in df.columns:
        df = df.drop(columns=["left"])

    # 2️⃣ Rename columns to match training
    df = df.rename(columns={
        'Work_accident': 'work_accident',
        'average_montly_hours': 'average_monthly_hours',
        'time_spend_company': 'tenure',
        'Department': 'department'
    })

    # 3️⃣ Encode salary
    if "salary" in df.columns:
        salary_map = {
            "low": 0,
            "medium": 1,
            "high": 2
        }
        df["salary"] = df["salary"].map(salary_map)

    # 4️⃣ One-hot encode department
    if "department" in df.columns:
        df = pd.get_dummies(df, columns=["department"], prefix="department")

    # 5️⃣ Align features with model training
    model_features = model.best_estimator_.feature_names_in_
    df = df.reindex(columns=model_features, fill_value=0)

    st.subheader("Processed Data (Model Input)")
    st.dataframe(df.head())

    # -------------------------------
    # PREDICTION
    # -------------------------------
    if st.button("Predict Attrition"):
        predictions = model.predict(df)
        df["Prediction"] = predictions

        st.subheader("Prediction Results")
        st.dataframe(df)

        st.download_button(
            label="Download Predictions",
            data=df.to_csv(index=False),
            file_name="hr_attrition_predictions.csv",
            mime="text/csv"
        )
