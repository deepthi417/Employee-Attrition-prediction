import streamlit as st
import pickle
import pandas as pd

# =====================================================
# REQUIRED FOR PICKLE LOADING
# =====================================================
def feature_engineering(X):

    X = X.copy()

    X["income_per_year"] = (
        X["monthly_income"] /
        (X["years_at_company"] + 1)
    )

    X["promotion_rate"] = (
        (X["number_of_promotions"] + 1) /
        (X["years_at_company"] + 1)
    )

    X["salary_growth_balance"] = (
        X["monthly_income"] /
        (X["job_level"] + 1)
    )

    X["stress_score"] = (
        (X["overtime"] + 1)
        * (6 - X["work_life_balance"])
        * (X["distance_from_home"] + 1)
    )

    X["employee_satisfaction_index"] = (
        X["job_satisfaction"] * 0.5
        + X["work_life_balance"] * 0.3
        + X["performance_rating"] * 0.2
    )

    X["tenure_ratio"] = (
        X["company_tenure"] /
        (X["years_at_company"] + 1)
    )

    return X


# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="Employee Attrition Prediction",
    page_icon="👨‍💼",
    layout="wide"
)

st.title("👨‍💼 Employee Attrition Prediction System")
st.write("Enter employee details and click Predict.")

# =====================================================
# LOAD MODEL
# =====================================================
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# =====================================================
# INPUTS
# =====================================================
col1, col2 = st.columns(2)

with col1:

    monthly_income = st.number_input(
        "Monthly Income",
        min_value=1000.0,
        value=50000.0
    )

    years_at_company = st.number_input(
        "Years At Company",
        min_value=0,
        value=5
    )

    number_of_promotions = st.number_input(
        "Number Of Promotions",
        min_value=0,
        value=0
    )

    distance_from_home = st.number_input(
        "Distance From Home",
        min_value=0,
        value=10
    )

    company_tenure = st.number_input(
        "Company Tenure",
        min_value=0,
        value=10
    )

with col2:

    job_level = st.number_input(
        "Job Level",
        min_value=0,
        value=1
    )

    overtime = st.selectbox(
        "Overtime",
        [0, 1]
    )

    work_life_balance = st.slider(
        "Work Life Balance",
        0,
        4,
        2
    )

    job_satisfaction = st.slider(
        "Job Satisfaction",
        0,
        4,
        2
    )

    performance_rating = st.slider(
        "Performance Rating",
        0,
        5,
        3
    )

# =====================================================
# DATAFRAME
# =====================================================
input_df = pd.DataFrame({
    "monthly_income": [monthly_income],
    "years_at_company": [years_at_company],
    "number_of_promotions": [number_of_promotions],
    "job_level": [job_level],
    "overtime": [overtime],
    "work_life_balance": [work_life_balance],
    "distance_from_home": [distance_from_home],
    "job_satisfaction": [job_satisfaction],
    "performance_rating": [performance_rating],
    "company_tenure": [company_tenure]
})

# =====================================================
# PREDICTION
# =====================================================
if st.button("Predict Attrition"):

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error(
            f"⚠️ Employee likely to leave\n\n"
            f"Probability: {probability[1]:.2%}"
        )
    else:
        st.success(
            f"✅ Employee likely to stay\n\n"
            f"Probability: {probability[0]:.2%}"
        )

    st.subheader("Input Data")
    st.dataframe(input_df)