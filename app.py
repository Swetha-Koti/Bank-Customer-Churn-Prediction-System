import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ---------------------------
# Page Configuration
# ---------------------------
st.set_page_config(
    page_title="Bank Customer Churn Prediction",
    page_icon="🏦",
    layout="wide"
)

# ---------------------------
# Load Model
# ---------------------------
model = joblib.load("bank_churn_model.pkl")

# ---------------------------
# Sidebar
# ---------------------------
st.sidebar.image("https://img.icons8.com/color/96/bank-building.png", width=90)

st.sidebar.title("🏦 Bank Analytics")

st.sidebar.markdown("""
### About

Predict whether a customer is likely to leave the bank based on customer information.

**Technology Used**
- Python
- Streamlit
- Scikit-Learn
- Random Forest
""")

st.sidebar.markdown("---")

st.sidebar.success("Model Loaded Successfully")

# ---------------------------
# Title
# ---------------------------
st.title("🏦 Bank Customer Churn Prediction Dashboard")

st.write(
"""
This application predicts whether a customer is likely to **leave the bank** based on
their personal and financial information.
"""
)

st.markdown("---")

# ---------------------------
# Input Columns
# ---------------------------

left,right = st.columns(2)

with left:

    credit_score = st.slider("Credit Score",350,850,650)

    geography = st.selectbox(
        "Geography",
        ["France","Germany","Spain"]
    )

    gender = st.selectbox(
        "Gender",
        ["Female","Male"]
    )

    age = st.slider("Age",18,92,35)

    tenure = st.slider("Tenure",0,10,5)

with right:

    balance = st.number_input(
        "Balance",
        min_value=0.0,
        value=50000.0
    )

    products = st.selectbox(
        "Number of Products",
        [1,2,3,4]
    )

    card = st.selectbox(
        "Has Credit Card",
        ["Yes","No"]
    )

    active = st.selectbox(
        "Active Member",
        ["Yes","No"]
    )

    salary = st.number_input(
        "Estimated Salary",
        min_value=0.0,
        value=100000.0
    )

# ---------------------------
# Encoding
# ---------------------------

geo = {
    "France":0,
    "Germany":1,
    "Spain":2
}

gen = {
    "Female":0,
    "Male":1
}

card = 1 if card=="Yes" else 0
active = 1 if active=="Yes" else 0

# ---------------------------
# Prediction Button
# ---------------------------

if st.button("🔍 Predict Customer Churn"):

    input_data = pd.DataFrame({
        "CreditScore":[credit_score],
        "Geography":[geo[geography]],
        "Gender":[gen[gender]],
        "Age":[age],
        "Tenure":[tenure],
        "Balance":[balance],
        "NumOfProducts":[products],
        "HasCrCard":[card],
        "IsActiveMember":[active],
        "EstimatedSalary":[salary]
    })

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0][1]

    st.markdown("---")

    st.subheader("Prediction Result")

    if prediction==1:

        st.error("⚠ Customer is likely to CHURN")

    else:

        st.success("✅ Customer is likely to STAY")

    st.metric(
        "Churn Probability",
        f"{probability*100:.2f}%"
    )

    st.progress(float(probability))

    st.markdown("---")

    st.subheader("Customer Summary")

    summary = pd.DataFrame({
        "Feature":input_data.columns,
        "Value":input_data.iloc[0]
    })

    st.dataframe(summary,use_container_width=True)

    st.markdown("---")

    st.subheader("Business Recommendation")

    if probability>0.80:

        st.error("""
High Risk Customer

• Offer premium discounts

• Relationship manager follow-up

• Personalized offers

• Reduce service charges
""")

    elif probability>0.50:

        st.warning("""
Medium Risk Customer

• Offer cashback

• Promote loyalty program

• Recommend better banking plans
""")

    else:

        st.success("""
Low Risk Customer

• Customer is satisfied

• Continue engagement

• Offer investment products
""")

    st.markdown("---")

    csv = summary.to_csv(index=False).encode("utf-8")

    st.download_button(
        "📥 Download Customer Report",
        csv,
        file_name="Customer_Report.csv",
        mime="text/csv"
    )