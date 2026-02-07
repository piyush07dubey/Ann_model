import streamlit as st
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(
    page_title="Customer Prediction App",
    page_icon="📊",
    layout="centered"
)

# -----------------------------
# Load model
# -----------------------------
@st.cache_resource
def load_dl_model():
    return load_model("model.h5")

model = load_dl_model()

# -----------------------------
# UI Title
# -----------------------------
st.markdown(
    "<h1 style='text-align:center;'>📈 Customer Prediction System</h1>",
    unsafe_allow_html=True
)
st.markdown(
    "<p style='text-align:center;'>Deep Learning powered prediction app</p>",
    unsafe_allow_html=True
)
st.divider()

# -----------------------------
# Sidebar Inputs
# -----------------------------
st.sidebar.header("🔧 Input Customer Details")

AccountWeeks = st.sidebar.number_input("Account Weeks", min_value=0, value=52)
ContractRenewal = st.sidebar.selectbox("Contract Renewal", [0, 1])
DataPlan = st.sidebar.selectbox("Data Plan", [0, 1])
DataUsage = st.sidebar.number_input("Data Usage (GB)", min_value=0.0, value=3.5)
CustServCalls = st.sidebar.number_input("Customer Service Calls", min_value=0, value=2)
DayMins = st.sidebar.number_input("Day Minutes", min_value=0.0, value=180.0)
DayCalls = st.sidebar.number_input("Day Calls", min_value=0, value=95)
MonthlyCharge = st.sidebar.number_input("Monthly Charge", min_value=0.0, value=70.0)
OverageFee = st.sidebar.number_input("Overage Fee", min_value=0.0, value=12.5)
RoamMins = st.sidebar.number_input("Roaming Minutes", min_value=0.0, value=5.0)

# -----------------------------
# Create input DataFrame
# -----------------------------
input_data = pd.DataFrame([{
    "AccountWeeks": AccountWeeks,
    "ContractRenewal": ContractRenewal,
    "DataPlan": DataPlan,
    "DataUsage": DataUsage,
    "CustServCalls": CustServCalls,
    "DayMins": DayMins,
    "DayCalls": DayCalls,
    "MonthlyCharge": MonthlyCharge,
    "OverageFee": OverageFee,
    "RoamMins": RoamMins
}])

# -----------------------------
# Show input data
# -----------------------------
with st.expander("📋 View Input Data"):
    st.dataframe(input_data, use_container_width=True)

# -----------------------------
# Prediction
# -----------------------------
if st.button("🚀 Predict", use_container_width=True):
    prediction = model.predict(input_data, verbose=0)
    probability = prediction[0][0]

    st.divider()
    st.subheader("🔍 Prediction Result")

    st.metric(
        label="Probability (Positive Class)",
        value=f"{probability:.2%}"
    )

    if probability >= 0.5:
        st.error("❌ High Risk / Positive Class Detected")
    else:
        st.success("✅ Low Risk / Negative Class")

    st.caption("Threshold used: 0.5")

# -----------------------------
# Footer
# -----------------------------
st.divider()
st.markdown(
    "<p style='text-align:center;'>Made with ❤️ using Streamlit & Deep Learning</p>",
    unsafe_allow_html=True
)
