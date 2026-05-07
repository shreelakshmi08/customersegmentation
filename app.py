import streamlit as st
import numpy as np
import joblib

# Load model and scaler
model = joblib.load("customer_segmentation_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Customer Segmentation App")

# Inputs
age = st.number_input("Age", 18, 100, 25)
income = st.number_input("Annual Income", 1000, 200000, 50000)
spending = st.number_input("Spending Score", 1, 100, 50)
purchase = st.number_input("Purchase Frequency", 1, 100, 10)
family = st.number_input("Family Size", 1, 10, 3)
online = st.number_input("Online Shopping Score", 0, 100, 50)
experience = st.number_input("Work Experience", 0, 40, 5)
education = st.number_input("Education Level", 1, 5, 3)

if st.button("Predict"):

    data = np.array([[age,
                      income,
                      spending,
                      purchase,
                      family,
                      online,
                      experience,
                      education]])

    scaled_data = scaler.transform(data)

    prediction = model.predict(scaled_data)

    st.success(f"Customer Segment: {prediction[0]}")