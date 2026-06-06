import streamlit as st
import pandas as pd
import joblib

model = joblib.load("student_model.pkl")
encoder = joblib.load("label_encoder.pkl")

st.title("📚 Student Performance Prediction")

attendance = st.number_input(
    "Attendance (%)",
    0.0,
    100.0
)

study_hours = st.number_input(
    "Study Hours Per Week",
    0.0,
    50.0
)

assignment = st.number_input(
    "Assignment Score",
    0.0,
    100.0
)

midterm = st.number_input(
    "Midterm Score",
    0.0,
    100.0
)

if st.button("Predict"):

    student = pd.DataFrame(
        [[
            attendance,
            study_hours,
            assignment,
            midterm
        ]],
        columns=[
            "Attendance (%)",
            "Study_Hours_per_Week",
            "Assignments_Avg",
            "Midterm_Score"
        ]
    )

    prediction = model.predict(student)

    probability = model.predict_proba(student)

    result = encoder.inverse_transform(prediction)[0]

    fail_prob = probability[0][0] * 100
    pass_prob = probability[0][1] * 100

    st.success(f"Prediction: {result}")

    st.write(
        f"Pass Probability: {pass_prob:.2f}%"
    )

    st.write(
        f"Fail Probability: {fail_prob:.2f}%"
    )

    st.progress(int(pass_prob))