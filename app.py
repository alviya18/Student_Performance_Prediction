
import streamlit as st
import pandas as pd
import joblib

# Page Configuration
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="📚",
    layout="centered"
)

# Load Model
model = joblib.load("student_model.pkl")

# Title
st.markdown("""
<h1 style='text-align:center;'>
Student Performance Prediction
</h1>
""", unsafe_allow_html=True)

# Description
st.markdown("""
<div style='text-align:center; font-size:14px; margin-bottom:30px;'>
Predict whether a student will Pass or Fail based on Attendance, Study Hours, Assignment Score and Internal Marks.
</div>
""", unsafe_allow_html=True)

# Input Fields
attendance = st.text_input(
    "Attendance Percentage",
    placeholder="Enter attendance percentage"
)

study_hours = st.text_input(
    "Weekly Study Hours",
    placeholder="Enter weekly study hours"
)

assignment_score = st.text_input(
    "Assignment Score",
    placeholder="Enter assignment score (0-10)"
)

internal_marks = st.text_input(
    "Internal Marks",
    placeholder="Enter internal marks (0-40)"
)

# Center Predict Button
col1, col2, col3 = st.columns([1, 1, 1])

with col2:
    predict_clicked = st.button("Predict", use_container_width=True)

# Prediction
if predict_clicked:

    if (
        attendance == "" or
        study_hours == "" or
        assignment_score == "" or
        internal_marks == ""
    ):
        st.warning("Please fill all fields.")
    else:

        attendance = float(attendance)
        study_hours = float(study_hours)
        assignment_score = float(assignment_score)
        internal_marks = float(internal_marks)

        student = pd.DataFrame({
            'attendance_percentage': [attendance],
            'weekly_study_hours': [study_hours],
            'assignment_score': [assignment_score],
            'internal_marks': [internal_marks]
        })

        prediction = model.predict(student)[0]
        probability = model.predict_proba(student)

        confidence = probability[0].max() * 100

        st.markdown("<br>", unsafe_allow_html=True)

        if prediction == "Pass":

            st.markdown(
                f"""
                <div style="
                    text-align:center;
                    padding:10px;
                    border-radius:10px;
                    font-size:18px;
                    font-weight:bold;">
                    PASS ✅
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown(
                f"""
                <h6 style='text-align:center;'>
                Probability to Pass {confidence:.2f}%
                </h6>
                """,
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                f"""
                <div style="
                    text-align:center;
                    padding:10px;
                    border-radius:10px;
                    font-size:18px;
                    font-weight:bold;">
                    FAIL ❌
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown(
                f"""
                <h6 style='text-align:center;'>
                Probability to Fail {confidence:.2f}%
                </h6>
                """,
                unsafe_allow_html=True
            )

