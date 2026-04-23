"""
app_streamlit.py - number 3: Monolithic deployment (streamlit)
run with: streamlit run app_streamlit.py
"""

import pickle
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# pade config
st.set_page_config(
    page_title="Student Placement Predictor",
    page_icon="🎓",
    layout="wide",
)

# load models
@st.cache_resource
def load_models():
    with open("model_classification.pkl", "rb") as f:
        cls_model = pickle.load(f)
    with open("model_regression.pkl", "rb") as f:
        reg_model = pickle.load(f)
    return cls_model, reg_model

cls_model, reg_model = load_models()

# header
st.title("Student Placement & Salary Predictor")
st.markdown("Predictions of employment prospects and salary estimates based on students academic profiles.")
st.divider()

# sidebar: input form
st.sidebar.header("Student Data")

with st.sidebar.form("input_form"):
    st.subheader("Academic Information")
    cgpa                  = st.slider("CGPA", 4.0, 10.0, 7.5, 0.01)
    ssc_percentage        = st.slider("SSC Percentage (%)", 40, 100, 75)
    hsc_percentage        = st.slider("HSC Percentage (%)", 40, 100, 75)
    degree_percentage     = st.slider("Degree Percentage (%)", 40, 100, 75)
    entrance_exam_score   = st.slider("Entrance Exam Score", 0, 100, 70)
    attendance_percentage = st.slider("Attendance (%)", 50, 100, 85)
    backlogs              = st.number_input("Jumlah Backlogs", 0, 10, 0)

    st.subheader("Skills & Experience")
    technical_skill_score = st.slider("Technical Skill Score", 0, 100, 65)
    soft_skill_score      = st.slider("Soft Skill Score", 0, 100, 70)
    internship_count      = st.number_input("Jumlah Internship", 0, 10, 1)
    live_projects         = st.number_input("Jumlah Live Projects", 0, 10, 1)
    work_experience_months= st.number_input("Work Experience (bulan)", 0, 60, 6)
    certifications        = st.number_input("Jumlah Sertifikasi", 0, 20, 2)

    st.subheader("General Profile")
    gender                = st.selectbox("Gender", ["Male", "Female"])
    extracurricular       = st.selectbox("Extracurricular Activities", ["Yes", "No"])

    submitted = st.form_submit_button("Predict Now", use_container_width=True)

# inference
if submitted:
    input_data = pd.DataFrame([{
        "ssc_percentage": ssc_percentage,
        "hsc_percentage": hsc_percentage,
        "degree_percentage": degree_percentage,
        "cgpa": cgpa,
        "entrance_exam_score": entrance_exam_score,
        "technical_skill_score": technical_skill_score,
        "soft_skill_score": soft_skill_score,
        "internship_count": internship_count,
        "live_projects": live_projects,
        "work_experience_months": work_experience_months,
        "certifications": certifications,
        "attendance_percentage": attendance_percentage,
        "backlogs": backlogs,
        "gender": gender,
        "extracurricular_activities": extracurricular,
    }])

    placement_pred = cls_model.predict(input_data)[0]
    placement_proba = cls_model.predict_proba(input_data)[0][1]
    salary_pred = reg_model.predict(input_data)[0]

    # RESULT DISPLAY
    col1, col2, col3 = st.columns(3)

    with col1:
        status = "PLACED TO JOB" if placement_pred == 1 else "NOT PLACED TO JOB"
        color = "green" if placement_pred == 1 else "red"
        st.metric("Placement Prediction", status)

    with col2:
        st.metric("Probabilitas Diterima", f"{placement_proba * 100:.1f}%")

    with col3:
        if placement_pred == 1:
            st.metric("Salary prediction", f"₹ {salary_pred:.2f} LPA")
        else:
            st.metric("Salary prediction", "N/A (Belum placed)")

    st.divider()

    # visualizations
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Placement Probability Gauge")
        fig, ax = plt.subplots(figsize=(5, 3))
        bar_color = "green" if placement_proba >= 0.5 else "red"
        ax.barh(["Probabilitas"], [placement_proba], color=bar_color)
        ax.barh(["Probabilitas"], [1 - placement_proba], left=[placement_proba],
                color="#ecf0f1")
        ax.set_xlim(0, 1)
        ax.set_xlabel("Probability")
        ax.axvline(0.5, color="gray", linestyle="--", linewidth=1, label="Threshold 0.5")
        ax.legend(fontsize=8)
        ax.text(placement_proba / 2, 0, f"{placement_proba*100:.1f}%",
                ha="center", va="center", fontsize=12, color="white", fontweight="bold")
        st.pyplot(fig)

    with col_b:
        st.subheader("Student Skill Profile")
        categories = ["Technical\nSkill", "Soft\nSkill", "CGPA\n(×10)", "Attendance\n(×0.1)", "Entrance\nScore"]
        values = [technical_skill_score, soft_skill_score, cgpa * 10,
                  attendance_percentage * 0.1, entrance_exam_score]
        fig2, ax2 = plt.subplots(figsize=(5, 3))
        bars = ax2.bar(categories, values, color=["blue", "purple", "green", "yellow", "red"])
        ax2.set_ylim(0, 110)
        ax2.set_ylabel("Score")
        for bar, val in zip(bars, values):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                     f"{val:.0f}", ha="center", va="bottom", fontsize=9)
        st.pyplot(fig2)

    # input sum
    st.subheader("Input Summary")
    st.dataframe(input_data, use_container_width=True)

else:
    st.info("Please enter the student's information in the sidebar, then click **Predict Now**.")

    # dataset overview 
    st.subheader("Dataset Overview")
    df = pd.read_csv("B.csv")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total students", f"{len(df):,}")
    col2.metric("Placed", f"{df['placement_status'].sum():,}")
    col3.metric("Placement Rate", f"{df['placement_status'].mean()*100:.1f}%")
    col4.metric("Avg Salary (Placed)", f"₹ {df[df['salary_package_lpa']>0]['salary_package_lpa'].mean():.2f} LPA")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    df['placement_status'].value_counts().plot(kind='bar', ax=axes[0],
        color=['orange', 'green'], edgecolor='white')
    axes[0].set_title("Distribusi Placement Status")
    axes[0].set_xticklabels(["Not Placed", "Placed"], rotation=0)

    df[df['salary_package_lpa'] > 0]['salary_package_lpa'].hist(
        bins=25, ax=axes[1], color='blue', edgecolor='white')
    axes[1].set_title("Distribusi Salary (Placed Only)")
    axes[1].set_xlabel("Salary (LPA)")

    plt.tight_layout()
    st.pyplot(fig)