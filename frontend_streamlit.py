"""
frontend_streamlit.py - number 4: Streamlit Frontend (decoupled)
Send a request to the FastAPI backend and display the results.
run with: streamlit run frontend_streamlit.py
Make sure FastAPI is running at: http://localhost:8000
"""

import requests
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="Placement Predictor (Decoupled)",
    page_icon="🚀",
    layout="wide",
)

st.title("🚀 Student Placement Predictor — Decoupled Architecture")
st.caption(f"Frontend (Streamlit) → Backend API: `{API_BASE}`")

# ─── Cek koneksi API ─────────────────────────────────────────
try:
    health = requests.get(f"{API_BASE}/", timeout=3)
    if health.status_code == 200:
        st.success("FastAPI Backend connected!")
    else:
        st.error("The backend returns an error.")
except Exception:
    st.error("Unable to connect to FastAPI. Make sure `uvicorn backend_fastapi:app --reload` is running.")
    st.stop()

st.divider()

# tabs
tab1, tab2, tab3 = st.tabs(["Classification", "Regression", "Combined Prediction"])

# input helper
def render_input_form(key_prefix: str):
    col1, col2, col3 = st.columns(3)
    with col1:
        cgpa = st.slider("CGPA", 4.0, 10.0, 8.2, 0.01, key=f"{key_prefix}_cgpa")
        ssc  = st.slider("SSC (%)", 40, 100, 75, key=f"{key_prefix}_ssc")
        hsc  = st.slider("HSC (%)", 40, 100, 78, key=f"{key_prefix}_hsc")
        deg  = st.slider("Degree (%)", 40, 100, 72, key=f"{key_prefix}_deg")
        att  = st.slider("Attendance (%)", 50, 100, 90, key=f"{key_prefix}_att")
    with col2:
        tech = st.slider("Technical Skill", 0, 100, 90, key=f"{key_prefix}_tech")
        soft = st.slider("Soft Skill", 0, 100, 80, key=f"{key_prefix}_soft")
        ent  = st.slider("Entrance Exam Score", 0, 100, 85, key=f"{key_prefix}_ent")
        back = st.number_input("Backlogs", 0, 10, 0, key=f"{key_prefix}_back")
    with col3:
        intern  = st.number_input("Internship Count", 0, 10, 2, key=f"{key_prefix}_intern")
        proj    = st.number_input("Live Projects", 0, 10, 3, key=f"{key_prefix}_proj")
        wexp    = st.number_input("Work Exp (bulan)", 0, 60, 12, key=f"{key_prefix}_wexp")
        certs   = st.number_input("Sertifikasi", 0, 20, 4, key=f"{key_prefix}_certs")
        gender  = st.selectbox("Gender", ["Male", "Female"], key=f"{key_prefix}_gender")
        extcurr = st.selectbox("Ekstrakurikuler", ["Yes", "No"], key=f"{key_prefix}_ext")

    return {
        "ssc_percentage": ssc, "hsc_percentage": hsc,
        "degree_percentage": deg, "cgpa": cgpa,
        "entrance_exam_score": ent, "technical_skill_score": tech,
        "soft_skill_score": soft, "internship_count": intern,
        "live_projects": proj, "work_experience_months": wexp,
        "certifications": certs, "attendance_percentage": att,
        "backlogs": back, "gender": gender,
        "extracurricular_activities": extcurr,
    }



# TAB 1: KLASIFIKASI
with tab1:
    st.subheader("Classification Scenario: Placement Status Prediction")
    st.markdown("**Scenario 1:** Profile of a high-achieving student")
    payload1 = render_input_form("cls1")

    if st.button("Send to API → Classification", key="btn_cls1"):
        with st.spinner("Connecting backend..."):
            try:
                res = requests.post(f"{API_BASE}/predict/classification", json=payload1, timeout=10)
                res.raise_for_status()
                data = res.json()

                st.success(f"**Status:** {data['placement_label']} (kode: {data['placement_status']})")
                col_a, col_b = st.columns(2)
                col_a.metric("Probability Placed", f"{data['probability_placed']*100:.1f}%")
                col_b.metric("Probability Not Placed", f"{data['probability_not_placed']*100:.1f}%")

                # Visualisasi
                fig, ax = plt.subplots(figsize=(6, 2.5))
                bars = ax.barh(["Not Placed", "Placed"],
                               [data["probability_not_placed"], data["probability_placed"]],
                               color=["red", "green"])
                ax.set_xlim(0, 1)
                ax.set_xlabel("Probability")
                ax.axvline(0.5, color="gray", linestyle="--", linewidth=1)
                for bar, val in zip(bars, [data["probability_not_placed"], data["probability_placed"]]):
                    ax.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                            f"{val*100:.1f}%", va="center")
                st.pyplot(fig)

                st.code(f"POST /predict/classification → {res.status_code}", language="http")
                st.json(data)
            except Exception as e:
                st.error(f"Error: {e}")

    st.divider()
    st.markdown("**Scenario 2:** Profile of a student with many backlogs")
    payload2 = {
        "ssc_percentage": 52, "hsc_percentage": 50, "degree_percentage": 48,
        "cgpa": 5.1, "entrance_exam_score": 40, "technical_skill_score": 35,
        "soft_skill_score": 45, "internship_count": 0, "live_projects": 0,
        "work_experience_months": 0, "certifications": 0,
        "attendance_percentage": 60, "backlogs": 7,
        "gender": "Male", "extracurricular_activities": "No"
    }
    st.info(f"Data scenario 2 (fixed): CGPA={payload2['cgpa']}, Backlogs={payload2['backlogs']}, Tech Skill={payload2['technical_skill_score']}")
    if st.button("Send to API → Scenario 2", key="btn_cls2"):
        with st.spinner("Connecting backend..."):
            try:
                res = requests.post(f"{API_BASE}/predict/classification", json=payload2, timeout=10)
                data = res.json()
                label_color = "success" if data['placement_status'] == 1 else "error"
                st.error(f"**Status:** {data['placement_label']} | Prob Placed: {data['probability_placed']*100:.1f}%")
                st.json(data)
            except Exception as e:
                st.error(f"Error: {e}")


# TAB 2: REGRESI
with tab2:
    st.subheader("Regression Scenario: Salary Package Estimation")
    st.markdown("**Scenario 1:** Students with advanced technical skills")
    payload_reg1 = render_input_form("reg1")

    if st.button("Send to API → Prediction Salary", key="btn_reg1"):
        with st.spinner("Connecting backend..."):
            try:
                res = requests.post(f"{API_BASE}/predict/regression", json=payload_reg1, timeout=10)
                data = res.json()
                st.metric("Prediksi Salary", f"₹ {data['predicted_salary_lpa']} LPA")
                st.caption(data["note"])
                st.code(f"POST /predict/regression → {res.status_code}", language="http")
                st.json(data)
            except Exception as e:
                st.error(f"Error: {e}")

    st.divider()
    st.markdown("**Scenario 2:** Average profile")
    payload_reg2 = {
        "ssc_percentage": 65, "hsc_percentage": 62, "degree_percentage": 60,
        "cgpa": 6.5, "entrance_exam_score": 60, "technical_skill_score": 55,
        "soft_skill_score": 60, "internship_count": 1, "live_projects": 1,
        "work_experience_months": 3, "certifications": 1,
        "attendance_percentage": 75, "backlogs": 2,
        "gender": "Female", "extracurricular_activities": "Yes"
    }
    st.info(f"Data scenario 2 (fixed): CGPA={payload_reg2['cgpa']}, Tech Skill={payload_reg2['technical_skill_score']}")
    if st.button("Send to API → Regression Scenario 2", key="btn_reg2"):
        with st.spinner("Connecting backend..."):
            try:
                res = requests.post(f"{API_BASE}/predict/regression", json=payload_reg2, timeout=10)
                data = res.json()
                st.metric("Predicted Salary", f"₹ {data['predicted_salary_lpa']} LPA")
                st.json(data)
            except Exception as e:
                st.error(f"Error: {e}")


# TAB 3: COMBINED
with tab3:
    st.subheader("Combined Prediction (Classification + Regression)")
    payload_comb = render_input_form("comb")

    if st.button("Send to API → Combined", key="btn_comb"):
        with st.spinner("Connecting backend..."):
            try:
                res = requests.post(f"{API_BASE}/predict/combined", json=payload_comb, timeout=10)
                data = res.json()

                cls_data = data["classification"]
                reg_data = data["regression"]

                col1, col2, col3 = st.columns(3)
                col1.metric("Placement", cls_data["placement_label"])
                col2.metric("Prob Placed", f"{cls_data['probability_placed']*100:.1f}%")
                col3.metric("Estimated Salary", f"₹ {reg_data['predicted_salary_lpa']} LPA")

                st.code(f"POST /predict/combined → {res.status_code}", language="http")
                st.json(data)
            except Exception as e:
                st.error(f"Error: {e}")