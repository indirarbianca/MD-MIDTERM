"""
backend_fastapi.py - number 4: FastAPI Backend
run with: uvicorn backend_fastapi:app --reload --port 8000
Swagger UI is available in: http://localhost:8000/docs
"""

import pickle
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional

# load models
with open("model_classification.pkl", "rb") as f:
    cls_model = pickle.load(f)
with open("model_regression.pkl", "rb") as f:
    reg_model = pickle.load(f)

# fastapi app
app = FastAPI(
    title="Student Placement Predictor API",
    description="API to predict students' placement status and salary using a machine learning model.",
    version="1.0.0",
)


# input schema
class StudentInput(BaseModel):
    ssc_percentage: float = Field(..., ge=0, le=100, example=75.0, description="SSC Percentage")
    hsc_percentage: float = Field(..., ge=0, le=100, example=78.0, description="HSC Percentage")
    degree_percentage: float = Field(..., ge=0, le=100, example=72.0, description="Degree Percentage")
    cgpa: float = Field(..., ge=0, le=10, example=8.2, description="CGPA (skala 10)")
    entrance_exam_score: float = Field(..., ge=0, le=100, example=85.0, description="Entrance Exam Score")
    technical_skill_score: float = Field(..., ge=0, le=100, example=90.0, description="Technical Skill Score")
    soft_skill_score: float = Field(..., ge=0, le=100, example=80.0, description="Soft Skill Score")
    internship_count: int = Field(..., ge=0, example=2, description="Total internship")
    live_projects: int = Field(..., ge=0, example=3, description="Total live project")
    work_experience_months: int = Field(..., ge=0, example=12, description="Work experience (month)")
    certifications: int = Field(..., ge=0, example=4, description="Total certification")
    attendance_percentage: float = Field(..., ge=0, le=100, example=90.0, description="Attendance (%)")
    backlogs: int = Field(..., ge=0, example=0, description="Total backlogs")
    gender: str = Field(..., example="Male", description="Gender: Male / Female")
    extracurricular_activities: str = Field(..., example="Yes", description="Extracurricular Activities: Yes / No")


# output schema
class ClassificationResponse(BaseModel):
    placement_status: int
    placement_label: str
    probability_placed: float
    probability_not_placed: float


class RegressionResponse(BaseModel):
    predicted_salary_lpa: float
    note: str


class CombinedResponse(BaseModel):
    classification: ClassificationResponse
    regression: RegressionResponse


# helper
def to_df(data: StudentInput) -> pd.DataFrame:
    return pd.DataFrame([data.model_dump()])


# endpoints

@app.get("/", tags=["Health"])
def root():
    return {"status": "ok", "message": "Student Placement Predictor API is running..."}


@app.post("/predict/classification", response_model=ClassificationResponse, tags=["Prediction"])
def predict_classification(data: StudentInput):
    """
    **Classification**: Predict whether a student will secure a job placement or not.

    - **placement_status**: 0 = Not Placed, 1 = Placed
    - **probability_placed**: The probability that a student will secure a job
    """
    try:
        df = to_df(data)
        pred = int(cls_model.predict(df)[0])
        proba = cls_model.predict_proba(df)[0]
        return ClassificationResponse(
            placement_status=pred,
            placement_label="Placed" if pred == 1 else "Not Placed",
            probability_placed=round(float(proba[1]), 4),
            probability_not_placed=round(float(proba[0]), 4),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/regression", response_model=RegressionResponse, tags=["Prediction"])
def predict_regression(data: StudentInput):
    """
    **Regression**: Estimation of students' salary packages in LPA (Lakh Per Annum).

    - The model is trained only on students who were successfully placed.
    - Results are displayed regardless of placement status.
    """
    try:
        df = to_df(data)
        salary = float(reg_model.predict(df)[0])
        salary = max(0.0, round(salary, 2))
        return RegressionResponse(
            predicted_salary_lpa=salary,
            note="Estimated salary if the student is successfully placed."
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/combined", response_model=CombinedResponse, tags=["Prediction"])
def predict_combined(data: StudentInput):
    """
    **Combined**: Run both predictions (classification + regression) at the same time.
    """
    cls_result = predict_classification(data)
    reg_result = predict_regression(data)
    return CombinedResponse(classification=cls_result, regression=reg_result)
