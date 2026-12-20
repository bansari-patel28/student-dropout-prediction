import streamlit as st
import pandas as pd
import joblib


# Page configuration
st.set_page_config(
    page_title="Student Dropout Risk Predictor",
    page_icon="🎓",
    layout="wide"
)

# Load model and threshold (cached so it only loads once)
@st.cache_resource
def load_artifact():
    return joblib.load("student_dropout_model.pkl")

artifact = load_artifact()
model = artifact["model"]
default_threshold = artifact["threshold"]

# Title and description
st.title("🎓 Student Dropout Risk Predictor")
st.markdown(
    "Enter a student's academic, engagement, and financial details below to estimate "
    "their early-warning dropout risk using the leakage-free **Logistic Regression** pipeline."
)

# Sidebar for threshold adjustment
st.sidebar.header("Model Settings")
threshold = st.sidebar.slider(
    "Decision Threshold",
    min_value=0.10,
    max_value=0.90,
    value=float(default_threshold),
    step=0.05,
    help="Lower values catch more at-risk students (higher recall). Default is 0.35."
)
st.sidebar.info(f"Model: Logistic Regression\n\nDefault Threshold: **{default_threshold}**")

# Input form organized into columns
with st.form("student_form"):
    st.subheader("Student Details")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Academics**")
        high_school_gpa = st.number_input("High School GPA", min_value=0.0, max_value=4.0, value=3.2, step=0.1)
        sem1_gpa = st.number_input("Semester 1 GPA", min_value=0.0, max_value=4.0, value=2.9, step=0.1)
        sem2_gpa = st.number_input("Semester 2 GPA", min_value=0.0, max_value=4.0, value=2.7, step=0.1)
        attendance_pct = st.slider("Attendance (%)", min_value=0, max_value=100, value=78)

    with col2:
        st.markdown("**Engagement & Well-being**")
        study_hours_week = st.number_input("Study Hours / Week", min_value=0.0, max_value=80.0, value=12.0, step=1.0)
        lms_logins_week = st.number_input("LMS Logins / Week", min_value=0, max_value=100, value=10, step=1)
        part_time_job_hours = st.number_input("Part-time Job Hours / Week", min_value=0.0, max_value=60.0, value=15.0, step=1.0)
        stress_index = st.slider("Stress Index (1 = Low, 10 = High)", min_value=1, max_value=10, value=5)

    with col3:
        st.markdown("**Demographics & Finance**")
        gender = st.selectbox("Gender", options=["Male", "Female", "Other"])
        program = st.selectbox(
            "Program",
            options=["Computer Science", "Engineering", "Business", "Biology", "Psychology", "Arts", "Economics", "Mathematics"]
        )
        tuition_debt = st.number_input("Tuition Debt (USD)", min_value=0.0, max_value=100000.0, value=12000.0, step=500.0)
        financial_aid_usd_k = st.number_input("Financial Aid (USD in thousands)", min_value=0.0, max_value=100.0, value=5.0, step=0.5)

    submitted = st.form_submit_button("Predict Dropout Risk", type="primary", use_container_width=True)

# Run prediction when submitted
if submitted:
    input_data = {
        "high_school_gpa": high_school_gpa,
        "sem1_gpa": sem1_gpa,
        "sem2_gpa": sem2_gpa,
        "attendance_pct": attendance_pct,
        "study_hours_week": study_hours_week,
        "lms_logins_week": lms_logins_week,
        "part_time_job_hours": part_time_job_hours,
        "stress_index": stress_index,
        "gender": gender,
        "program": program,
        "tuition_debt": tuition_debt,
        "financial_aid_usd_k": financial_aid_usd_k,
        "age_at_enrollment": 20,
         "international": 0,
         "first_generation": 0,
         "scholarship": 0,
         "admission_score": 70.0,
         "ai_tool_hours_week": 5.0,
         "commute_km": 10.0,
         "sem1_credits_passed_pct": 80.0,
    }

    input_df = pd.DataFrame([input_data])

    # Align input columns with what the saved ColumnTransformer expects
    preprocessor = model.named_steps["preprocessor"]
    expected_cols = []
    for name, trans, cols in preprocessor.transformers_:
        if cols != "drop" and cols != "remainder":
            expected_cols.extend(list(cols))

    missing_cols = [c for c in expected_cols if c not in input_df.columns]
    if missing_cols:
        st.warning(f"Your model also expects these columns: `{missing_cols}`. Add them to `input_data` in `app.py` for exact predictions.")
    else:
        prob = model.predict_proba(input_df[expected_cols])[:, 1][0]
        is_at_risk = prob >= threshold

        st.divider()
        st.subheader("Prediction Result")

        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.metric("Dropout Probability", f"{prob:.2%}")
            st.progress(float(prob))

        with res_col2:
            if is_at_risk:
                st.error(f" **AT RISK (Dropout)** — Probability is at or above the `{threshold:.2f}` threshold.")
            else:
                st.success(f" **SAFE (Likely to Stay)** — Probability is below the `{threshold:.2f}` threshold.")
