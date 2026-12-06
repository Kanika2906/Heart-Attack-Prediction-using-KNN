import pickle
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Heart Attack Risk Predictor", page_icon="❤️", layout="wide")

USE_SCALER = True   # set False if you did not scale the data

@st.cache_resource
def load_artifacts():
    model = pickle.load(open("knn_model.pkl", "rb"))
    scaler = pickle.load(open("scaler.pkl", "rb")) if USE_SCALER else None
    return model, scaler

model, scaler = load_artifacts()

# Must be the same order as the columns in X during training
FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal"]

st.title("❤️ Heart Attack Risk Predictor")
st.write("Enter the patient's medical details and click **Predict**. "
         "The result comes directly from the trained KNN model.")

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Personal & vitals")
    age = st.number_input("Age (years)", 1, 120, 50)
    sex = st.selectbox("Sex", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
    trestbps = st.number_input("Resting blood pressure (mm Hg)", 80, 220, 120)
    chol = st.number_input("Cholesterol (mg/dl)", 100, 600, 200)
    thalach = st.number_input("Maximum heart rate achieved", 60, 220, 150)

with col2:
    st.subheader("Symptoms & tests")
    cp = st.selectbox("Chest pain type (cp)", [0, 1, 2, 3], format_func=lambda x: {
        0: "0 - Typical angina", 1: "1 - Atypical angina",
        2: "2 - Non-anginal pain", 3: "3 - Asymptomatic"}[x])
    fbs = st.selectbox("Fasting blood sugar > 120 mg/dl", [0, 1],
                       format_func=lambda x: "No" if x == 0 else "Yes")
    restecg = st.selectbox("Resting ECG result", [0, 1, 2], format_func=lambda x: {
        0: "0 - Normal", 1: "1 - ST-T wave abnormality",
        2: "2 - Left ventricular hypertrophy"}[x])
    exang = st.selectbox("Exercise-induced angina", [0, 1],
                         format_func=lambda x: "No" if x == 0 else "Yes")

with col3:
    st.subheader("Exercise test results")
    oldpeak = st.number_input("ST depression (oldpeak)", 0.0, 10.0, 1.0, step=0.1)
    slope = st.selectbox("Slope of peak exercise ST segment", [0, 1, 2], format_func=lambda x: {
        0: "0 - Upsloping", 1: "1 - Flat", 2: "2 - Downsloping"}[x])
    ca = st.selectbox("Major vessels colored by fluoroscopy (ca)", [0, 1, 2, 3, 4])
    thal = st.selectbox("Thalassemia (thal)", [0, 1, 2, 3])

st.divider()

if st.button("🔮 Predict", type="primary", use_container_width=True):
    X_new = pd.DataFrame([{
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
        "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
        "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal,
    }])[FEATURES]

    X_in = scaler.transform(X_new) if scaler is not None else X_new
    pred = model.predict(X_in)[0]

    if pred == 1:
        st.error("### ⚠️ The model predicts: **Heart disease / high risk (target = 1)**")
    else:
        st.success("### ✅ The model predicts: **No heart disease / low risk (target = 0)**")

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_in)[0]
        proba_df = pd.DataFrame({
            "Outcome": [f"target = {c}" for c in model.classes_],
            "Probability": proba,
        })
        a, b = st.columns(2)
        with a:
            st.subheader("Model confidence")
            st.bar_chart(proba_df.set_index("Outcome"))
        with b:
            st.dataframe(proba_df.style.format({"Probability": "{:.1%}"}),
                         hide_index=True, use_container_width=True)

    st.caption("This is a student ML project, not a medical diagnosis. "
               "Consult a doctor for real health concerns.")