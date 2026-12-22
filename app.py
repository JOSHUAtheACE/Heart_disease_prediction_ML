import streamlit as st
import joblib
import pandas as pd

model = joblib.load('lr_heart.pkl')
scaler = joblib.load('scaler.pkl')
expected_columns = joblib.load('columns.pkl')

st.title("Heart Disease Prediction by Atharva💓")

st.markdown("Provide the following details")

age = st.slider('Age', min_value=18, max_value=100, value=40)
sex = st.selectbox('Sex', options=['M', 'F'])
chest_pain = st.selectbox('Chest Pain Type', options=['ATA', 'NAP', 'ASY', 'TA'])
resting_bp = st.slider('Resting Blood Pressure (mm Hg)', min_value=80, max_value=200, value=120)
cholesterol = st.number_input('Cholesterol (mg/dl)', min_value=100, max_value=600, value=200)
fasting_bs = st.selectbox('Fasting Blood Sugar > 120 mg/dl', options=[0, 1])
resting_ecg = st.selectbox('Resting ECG Results', options=['Normal', 'ST', 'LVH'])
max_hr = st.slider('Maximum Heart Rate Achieved', min_value=60, max_value=220, value=150)
excercise_angina = st.selectbox('Exercise Induced Angina', options=[0, 1])
oldpeak = st.slider('Oldpeak (ST depression induced by exercise)', min_value=0.0, max_value=6.0, value=1.0, step=0.1)
st_slope = st.selectbox('Slope of the peak exercise ST segment', options=['Up', 'Flat', 'Down'])

if st.button('Predict'):
    input_data = pd.DataFrame({
        'age': [age],
        'sex': [1 if sex == 'M' else 0],
        'cp': [chest_pain],
        'trestbps': [resting_bp],
        'chol': [cholesterol],
        'fbs': [fasting_bs],
        'restecg': [resting_ecg],
        'thalach': [max_hr],
        'exang': [excercise_angina],
        'oldpeak': [oldpeak],
        'slope': [st_slope]
    })

    # Ensure the input data has the same columns as expected
    input_data = pd.DataFrame(input_data)

    for col in expected_columns:
        if col not in input_data.columns:
            input_data[col] = 0  # Add missing columns with default value 0
    input_data = input_data[expected_columns]  # Reorder columns to match expected
    # Scale the input data
    scaled_input = scaler.transform(input_data)

    # Make prediction
    prediction = model.predict(scaled_input)[0]

    if prediction == 1:
        st.error("⚠️The model predicts that you may have heart disease. Please consult a doctor.")
    else:
        st.success("✅The model predicts that you are unlikely to have heart disease.")