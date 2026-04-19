import streamlit as st
import joblib
import numpy as np

# Load the trained model
model = joblib.load('diabetes_model.pkl')

# Title
st.title('Healthcare Prediction System: Diabetes Prediction')

# Input features
st.header('Enter Patient Details')

age = st.slider('Age (years)', 0, 100, 50)
sex = st.selectbox('Sex', ['Male', 'Female'])
bmi = st.slider('BMI', 10.0, 50.0, 25.0)
bp = st.slider('Blood Pressure (mm Hg)', 50, 150, 100)
s1 = st.slider('Total serum cholesterol (mg/dL)', 100, 400, 200)
s2 = st.slider('Low-density lipoproteins (mg/dL)', 50, 300, 150)
s3 = st.slider('High-density lipoproteins (mg/dL)', 10, 100, 50)
s4 = st.slider('Total cholesterol / HDL', 1.0, 10.0, 4.0)
s5 = st.slider('Log of serum triglycerides level', 2.0, 8.0, 5.0)
s6 = st.slider('Blood sugar level (mg/dL)', 50, 200, 100)

# Convert sex to numeric
sex_numeric = 1 if sex == 'Male' else 2

# Create input array
input_data = np.array([[age, sex_numeric, bmi, bp, s1, s2, s3, s4, s5, s6]])

# Predict
if st.button('Predict Diabetes Progression'):
    prediction = model.predict(input_data)
    st.success(f'Predicted Diabetes Progression Measure: {prediction[0]:.2f}')

st.info('This is a sample prediction model using the Diabetes dataset from scikit-learn. For real medical use, consult a healthcare professional.')