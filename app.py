import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Heart Disease Predictor Analytics", page_icon="❤️", layout="wide")

# Load model safely
@st.cache_resource
def load_model():
    return joblib.load('heart_disease_model.pkl')

try:
    model = load_model()
except Exception as e:
    st.error("Model not found! Please run `train.py` first to generate heart_disease_model.pkl.")
    st.stop()

st.title('❤️ Heart Disease Prediction Analytics App')
st.markdown("### A comprehensive machine learning dashboard predicting heart disease risk based on clinical parameters.")
st.markdown("---")

col1, col2 = st.columns([1, 2])

with col1:
    st.header("1. Patient Data Input")
    age = st.slider('Age', 20, 100, 50)
    sex = st.selectbox('Sex (1 = male; 0 = female)', (1, 0))
    chest_pain_type = st.selectbox('Chest Pain Type (1-4)', (1, 2, 3, 4), help="1: Typical, 2: Atypical, 3: Non-anginal, 4: Asymptomatic")
    resting_bp = st.slider('Resting Blood Pressure (mm Hg)', 80, 200, 120)
    cholesterol = st.slider('Serum Cholesterol (mg/dl)', 0, 600, 200)
    fasting_blood_sugar = st.selectbox('Fasting Blood Sugar > 120 mg/dl (1 = true; 0 = false)', (1, 0))
    resting_ecg = st.selectbox('Resting ECG results (0-2)', (0, 1, 2))
    max_heart_rate = st.slider('Maximum Heart Rate Achieved', 60, 220, 150)
    exercise_angina = st.selectbox('Exercise Induced Angina (1 = yes; 0 = no)', (1, 0))
    oldpeak = st.slider('ST depression induced by exercise', 0.0, 6.0, 1.0)
    st_slope = st.selectbox('Slope of the peak exercise ST segment (1-3)', (1, 2, 3))
    
    data = {
        'age': age, 'sex': sex, 'chest pain type': chest_pain_type,
        'resting bp s': resting_bp, 'cholesterol': cholesterol,
        'fasting blood sugar': fasting_blood_sugar, 'resting ecg': resting_ecg,
        'max heart rate': max_heart_rate, 'exercise angina': exercise_angina,
        'oldpeak': oldpeak, 'ST slope': st_slope
    }
    input_df = pd.DataFrame(data, index=[0])

with col2:
    st.header("2. Prediction & Analytics")
    st.write("**Current Patient Inputs:**")
    st.dataframe(input_df)
    st.markdown("<br>", unsafe_allow_html=True)
    
    if st.button('Run Prediction Analysis', type="primary", use_container_width=True):
        prediction = model.predict(input_df)
        prediction_proba = model.predict_proba(input_df)
        
        st.markdown("### Prediction Results:")
        if prediction[0] == 1:
            st.error('🚨 Model predicts a **HIGH RISK** of heart disease.')
        else:
            st.success('✅ Model predicts a **LOW RISK** of heart disease.')
            
        prob_disease = prediction_proba[0][1] * 100
        prob_no_disease = prediction_proba[0][0] * 100
        
        st.write(f"**Probability of Heart Disease:** {prob_disease:.2f}%")
        
        # Plot probability
        fig, ax = plt.subplots(figsize=(6, 3))
        sns.barplot(x=['No Heart Disease', 'Heart Disease'], y=[prob_no_disease, prob_disease], palette=['#2ecc71', '#e74c3c'], ax=ax)
        ax.set_ylabel('Probability (%)')
        ax.set_ylim(0, 100)
        ax.set_title("Probability Distribution")
        
        for p in ax.patches:
            ax.annotate(f"{p.get_height():.1f}%", (p.get_x() + p.get_width() / 2., p.get_height()), ha='center', va='bottom')
            
        st.pyplot(fig)
