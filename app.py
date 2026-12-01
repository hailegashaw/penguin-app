import streamlit as st
import pandas as pd
import joblib


@st.cache_resource
def load_model():
    return joblib.load("model.pkl")


model = load_model()

st.title("🐧 Penguin Species Predictor")
st.write("Enter a penguin's measurements to predict its species.")

col1, col2 = st.columns(2)

with col1:
    island = st.selectbox("Island", ["Biscoe", "Dream", "Torgersen"])
    sex = st.selectbox("Sex", ["MALE", "FEMALE"])
    body_mass_g = st.slider("Body mass (g)", 2700, 6300, 4200, step=50)

with col2:
    culmen_length_mm = st.slider("Culmen length (mm)", 32.0, 60.0, 44.0, step=0.1)
    culmen_depth_mm = st.slider("Culmen depth (mm)", 13.0, 22.0, 17.0, step=0.1)
    flipper_length_mm = st.slider("Flipper length (mm)", 172, 231, 200)

input_df = pd.DataFrame([{
    "island": island,
    "culmen_length_mm": culmen_length_mm,
    "culmen_depth_mm": culmen_depth_mm,
    "flipper_length_mm": flipper_length_mm,
    "body_mass_g": body_mass_g,
    "sex": sex,
}])

if st.button("Predict"):
    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]

    st.success(f"Predicted species: **{prediction}**")

    proba_df = pd.DataFrame({
        "Species": model.classes_,
        "Probability": probabilities,
    })
    st.bar_chart(proba_df, x="Species", y="Probability")