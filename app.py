import streamlit as st
import pandas as pd
import pickle
import os

# Correct model path
model_path = os.path.join(os.path.dirname(__file__), "..", "models", "model.pkl")

model = pickle.load(open(model_path, "rb"))

st.title("🚦 Road Accident Risk Prediction")

weather = st.selectbox("Weather", [0,1,2])
road = st.selectbox("Road Type", [0,1,2])
traffic = st.selectbox("Traffic", [0,1,2])
speed = st.slider("Speed", 20, 120)

input_data = pd.DataFrame({
    "weather":[weather],
    "road":[road],
    "traffic":[traffic],
    "speed":[speed]
})

if st.button("Predict Risk"):
    prediction = model.predict(input_data)

    if prediction == 1:
        st.error("⚠ High Accident Risk")
    else:
        st.success("✅ Low Accident Risk")