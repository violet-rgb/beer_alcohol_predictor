import streamlit as st
import pickle
import numpy as np

# Load model and scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# Page configuration
st.set_page_config(
    page_title="Beer Alcohol Predictor",
    page_icon="🍺",
    layout="centered"
)

# Title
st.title("🍺 Beer Alcohol Prediction App")

# Welcome text
st.write("""
Welcome to the Beer Alcohol Prediction Web App.

Enter beverage serving values and predict the
total litres of pure alcohol consumption.
""")

# Image
st.image(
    "https://images.unsplash.com/photo-1514362545857-3bc16c4c7d1b",
    width=600
)

# Sidebar
st.sidebar.header("About")
st.sidebar.write("""
This app uses Machine Learning Regression
to predict total litres of pure alcohol.
""")

# User inputs
beer = st.slider(
    "Beer Servings",
    min_value=0,
    max_value=400,
    value=100
)

spirit = st.slider(
    "Spirit Servings",
    min_value=0,
    max_value=450,
    value=100
)

wine = st.slider(
    "Wine Servings",
    min_value=0,
    max_value=400,
    value=50
)

# Predict button
if st.button("Predict Alcohol Consumption"):

    # Input array
    input_data = np.array([[beer, spirit, wine]])

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(input_scaled)

    # Output
    st.success(
        f"Predicted Total Litres of Pure Alcohol: {prediction[0]:.2f}"
    )

    # Balloon animation
    st.balloons()