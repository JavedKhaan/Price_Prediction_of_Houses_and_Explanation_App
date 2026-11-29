import os
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="California Housing Value Estimator", page_icon="🏠")
st.title("California Housing Value Estimator")
st.caption(
    "Educational machine-learning demo using the California Housing dataset "
    "(1990 U.S. Census block-group data). It is not a current property valuation tool."
)

MODEL_PATH = Path(__file__).with_name("trained_model.pkl")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.exists():
    st.error(
        "The trained model file (trained_model.pkl) is missing. "
        "Run the training notebook and place the exported file beside app.py."
    )
    st.stop()

try:
    model = load_model()
except Exception as exc:
    st.error(f"The trained model could not be loaded: {exc}")
    st.stop()

st.subheader("Enter census block-group features")

col1, col2 = st.columns(2)
with col1:
    med_inc = st.number_input("Median income (MedInc, $10,000 units)", min_value=0.0, value=3.0, step=0.1)
    house_age = st.number_input("Median house age (years)", min_value=0.0, value=20.0, step=1.0)
    ave_rooms = st.number_input("Average rooms per household", min_value=0.0, value=5.0, step=0.1)
    ave_bedrms = st.number_input("Average bedrooms per household", min_value=0.0, value=1.0, step=0.1)
with col2:
    population = st.number_input("Block-group population", min_value=0.0, value=1000.0, step=10.0)
    ave_occup = st.number_input("Average household occupancy", min_value=0.0, value=3.0, step=0.1)
    latitude = st.number_input("Latitude", value=36.0, format="%.4f")
    longitude = st.number_input("Longitude", value=-119.0, format="%.4f")

if st.button("Estimate value", type="primary"):
    features = np.array(
        [[med_inc, house_age, ave_rooms, ave_bedrms, population,
          ave_occup, latitude, longitude]],
        dtype=float,
    )

    try:
        # The California Housing target is expressed in units of $100,000.
        predicted_value = float(model.predict(features)[0])
        estimated_usd = predicted_value * 100_000
        st.success(f"Estimated median value: ${estimated_usd:,.0f}")
        st.caption(
            "The model predicts a census block-group median value, not the price "
            "of an individual property. The source data is from the 1990 U.S. Census."
        )
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.stop()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        st.info("Add OPENAI_API_KEY to your local .env file to enable the optional AI explanation.")
    else:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=api_key)
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Explain machine-learning estimates carefully. Do not present "
                            "1990 census data as current market information. Explain that "
                            "these are block-group averages, not individual property features. "
                            "Do not invent local market facts."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"The model estimated a block-group median value of "
                            f"${estimated_usd:,.0f}. Features: median income="
                            f"{med_inc} (in $10,000 units), median house age="
                            f"{house_age} years, average rooms={ave_rooms}, "
                            f"average bedrooms={ave_bedrms}, population="
                            f"{population}, average occupancy={ave_occup}, "
                            f"latitude={latitude}, longitude={longitude}. "
                            "Give a brief explanation of how these features may relate to "
                            "the estimate and clearly state the dataset limitations."
                        ),
                    },
                ],
                temperature=0.3,
            )
            st.subheader("AI-generated explanation")
            st.write(response.choices[0].message.content)
        except Exception as exc:
            st.warning(f"The numeric prediction succeeded, but the AI explanation failed: {exc}")
