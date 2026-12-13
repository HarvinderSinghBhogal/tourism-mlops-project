"""Streamlit app: predicts whether a customer will buy the Wellness Tourism Package."""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Wellness Package Predictor", page_icon="🧳")

# The model is committed to the same folder as this file by the GitHub Actions pipeline
MODEL_PATH = Path(__file__).parent / "best_model.joblib"


@st.cache_resource
def load_model():
    """Load the model once and reuse it for every visitor."""
    return joblib.load(MODEL_PATH)


st.title("🧳 Wellness Tourism Package Predictor")
st.write("Enter the customer details and click **Predict**.")

if not MODEL_PATH.exists():
    st.error("Model file not found. Run the GitHub Actions pipeline first.")
    st.stop()
model = load_model()

left, right = st.columns(2)
with left:
    st.subheader("Customer details")
    age = st.number_input("Age", 18, 100, 36)
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital = st.selectbox("Marital status", ["Married", "Single", "Unmarried", "Divorced"])
    occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
    income = st.number_input("Monthly income", 0, 200000, 22000, step=500)
    city_tier = st.selectbox("City tier", [1, 2, 3])
    passport = st.selectbox("Has passport?", ["No", "Yes"])
    own_car = st.selectbox("Owns a car?", ["No", "Yes"])
    trips = st.number_input("Trips per year", 0, 30, 3)
with right:
    st.subheader("Trip and sales interaction")
    persons = st.number_input("Persons visiting", 1, 10, 3)
    children = st.number_input("Children below 5 visiting", 0, 5, 1)
    star = st.selectbox("Preferred hotel star", [3, 4, 5])
    contact = st.selectbox("Type of contact", ["Self Enquiry", "Company Invited"])
    product = st.selectbox("Product pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
    duration = st.number_input("Pitch duration (minutes)", 0, 150, 15)
    followups = st.number_input("Number of follow-ups", 0, 10, 4)
    satisfaction = st.slider("Pitch satisfaction score", 1, 5, 3)

# Save the inputs into a one-row dataframe with the same column names used in training
input_df = pd.DataFrame([{
    "Age": age, "TypeofContact": contact, "CityTier": city_tier, "DurationOfPitch": duration,
    "Occupation": occupation, "Gender": gender, "NumberOfPersonVisiting": persons,
    "NumberOfFollowups": followups, "ProductPitched": product, "PreferredPropertyStar": star,
    "MaritalStatus": marital, "NumberOfTrips": trips, "Passport": int(passport == "Yes"),
    "PitchSatisfactionScore": satisfaction, "OwnCar": int(own_car == "Yes"),
    "NumberOfChildrenVisiting": children, "Designation": designation, "MonthlyIncome": income,
}])

if st.button("Predict", type="primary"):
    probability = float(model.predict_proba(input_df)[0, 1])
    if probability >= 0.5:
        st.success(f"Likely to BUY the package (model score {probability:.0%}). Worth contacting.")
    else:
        st.warning(f"Unlikely to buy the package (model score {probability:.0%}).")
    st.caption("Inputs sent to the model:")
    st.dataframe(input_df)
