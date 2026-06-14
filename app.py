import streamlit as st
import pickle
import numpy as np

# Load model and scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))


def make_prediction(age, salary):

    if age is None or salary is None:
        return "Invalid Input", 0

    if age < 10 or age > 100:
        return "Invalid Age (must be 10–100)", 0

    if salary < 1000:
        return "Invalid Salary (too low)", 0

    age = min(max(age, 18), 60)
    salary = min(max(salary, 15000), 150000)

    data = np.array([[age, salary]])
    scaled_data = scaler.transform(data)

    prediction = model.predict(scaled_data)[0]
    probability = model.predict_proba(scaled_data)[0][1] * 100

    probability = max(0, min(probability, 100))

    if prediction == 1:
        result = "✔ Customer is LIKELY to BUY"
    else:
        result = "✘ Customer is NOT likely to BUY"

    return result, round(probability, 2)


# -------------------------
# STREAMLIT UI
# -------------------------
st.title("Customer Purchase Prediction")

age = st.number_input("Age", min_value=10, max_value=100, value=25)
salary = st.number_input("Salary", min_value=1000, value=20000)

if st.button("Predict"):
    result, prob = make_prediction(age, salary)

    st.subheader(result)
    st.write(f"Probability: {prob}%")