import streamlit as st
from backend import predict_churn, service_cols

st.title("Telco Customer Churn Predictor")
st.write("Enter a customer's details to get their churn risk.")

left, right = st.columns(2)

with left:
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    monthly = st.number_input("Monthly charges", 18.0, 120.0, 70.0)
    total = st.number_input("Total charges", 0.0, 9000.0, 840.0)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
    payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                              "Bank transfer (automatic)", "Credit card (automatic)"])

with right:
    senior = st.selectbox("Senior citizen", ["No", "Yes"])
    partner = st.selectbox("Partner", ["No", "Yes"])
    dependents = st.selectbox("Dependents", ["No", "Yes"])
    paperless = st.selectbox("Paperless billing", ["Yes", "No"])
    services = st.multiselect("Add-on services", service_cols)

if st.button("Predict churn"):
    customer = {
        "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "InternetService": internet,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
    }
    for col in service_cols:
        customer[col] = "Yes" if col in services else "No"

    result = predict_churn(customer)

    st.metric("Churn probability", f"{result['probability']:.1%}")
    st.progress(result["probability"])
    if result["action"] == "Send retention offer":
        st.error(f"High risk (above the {result['threshold']:.0%} cutoff): {result['action']}")
    else:
        st.success(f"Low risk (below the {result['threshold']:.0%} cutoff): {result['action']}")
