import joblib
import pandas as pd

artifacts = joblib.load("churn_model.pkl")
preprocessor = artifacts["preprocessor"]
model = artifacts["model"]
threshold = artifacts["threshold"]

service_cols = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]


def predict_churn(customer):
    row = pd.DataFrame([customer])
    row["Contract"] = row["Contract"].str.strip().str.lower()
    row["n_services"] = (row[service_cols] == "Yes").sum(axis=1)
    row["auto_pay"] = row["PaymentMethod"].str.contains("automatic", case=False).astype(int)

    probability = model.predict_proba(preprocessor.transform(row))[0, 1]
    action = "Send retention offer" if probability >= threshold else "No action"
    return {"probability": float(probability), "threshold": float(threshold), "action": action}
