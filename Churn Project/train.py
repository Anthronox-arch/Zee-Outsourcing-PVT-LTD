import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import lightgbm as lgb
import optuna
import shap
import mlflow
import joblib
import pandera.pandas as pa
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, cross_val_score, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_selection import mutual_info_classif, RFECV
from sklearn.linear_model import LogisticRegression, LassoCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

optuna.logging.set_verbosity(optuna.logging.WARNING)

df = pd.read_csv("Telco-Customer-Churn.csv")

df = df.drop_duplicates()
df["Contract"] = df["Contract"].str.strip().str.lower()
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["churn"] = (df["Churn"] == "Yes").astype(int)
df = df.drop(columns="Churn")

service_cols = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]

df["n_services"] = (df[service_cols] == "Yes").sum(axis=1)
df["auto_pay"] = df["PaymentMethod"].str.contains("automatic", case=False).astype(int)

df.to_parquet("features.parquet", index=False)

schema = pa.DataFrameSchema({
    "customerID": pa.Column(str, unique=True),
    "churn": pa.Column(int, pa.Check.isin([0, 1])),
    "tenure": pa.Column(int, pa.Check.in_range(0, 72)),
    "MonthlyCharges": pa.Column(float, pa.Check.ge(0)),
    "n_services": pa.Column(int, pa.Check.in_range(0, 6)),
})
schema.validate(df)
print("Data is valid")

keep = ["SeniorCitizen", "Partner", "Dependents", "tenure", "InternetService", "Contract", "PaperlessBilling",
        "MonthlyCharges", "TotalCharges", "n_services", "auto_pay"]
X = df[keep]
y = df["churn"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

num = X.select_dtypes(include="number").columns
cat = X.select_dtypes(exclude="number").columns

numeric_pipeline = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
categorical_pipeline = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                 ("encoder", OneHotEncoder(drop="first", sparse_output=False))])

preprocessor = ColumnTransformer([("num", numeric_pipeline, num), ("cat", categorical_pipeline, cat)])
preprocessor.set_output(transform="pandas")

X_train_t = preprocessor.fit_transform(X_train)
X_test_t = preprocessor.transform(X_test)

mi = pd.Series(mutual_info_classif(X_train_t, y_train, random_state=42), index=X_train_t.columns)
print(mi.sort_values(ascending=False).round(3))

X_vif = sm.add_constant(X_train_t)
vif = pd.Series([variance_inflation_factor(X_vif.values, i) for i in range(1, X_vif.shape[1])], index=X_train_t.columns)
print(vif.sort_values(ascending=False).round(2))

rfecv = RFECV(LogisticRegression(max_iter=1000), cv=5, scoring="roc_auc", min_features_to_select=3)
rfecv.fit(X_train_t, y_train)
print(list(X_train_t.columns[rfecv.support_]))

lasso = LassoCV(cv=5, random_state=42).fit(X_train_t, y_train)
coef = pd.Series(lasso.coef_, index=X_train_t.columns)
print(coef[coef != 0].round(3))

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    "baseline": DummyClassifier(strategy="prior"),
    "logistic_regression": LogisticRegression(max_iter=1000),
    "random_forest": RandomForestClassifier(random_state=42),
}

results = {}
for name, model in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=["roc_auc", "recall"])
    results[name] = {"roc_auc": scores["test_roc_auc"].mean(), "recall": scores["test_recall"].mean()}

print(pd.DataFrame(results).round(3))

study = optuna.create_study(direction="maximize")
study.optimize(lambda trial: cross_val_score(
    lgb.LGBMClassifier(n_estimators=trial.suggest_int("n_estimators", 100, 300),
                       learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                       num_leaves=trial.suggest_int("num_leaves", 4, 32),
                       random_state=42, verbose=-1),
    X_train_t, y_train, cv=5, scoring="roc_auc").mean(), n_trials=10)

best = lgb.LGBMClassifier(**study.best_params, random_state=42, verbose=-1).fit(X_train_t, y_train)
p_best = best.predict_proba(X_test_t)[:, 1]
auc = roc_auc_score(y_test, p_best)
print(study.best_params)
print("Test ROC-AUC:", round(auc, 3))

COST_FN, COST_FP = 5, 1
y_tr = y_train.to_numpy()

oof = cross_val_predict(best, X_train_t, y_train, cv=5, method="predict_proba")[:, 1]
thresholds = np.linspace(0.05, 0.95, 91)
costs = [((oof >= t) & (y_tr == 0)).sum() * COST_FP + ((oof < t) & (y_tr == 1)).sum() * COST_FN for t in thresholds]
best_t = thresholds[np.argmin(costs)]
print("Best threshold:", round(best_t, 2))

joblib.dump({"preprocessor": preprocessor, "model": best, "threshold": best_t}, "churn_model.pkl")

mlflow.set_experiment("Customer Churn")
with mlflow.start_run():
    mlflow.log_params(study.best_params)
    mlflow.log_metric("roc_auc", auc)
    mlflow.log_artifact("churn_model.pkl")

out = X_test.copy()
out["actual_churn"] = y_test.values
out["risk_score"] = p_best
out["action"] = np.where(p_best >= best_t, "Send retention offer", "No action")
out.to_csv("churn_dashboard.csv", index=False)
print("Model saved to churn_model.pkl")

plt.plot(thresholds, costs)
plt.axvline(0.5, ls="--", color="gray", label="default 0.5")
plt.axvline(best_t, ls="--", color="green", label=f"best {best_t:.2f}")
plt.xlabel("Threshold")
plt.ylabel("Total cost")
plt.legend()
plt.show()

rf_pipe = Pipeline([("prep", preprocessor), ("model", RandomForestClassifier(random_state=42))]).fit(X_train, y_train)
perm = permutation_importance(rf_pipe, X_test, y_test, n_repeats=10, scoring="roc_auc", random_state=42)

pd.Series(perm.importances_mean, index=X_test.columns).sort_values().plot(kind="barh")
plt.title("Permutation importance")
plt.show()

sv = shap.TreeExplainer(best)(X_test_t)
if sv.values.ndim == 3:
    sv = sv[:, :, 1]

shap.plots.bar(sv, max_display=8)
shap.plots.waterfall(sv[int(np.argmax(p_best))])
