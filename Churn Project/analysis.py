import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats

df = pd.read_csv("Telco-Customer-Churn.csv")

print(df.shape)
df.info()
print(df.isnull().sum())
print(df.head())

df = df.drop_duplicates()
df["Contract"] = df["Contract"].str.strip().str.lower()
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["churn"] = (df["Churn"] == "Yes").astype(int)
df = df.drop(columns="Churn")
print(df.shape)
print("Blank TotalCharges turned into NaN:", df["TotalCharges"].isnull().sum())

print(df["churn"].value_counts(normalize=True))
print(df.groupby("InternetService")["churn"].mean())

sns.barplot(data=df, x="Contract", y="churn")
plt.title("Churn rate by contract")
plt.show()

sns.histplot(data=df, x="tenure", bins=20)
plt.title("Tenure distribution")
plt.show()

tenure_band = pd.cut(df["tenure"], bins=[0, 12, 24, 48, 72], include_lowest=True)
rate = df.pivot_table(index=tenure_band, columns="Contract", values="churn", aggfunc="mean", observed=True)

sns.heatmap(rate, annot=True, fmt=".0%", cmap="Reds")
plt.title("Churn rate by tenure and contract")
plt.show()

print(df[["tenure", "MonthlyCharges", "TotalCharges", "churn"]].corr().round(2))

table = pd.crosstab(df["Contract"], df["churn"])
chi2 = stats.chi2_contingency(table)[0]
print("Cramer's V (Contract vs churn):", round(np.sqrt(chi2 / (table.to_numpy().sum() * (min(table.shape) - 1))), 3))

sns.boxplot(data=df, x="Contract", y="MonthlyCharges", hue="churn")
plt.title("Monthly charges by contract and churn")
plt.show()

churners = df.loc[df["churn"] == 1, "MonthlyCharges"]
stayers = df.loc[df["churn"] == 0, "MonthlyCharges"]

print("Welch t-test p-value:", stats.ttest_ind(churners, stayers, equal_var=False)[1])
print("Mann-Whitney p-value:", stats.mannwhitneyu(churners, stayers)[1])
print("Cohen's d:", (churners.mean() - stayers.mean()) / np.sqrt((churners.var() + stayers.var()) / 2))
