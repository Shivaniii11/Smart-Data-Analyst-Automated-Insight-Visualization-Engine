import pandas as pd
import numpy as np

def generate_advanced_insights(df):
    insights = []

    insights.append(f"Dataset contains {df.shape[0]} rows and {df.shape[1]} columns.")

    num_cols = df.select_dtypes(include=np.number).columns
    cat_cols = df.select_dtypes(include='object').columns

    insights.append(f"{len(num_cols)} numerical columns and {len(cat_cols)} categorical columns detected.")

    # Missing values
    missing = df.isnull().sum()
    for col in missing[missing > 0].index:
        insights.append(f"Column '{col}' has {missing[col]} missing values.")

    # Skewness
    for col in num_cols:
        skew = df[col].skew()
        if skew > 1:
            insights.append(f"'{col}' is highly right-skewed.")
        elif skew < -1:
            insights.append(f"'{col}' is highly left-skewed.")

    # Outliers
    for col in num_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1

        outliers = df[(df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)]

        if len(outliers) > 0:
            insights.append(f"{len(outliers)} outliers detected in '{col}'.")

    # Correlation
    corr = df.corr(numeric_only=True)
    for col in corr.columns:
        for row in corr.index:
            if col != row and abs(corr.loc[col, row]) > 0.7:
                insights.append(f"Strong relationship: '{col}' vs '{row}' ({corr.loc[col, row]:.2f})")

    return insights


def explain_insight(insight):
    if "skewed" in insight:
        return "Values are unevenly distributed; few extreme values exist."
    if "outliers" in insight:
        return "These unusual values may affect analysis or model accuracy."
    if "Strong relationship" in insight:
        return "Variables are highly related and move together."
    if "missing" in insight:
        return "Missing data should be handled to improve results."
    return "General dataset observation."