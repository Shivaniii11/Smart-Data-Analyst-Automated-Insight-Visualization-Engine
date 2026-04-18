import streamlit as st
import pandas as pd

from insights import generate_advanced_insights, explain_insight
from utils import (
    plot_histogram,
    plot_boxplot,
    plot_correlation,
    plot_bar,
    plot_pairplot
)
from report import create_pdf

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Smart Data Analyst", layout="wide")

st.title("🧠 Smart Data Analyst")

file = st.file_uploader("Upload CSV File", type=["csv"])

if file:
    df = pd.read_csv(file)

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Overview",
        "🧠 Insights",
        "📈 Visuals",
        "⚠️ Data Issues",
        "🔮 Prediction"
    ])

    # 📊 Overview
    with tab1:
        st.dataframe(df.head())
        st.write("Shape:", df.shape)
        st.write("Columns:", list(df.columns))

    # 🧠 Insights
    with tab2:
        if st.button("Generate Insights"):
            insights = generate_advanced_insights(df)

            for ins in insights:
                st.write("•", ins)
                st.caption(explain_insight(ins))

            file_path = create_pdf(insights)

            with open(file_path, "rb") as f:
                st.download_button("📥 Download Report", f, file_name="analysis_report.pdf")

    # 📈 Visuals (5+ GRAPHS)
    with tab3:
        st.subheader("📊 Automated Data Visualization")

        num_cols = df.select_dtypes(include='number').columns
        cat_cols = df.select_dtypes(include='object').columns

        if len(num_cols) > 0:
            col = num_cols[0]

            st.write("### 1. Distribution Plot")
            st.pyplot(plot_histogram(df, col))

            st.write("### 2. Box Plot")
            st.pyplot(plot_boxplot(df, col))

        if len(num_cols) > 1:
            st.write("### 3. Correlation Heatmap")
            st.pyplot(plot_correlation(df))

        if len(cat_cols) > 0:
            st.write("### 4. Category Distribution")
            st.pyplot(plot_bar(df, cat_cols[0]))

        if len(num_cols) >= 2:
            st.write("### 5. Pairplot (Feature Relationships)")
            pair_fig = plot_pairplot(df)
            st.pyplot(pair_fig)

    # ⚠️ Data Issues
    with tab4:
        st.write("Missing Values:")
        st.dataframe(df.isnull().sum())

        st.write("Duplicate Rows:", df.duplicated().sum())

    # 🔮 Prediction
    with tab5:
        target = st.selectbox("Select Target Column", df.columns)

        if st.button("Train Model"):
            X = df.drop(target, axis=1)
            y = df[target]

            X = pd.get_dummies(X)

            X_train, X_test, y_train, y_test = train_test_split(X, y)

            model = LinearRegression()
            model.fit(X_train, y_train)

            preds = model.predict(X_test)

            st.success("Model trained successfully!")
            st.write("Sample Predictions:", preds[:5])