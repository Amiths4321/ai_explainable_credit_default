import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(
    page_title="Credit Default Prediction", page_icon="🏦", layout="wide"
)

st.title("🏦 Explainable Credit Default Prediction")
st.write("Explore borrower information and understand credit default predictions.")

st.divider()

# Sidebar
st.sidebar.title("Navigation")

page = st.sidebar.selectbox(
    "Choose a section",
    [
        "Home",
        "Dataset Overview",
        "Borrower Prediction",
        "Model Evaluation",
        "Model Explanations",
        "Fairness Analysis",
    ],
)

# Dataset path
DATA_PATH = Path(__file__).parent / "data" / "borrowers.csv"

if page == "Home":
    st.header("Welcome")

    st.write("""
    This project uses machine learning to predict
    whether a borrower may default on a loan.

    It also investigates why a model makes a prediction.
    """)

    st.info(
        "Educational research project. Predictions are not actual lending decisions."
    )

elif page == "Dataset Overview":
    st.header("Borrower Dataset")

    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)

        st.write("Dataset preview:")
        st.dataframe(df)

        col1, col2 = st.columns(2)

        col1.metric("Total borrowers", len(df))
        col2.metric("Total columns", len(df.columns))

        st.subheader("Default distribution")
        st.bar_chart(df["defaulted"].value_counts())

    else:
        st.error("Dataset not found. Check data/borrowers.csv.")

elif page == "Borrower Prediction":
    st.header("Borrower Default Prediction")

    st.write("Enter the borrower's information:")

    with st.form("borrower_form"):
        income = st.number_input("Annual Income", min_value=1, value=85000)

        loan_amount = st.number_input("Loan Amount", min_value=1, value=200000)

        credit_score = st.number_input(
            "Credit Score", min_value=1, max_value=900, value=720
        )

        debt_to_income = st.number_input(
            "Debt-to-Income Ratio", min_value=0.0, max_value=1.0, value=0.28
        )

        employment_years = st.number_input("Employment Years", min_value=0, value=6)

        submitted = st.form_submit_button("Submit")

    if submitted:
        st.info(
            "Applicant information received. "
            "Model prediction will be connected in a later stage."
        )

elif page == "Model Evaluation":
    st.header("Model Evaluation")
    st.info("Baseline and model metrics will appear here after training.")

elif page == "Model Explanations":
    st.header("Model Explanations")
    st.info("Logistic Regression and SHAP explanations will appear here.")

elif page == "Fairness Analysis":
    st.header("Fairness Analysis")
    st.info("Group-based error analysis will appear here.")
