
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 Diabetes Classification")
st.write("Decision Tree Machine Learning Prediction App")

st.sidebar.header("About")
st.sidebar.write(
    "This application demonstrates diabetes classification "
    "using a Decision Tree model."
)

st.info(
    "Upload your diabetes dataset CSV to train the model "
    "and make predictions."
)

uploaded_file = st.file_uploader(
    "Upload Diabetes Dataset",
    type=["csv"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.write("Dataset shape:", df.shape)

    target = st.selectbox(
        "Select target column",
        df.columns
    )

    if st.button("Train Decision Tree Model"):
        X = df.drop(columns=[target])
        y = df[target]

        X = pd.get_dummies(X)
        X = X.fillna(X.median())

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = DecisionTreeClassifier(random_state=42)
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)

        st.success("Model trained successfully!")
        st.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

        st.subheader("Make a Prediction")

        input_values = {}

        for col in X.columns:
            input_values[col] = st.number_input(
                col,
                value=float(X[col].median())
            )

        if st.button("Predict Diabetes"):
            input_df = pd.DataFrame([input_values])
            result = model.predict(input_df)[0]

            st.success(f"Predicted Class: {result}")
