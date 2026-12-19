
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Diabetes AI | Prediction Dashboard",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "model" not in st.session_state:
    st.session_state.model = None

if "metrics" not in st.session_state:
    st.session_state.metrics = None

if "feature_columns" not in st.session_state:
    st.session_state.feature_columns = None

if "target_column" not in st.session_state:
    st.session_state.target_column = None

if "data_id" not in st.session_state:
    st.session_state.data_id = None


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

/* Main application background */

.stApp {
    background:
        radial-gradient(circle at 10% 10%,
        rgba(13, 148, 136, 0.12), transparent 30%),
        linear-gradient(135deg, #081321 0%, #101f32 55%, #0b1929 100%);
    color: #e5edf5;
}

/* Main content */

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* Headings */

h1, h2, h3 {
    color: #f0fdfa !important;
    font-weight: 750 !important;
}

/* Paragraphs */

p, label, span {
    color: #cbd5e1;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0c1b2b, #10283a);
    border-right: 1px solid rgba(45, 212, 191, 0.2);
}

/* Metric cards */

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #132c40, #102235);
    border: 1px solid rgba(45, 212, 191, 0.24);
    padding: 20px;
    border-radius: 16px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.18);
    transition: all 0.3s ease;
}

div[data-testid="stMetric"]:hover {
    transform: translateY(-4px);
    border-color: #2dd4bf;
    box-shadow: 0 12px 30px rgba(20,184,166,0.12);
}

div[data-testid="stMetricValue"] {
    color: #5eead4;
    font-weight: 800;
}

/* Buttons */

.stButton > button {
    background: linear-gradient(90deg, #0d9488, #06b6d4);
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 1.4rem;
    font-weight: 700;
    transition: all 0.3s ease;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #14b8a6, #0891b2);
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(20,184,166,0.3);
}

/* Upload box */

[data-testid="stFileUploader"] {
    background: rgba(19, 44, 64, 0.75);
    border: 1px dashed #2dd4bf;
    border-radius: 14px;
    padding: 15px;
}

/* Dataframes */

[data-testid="stDataFrame"] {
    border: 1px solid rgba(45,212,191,0.2);
    border-radius: 12px;
}

/* Tabs */

.stTabs [data-baseweb="tab"] {
    color: #cbd5e1;
    font-weight: 650;
}

.stTabs [aria-selected="true"] {
    color: #5eead4 !important;
}

/* Inputs */

.stSelectbox > div > div,
.stNumberInput input {
    background-color: #142b40;
    border-radius: 9px;
}

/* Custom cards */

.hero-card {
    background: linear-gradient(115deg,
        rgba(13,148,136,0.24),
        rgba(8,145,178,0.12));
    border: 1px solid rgba(45,212,191,0.32);
    padding: 30px;
    border-radius: 20px;
    margin-bottom: 25px;
    box-shadow: 0 12px 35px rgba(0,0,0,0.2);
}

.hero-title {
    font-size: 36px;
    font-weight: 850;
    color: #ccfbf1;
    margin-bottom: 8px;
}

.hero-subtitle {
    color: #b8cbd8;
    font-size: 16px;
    line-height: 1.7;
}

.section-card {
    background: rgba(19,44,64,0.78);
    border: 1px solid rgba(45,212,191,0.18);
    padding: 22px;
    border-radius: 15px;
    margin-bottom: 18px;
}

.result-card {
    background: linear-gradient(135deg,
        rgba(13,148,136,0.25),
        rgba(8,145,178,0.18));
    border: 1px solid #2dd4bf;
    border-radius: 18px;
    padding: 28px;
    text-align: center;
}

.small-note {
    color: #94a3b8;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("# 🩺 Diabetes AI")

    st.caption("INTELLIGENT HEALTH ANALYTICS")

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "🏠 Dashboard",
            "📊 Data Analysis",
            "🤖 Model Performance",
            "🔮 Diabetes Prediction",
            "ℹ️ About Project"
        ]
    )

    st.markdown("---")

    st.markdown("### Technology")

    st.markdown("""
    - Python
    - Streamlit
    - Pandas & NumPy
    - Scikit-learn
    - Decision Tree ML
    - Plotly
    """)

    st.markdown("---")

    st.markdown(
        '<p class="small-note">Diabetes Classification Project | Assignment 6</p>',
        unsafe_allow_html=True
    )


# --------------------------------------------------
# HERO HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero-card">
    <div class="hero-title">
        🩺 Diabetes Prediction Intelligence
    </div>
    <div class="hero-subtitle">
        An interactive machine learning dashboard powered by
        Decision Tree Classification. Explore health data,
        evaluate model performance and generate predictions.
    </div>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# DATA UPLOAD
# --------------------------------------------------

st.markdown("### 📂 Dataset Configuration")

uploaded_file = st.file_uploader(
    "Upload your Diabetes Classification CSV dataset",
    type=["csv"],
    help="Upload the CSV dataset used in your assignment."
)

if uploaded_file is None:

    st.markdown("""
    <div class="section-card">
        <h3>Welcome to Diabetes AI</h3>
        <p>
        Upload your diabetes dataset to unlock the dashboard,
        explore the data, train the Decision Tree model and
        make predictions.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.info("Please upload your CSV dataset to continue.")
    st.stop()


# --------------------------------------------------
# READ DATASET
# --------------------------------------------------

try:

    file_bytes = uploaded_file.getvalue()
    data_id = hash(file_bytes)

    df = pd.read_csv(uploaded_file)

    if df.empty:
        st.error("The uploaded dataset is empty.")
        st.stop()

    if len(df.columns) < 2:
        st.error("Dataset must contain at least one feature and one target column.")
        st.stop()

    # Clear previous model if a different dataset is uploaded

    if st.session_state.data_id != data_id:

        st.session_state.model = None
        st.session_state.metrics = None
        st.session_state.feature_columns = None
        st.session_state.target_column = None
        st.session_state.data_id = data_id

except Exception as e:

    st.error(f"Unable to read dataset: {e}")
    st.stop()


# --------------------------------------------------
# DATA PREPARATION
# --------------------------------------------------

st.markdown("### ⚙️ Model Configuration")

target = st.selectbox(
    "Select the target / outcome column",
    options=df.columns,
    help="Choose the column that represents the diabetes classification."
)

# Remove rows with missing target labels

model_df = df.dropna(subset=[target]).copy()

X = model_df.drop(columns=[target])
y = model_df[target]

if X.shape[1] == 0:
    st.error("Your dataset must contain at least one input feature.")
    st.stop()

if y.nunique() < 2:
    st.error("The target column must contain at least two classes.")
    st.stop()

if len(model_df) < 5:
    st.error("At least 5 labelled records are needed for a train/test split.")
    st.stop()


# --------------------------------------------------
# DASHBOARD PAGE
# --------------------------------------------------

if page == "🏠 Dashboard":

    st.markdown("## 📈 Project Overview")

    st.write(
        "A centralized overview of the uploaded diabetes dataset."
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric("Total Records", f"{len(df):,}")

    with c2:
        st.metric("Total Features", X.shape[1])

    with c3:
        st.metric("Target Classes", y.nunique())

    with c4:
        st.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )

    st.markdown("---")

    left, right = st.columns(2)

    with left:

        st.markdown("### 🎯 Class Distribution")

        class_counts = y.astype(str).value_counts().reset_index()
        class_counts.columns = ["Class", "Count"]

        fig = px.pie(
            class_counts,
            names="Class",
            values="Count",
            hole=0.55,
            color_discrete_sequence=[
                "#2dd4bf",
                "#38bdf8",
                "#818cf8",
                "#fbbf24"
            ]
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=20, b=20)
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        st.markdown("### 📊 Dataset Information")

        info = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isnull().sum().values,
            "Unique Values": df.nunique().values
        })

        st.dataframe(
            info,
            use_container_width=True,
            hide_index=True
        )

    st.markdown("### 🔍 Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )


# --------------------------------------------------
# DATA ANALYSIS PAGE
# --------------------------------------------------

elif page == "📊 Data Analysis":

    st.markdown("## 📊 Exploratory Data Analysis")

    st.markdown(
        "Explore feature distributions, correlations and dataset patterns."
    )

    tab1, tab2, tab3 = st.tabs([
        "Feature Distribution",
        "Correlation Analysis",
        "Data Summary"
    ])

    numeric_df = df.select_dtypes(include=np.number)

    with tab1:

        if numeric_df.empty:

            st.warning("No numerical features found in the dataset.")

        else:

            selected_feature = st.selectbox(
                "Choose a numerical feature",
                numeric_df.columns
            )

            fig = px.histogram(
                df,
                x=selected_feature,
                color=df[target].astype(str),
                marginal="box",
                nbins=30,
                color_discrete_sequence=[
                    "#2dd4bf",
                    "#38bdf8",
                    "#818cf8"
                ],
                title=f"Distribution of {selected_feature}"
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)"
            )

            st.plotly_chart(fig, use_container_width=True)

    with tab2:

        if len(numeric_df.columns) < 2:

            st.warning("At least two numerical columns are needed.")

        else:

            corr = numeric_df.corr()

            fig = px.imshow(
                corr,
                text_auto=".2f",
                color_continuous_scale="Tealgrn",
                title="Feature Correlation Heatmap"
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)"
            )

            st.plotly_chart(fig, use_container_width=True)

    with tab3:

        st.markdown("### Statistical Summary")

        st.dataframe(
            df.describe(include="all").T,
            use_container_width=True
        )

        st.markdown("### Missing Value Analysis")

        missing = df.isnull().sum().reset_index()

        missing.columns = ["Feature", "Missing Values"]

        st.dataframe(
            missing,
            use_container_width=True,
            hide_index=True
        )


# --------------------------------------------------
# MODEL TRAINING
# --------------------------------------------------

elif page == "🤖 Model Performance":

    st.markdown("## 🤖 Decision Tree Model Training")

    st.write(
        "Train a Decision Tree classifier using your uploaded dataset."
    )

    test_size = st.slider(
        "Test data percentage",
        min_value=10,
        max_value=40,
        value=20,
        step=5
    )

    max_depth = st.slider(
        "Decision Tree Maximum Depth",
        min_value=1,
        max_value=20,
        value=5
    )

    criterion = st.selectbox(
        "Splitting Criterion",
        ["gini", "entropy", "log_loss"]
    )

    if st.button(
        "🚀 Train Decision Tree Model",
        use_container_width=True
    ):

        try:

            numeric_columns = X.select_dtypes(
                include=np.number
            ).columns.tolist()

            categorical_columns = [
                col for col in X.columns
                if col not in numeric_columns
            ]

            transformers = []

            if numeric_columns:

                numeric_pipeline = Pipeline([
                    ("imputer", SimpleImputer(strategy="median"))
                ])

                transformers.append(
                    ("numeric", numeric_pipeline, numeric_columns)
                )

            if categorical_columns:

                categorical_pipeline = Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore"))
                ])

                transformers.append(
                    ("categorical", categorical_pipeline, categorical_columns)
                )

            preprocessor = ColumnTransformer(
                transformers=transformers
            )

            model_pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("classifier", DecisionTreeClassifier(
                    max_depth=max_depth,
                    criterion=criterion,
                    random_state=42
                ))
            ])

            class_counts = y.value_counts()

            n_test = int(np.ceil(len(y) * test_size / 100))

            stratify_data = None

            if (
                class_counts.min() >= 2
                and n_test >= y.nunique()
                and len(y) - n_test >= y.nunique()
            ):
                stratify_data = y

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=test_size / 100,
                random_state=42,
                stratify=stratify_data
            )

            model_pipeline.fit(X_train, y_train)

            predictions = model_pipeline.predict(X_test)

            accuracy = accuracy_score(y_test, predictions)

            precision = precision_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            )

            recall = recall_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            )

            f1 = f1_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            )

            st.session_state.model = model_pipeline

            st.session_state.metrics = {
                "Accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
                "F1 Score": f1,
                "X_test": X_test,
                "y_test": y_test,
                "predictions": predictions,
                "classes": model_pipeline.classes_
            }

            st.session_state.feature_columns = X.columns.tolist()
            st.session_state.target_column = target

            st.success("Decision Tree model trained successfully!")

        except Exception as e:

            st.error(f"Model training failed: {e}")

    # Display performance results

    if (
        st.session_state.model is not None
        and st.session_state.target_column == target
    ):

        metrics = st.session_state.metrics

        st.markdown("---")

        st.markdown("### 📊 Model Evaluation Results")

        a, b, c, d = st.columns(4)

        a.metric(
            "Accuracy",
            f"{metrics['Accuracy'] * 100:.2f}%"
        )

        b.metric(
            "Precision",
            f"{metrics['Precision'] * 100:.2f}%"
        )

        c.metric(
            "Recall",
            f"{metrics['Recall'] * 100:.2f}%"
        )

        d.metric(
            "F1 Score",
            f"{metrics['F1 Score'] * 100:.2f}%"
        )

        st.markdown("### 🎯 Confusion Matrix")

        cm = confusion_matrix(
            metrics["y_test"],
            metrics["predictions"],
            labels=metrics["classes"]
        )

        fig = px.imshow(
            cm,
            x=[str(x) for x in metrics["classes"]],
            y=[str(x) for x in metrics["classes"]],
            text_auto=True,
            color_continuous_scale="Tealgrn",
            labels={
                "x": "Predicted Class",
                "y": "Actual Class",
                "color": "Count"
            }
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            title="Actual vs Predicted Classification"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### 📋 Classification Report")

        report = classification_report(
            metrics["y_test"],
            metrics["predictions"],
            output_dict=True,
            zero_division=0
        )

        report_df = pd.DataFrame(report).T

        st.dataframe(
            report_df.round(3),
            use_container_width=True
        )

        st.caption(
            "Metrics are calculated on the held-out test dataset."
        )

    else:

        st.info("Train the model to view its performance dashboard.")


# --------------------------------------------------
# PREDICTION PAGE
# --------------------------------------------------

elif page == "🔮 Diabetes Prediction":

    st.markdown("## 🔮 Intelligent Diabetes Prediction")

    st.write(
        "Enter patient feature values to generate a prediction "
        "using the trained Decision Tree model."
    )

    if (
        st.session_state.model is None
        or st.session_state.target_column != target
    ):

        st.warning(
            "Please train your Decision Tree model first "
            "from the Model Performance page."
        )

    else:

        prediction_model = st.session_state.model

        st.markdown("""
        <div class="section-card">
            <h3>🧑‍⚕️ Patient Information</h3>
            <p>
            Enter the values for each feature below.
            The application will generate a machine learning prediction.
            </p>
        </div>
        """, unsafe_allow_html=True)

        input_values = {}

        prediction_columns = X.columns.tolist()

        with st.form("prediction_form"):

            input_cols = st.columns(2)

            for i, col in enumerate(prediction_columns):

                with input_cols[i % 2]:

                    if col in numeric_columns:

                        median_value = pd.to_numeric(
                            X[col], errors="coerce"
                        ).median()

                        if pd.isna(median_value):
                            median_value = 0.0

                        input_values[col] = st.number_input(
                            col.replace("_", " ").title(),
                            value=float(median_value),
                            format="%.4f",
                            help=f"Enter the value for {col}"
                        )

                    else:

                        choices = (
                            X[col]
                            .dropna()
                            .astype(str)
                            .unique()
                            .tolist()
                        )

                        if not choices:
                            choices = ["Unknown"]

                        input_values[col] = st.selectbox(
                            col.replace("_", " ").title(),
                            choices
                        )

            submit_prediction = st.form_submit_button(
                "✨ Generate Prediction",
                use_container_width=True
            )

        if submit_prediction:

            try:

                input_df = pd.DataFrame(
                    [input_values],
                    columns=prediction_columns
                )

                result = prediction_model.predict(input_df)[0]

                probabilities = prediction_model.predict_proba(
                    input_df
                )[0]

                confidence = float(np.max(probabilities)) * 100

                st.markdown("---")

                st.markdown("### Prediction Result")

                st.markdown(
                    f"""
                    <div class="result-card">
                        <h2>🩺 Predicted Class</h2>
                        <h1 style="color:#5eead4;font-size:42px;">
                            {result}
                        </h1>
                        <p style="font-size:18px;">
                            Model confidence: {confidence:.2f}%
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.progress(
                    min(max(confidence / 100, 0.0), 1.0)
                )

                probability_df = pd.DataFrame({
                    "Class": [
                        str(c) for c in prediction_model.classes_
                    ],
                    "Probability": probabilities
                })

                fig = px.bar(
                    probability_df,
                    x="Class",
                    y="Probability",
                    color="Class",
                    text=probability_df["Probability"].map(
                        lambda v: f"{v * 100:.1f}%"
                    ),
                    color_discrete_sequence=[
                        "#2dd4bf",
                        "#38bdf8",
                        "#818cf8",
                        "#fbbf24"
                    ],
                    title="Prediction Probability by Class"
                )

                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    yaxis_tickformat=".0%"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.caption(
                    "This is an educational machine learning result, "
                    "not a medical diagnosis. Model confidence is not "
                    "a measure of clinical certainty."
                )

            except Exception as e:

                st.error(f"Prediction failed: {e}")


# --------------------------------------------------
# ABOUT PAGE
# --------------------------------------------------

elif page == "ℹ️ About Project":

    st.markdown("## ℹ️ About This Project")

    st.markdown("""
    <div class="section-card">
        <h3>🩺 Diabetes Classification Using Decision Tree</h3>

        <p>
        This project demonstrates the application of machine learning
        for diabetes classification using a Decision Tree algorithm.
        </p>

        <p>
        The application provides an interactive environment for
        dataset exploration, model training, evaluation and
        prediction.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### ⚙️ Project Workflow")

    st.markdown("""
    1. Upload the diabetes dataset.
    2. Select the target column.
    3. Explore the dataset and its features.
    4. Train a Decision Tree classification model.
    5. Evaluate model performance.
    6. Enter feature values to generate predictions.
    """)

    st.markdown("### 🛠 Technologies Used")

    col1, col2, col3 = st.columns(3)

    col1.markdown("""
    <div class="section-card">
        <h3>🐍 Python</h3>
        <p>Programming and data processing.</p>
    </div>
    """, unsafe_allow_html=True)

    col2.markdown("""
    <div class="section-card">
        <h3>🤖 Scikit-learn</h3>
        <p>Machine learning and classification.</p>
    </div>
    """, unsafe_allow_html=True)

    col3.markdown("""
    <div class="section-card">
        <h3>📊 Streamlit</h3>
        <p>Interactive web dashboard.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.caption(
        "Academic Machine Learning Project | Data Science Assignment 6"
    )

</>
