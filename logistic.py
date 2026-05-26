import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import joblib
import os
import time
import warnings

from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    GridSearchCV
)

from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    LabelEncoder
)

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    roc_auc_score
)

warnings.filterwarnings("ignore")

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="AI Logistic Regression Studio",
    page_icon="🚀",
    layout="wide"
)

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
    background-color: #0f172a;
    color: white;
}

.main-title {
    font-size: 50px;
    font-weight: bold;
    text-align: center;
    background: linear-gradient(to right, #38bdf8, #818cf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: fadeIn 2s ease-in;
}

.stButton>button {
    width: 100%;
    border-radius: 12px;
    background: linear-gradient(to right,#3b82f6,#8b5cf6);
    color: white;
    font-weight: bold;
    border: none;
    height: 50px;
    transition: 0.3s;
}

.stButton>button:hover {
    transform: scale(1.03);
}

@keyframes fadeIn {
    from {
        opacity: 0;
        transform: translateY(-20px);
    }

    to {
        opacity: 1;
        transform: translateY(0px);
    }
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# TITLE
# =========================================================

st.markdown(
    "<h1 class='main-title'>🚀 AI Logistic Regression ML Studio</h1>",
    unsafe_allow_html=True
)

st.write("### Complete Machine Learning Workflow with MLflow")

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("⚙️ Settings")

uploaded_file = st.sidebar.file_uploader(
    "📂 Upload CSV Dataset",
    type=["csv"]
)

# =========================================================
# LOAD DATA
# =========================================================

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.sidebar.success("Dataset Uploaded Successfully")

else:

    from sklearn.datasets import load_breast_cancer

    data = load_breast_cancer()

    df = pd.DataFrame(
        data.data,
        columns=data.feature_names
    )

    df["target"] = data.target

# =========================================================
# DATA OVERVIEW
# =========================================================

st.markdown("## 📊 Dataset Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Rows", df.shape[0])
c2.metric("Columns", df.shape[1])
c3.metric("Missing Values", int(df.isnull().sum().sum()))
c4.metric("Duplicates", int(df.duplicated().sum()))

st.dataframe(df.head())

# =========================================================
# DATA CLEANING
# =========================================================

st.markdown("## 🧹 Data Cleaning")

col1, col2, col3 = st.columns(3)

with col1:
    remove_duplicates = st.checkbox("Remove Duplicates")

with col2:
    fill_missing = st.checkbox("Handle Missing Values")

with col3:
    remove_outliers = st.checkbox("Remove Outliers")

# =========================================================
# REMOVE DUPLICATES
# =========================================================

if remove_duplicates:

    before = df.shape[0]

    df = df.drop_duplicates()

    after = df.shape[0]

    st.success(f"Removed {before-after} duplicate rows")

# =========================================================
# HANDLE MISSING VALUES
# =========================================================

if fill_missing:

    for col in df.columns:

        if df[col].dtype == "object":

            df[col] = df[col].fillna(
                df[col].mode()[0]
            )

        else:

            df[col] = df[col].fillna(
                df[col].mean()
            )

    st.success("Missing Values Filled")

# =========================================================
# REMOVE OUTLIERS
# =========================================================

if remove_outliers:

    numeric_cols = df.select_dtypes(
        include=np.number
    ).columns

    for col in numeric_cols:

        Q1 = df[col].quantile(0.25)

        Q3 = df[col].quantile(0.75)

        IQR = Q3 - Q1

        lower = Q1 - 1.5 * IQR

        upper = Q3 + 1.5 * IQR

        df = df[
            (df[col] >= lower) &
            (df[col] <= upper)
        ]

    st.success("Outliers Removed")

# =========================================================
# TARGET COLUMN
# =========================================================

st.markdown("## 🎯 Target Selection")

target = st.selectbox(
    "Select Target Column",
    df.columns
)

# =========================================================
# ENCODING
# =========================================================

label_encoders = {}

for col in df.select_dtypes(include="object").columns:

    le = LabelEncoder()

    df[col] = le.fit_transform(
        df[col].astype(str)
    )

    label_encoders[col] = le

# =========================================================
# FEATURES & TARGET
# =========================================================

X = df.drop(columns=[target])

y = df[target]

# =========================================================
# AUTO TARGET DETECTION
# =========================================================

unique_values = y.nunique()

st.write(f"### Unique Target Values: {unique_values}")

# =========================================================
# HANDLE REGRESSION-LIKE TARGET
# =========================================================

if unique_values > 20:

    st.warning("""
    ⚠️ Your target appears to be continuous numeric data.

    Logistic Regression requires classification labels.

    Automatically converting target into categories.
    """)

    number_of_bins = st.slider(
        "Select Number of Classes",
        2,
        10,
        3
    )

    y = pd.qcut(
        y,
        q=number_of_bins,
        labels=False,
        duplicates="drop"
    )

    st.success(
        f"Converted target into {number_of_bins} classes"
    )

# =========================================================
# FEATURE SELECTION
# =========================================================

st.markdown("## 🧠 Feature Selection")

selected_features = st.multiselect(
    "Choose Features",
    X.columns,
    default=X.columns[:min(10, len(X.columns))]
)

X = X[selected_features]

# =========================================================
# SCALER OPTION
# =========================================================

scaler_option = st.selectbox(
    "Select Scaling Method",
    ["StandardScaler", "MinMaxScaler"]
)

# =========================================================
# VISUALIZATION
# =========================================================

st.markdown("## 📈 Interactive Visualization")

selected_feature = st.selectbox(
    "Select Feature",
    X.columns
)

col1, col2 = st.columns(2)

with col1:

    fig1 = px.histogram(
        df,
        x=selected_feature,
        color=target,
        template="plotly_dark",
        title="Feature Distribution"
    )

    st.plotly_chart(
        fig1,
        use_container_width=True
    )

with col2:

    fig2 = px.box(
        df,
        y=selected_feature,
        color=target,
        template="plotly_dark",
        title="Outlier Analysis"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

# =========================================================
# HEATMAP
# =========================================================

st.markdown("## 🔥 Correlation Heatmap")

fig3, ax = plt.subplots(figsize=(12,8))

sns.heatmap(
    df.corr(),
    cmap="coolwarm",
    ax=ax
)

st.pyplot(fig3)

# =========================================================
# TEST SIZE
# =========================================================

test_size = st.slider(
    "Test Size",
    0.1,
    0.5,
    0.2
)

# =========================================================
# SAFE TRAIN TEST SPLIT
# =========================================================

class_counts = pd.Series(y).value_counts()

st.write("## 📌 Class Distribution")

st.dataframe(class_counts)

min_class_count = class_counts.min()

if min_class_count >= 2:

    stratify_option = y

    st.success("Using Stratified Split")

else:

    stratify_option = None

    st.warning("""
    ⚠️ Some classes contain only one sample.

    Stratified split disabled automatically.
    """)

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=test_size,

    random_state=42,

    stratify=stratify_option

)

# =========================================================
# MODEL SETTINGS
# =========================================================

st.markdown("## 🤖 Model Configuration")

m1, m2, m3 = st.columns(3)

with m1:

    C = st.slider(
        "Regularization (C)",
        0.01,
        10.0,
        1.0
    )

with m2:

    max_iter = st.slider(
        "Max Iterations",
        100,
        5000,
        1000
    )

with m3:

    solver = st.selectbox(
        "Solver",
        ["lbfgs", "liblinear"]
    )

# =========================================================
# HYPERPARAMETER TUNING
# =========================================================

hyper_tuning = st.checkbox(
    "Enable Hyperparameter Tuning"
)

# =========================================================
# TRAIN MODEL
# =========================================================

if st.button("🚀 Train Model"):

    progress = st.progress(0)

    for i in range(100):

        time.sleep(0.01)

        progress.progress(i + 1)

    # =====================================================
    # SCALER
    # =====================================================

    if scaler_option == "StandardScaler":

        scaler = StandardScaler()

    else:

        scaler = MinMaxScaler()

    # =====================================================
    # PIPELINE
    # =====================================================

    pipeline = Pipeline([

        (
            "imputer",
            SimpleImputer(strategy="mean")
        ),

        (
            "scaler",
            scaler
        ),

        (
            "classifier",
            LogisticRegression(
                C=C,
                max_iter=max_iter,
                solver=solver
            )
        )

    ])

    # =====================================================
    # MLFLOW
    # =====================================================

    mlflow.set_experiment(
        "AI_Logistic_Regression_Project"
    )

    with mlflow.start_run():

        if hyper_tuning:

            param_grid = {

                "classifier__C": [0.01, 0.1, 1, 10],

                "classifier__solver": [
                    "lbfgs",
                    "liblinear"
                ]

            }

            grid = GridSearchCV(
                pipeline,
                param_grid,
                cv=5,
                scoring="accuracy"
            )

            grid.fit(X_train, y_train)

            model = grid.best_estimator_

            st.success("Best Parameters Found")

            st.write(grid.best_params_)

        else:

            model = pipeline

            model.fit(X_train, y_train)

        # =================================================
        # PREDICTIONS
        # =================================================

        y_pred = model.predict(X_test)

        y_prob = model.predict_proba(X_test)

        # =================================================
        # METRICS
        # =================================================

        accuracy = accuracy_score(
            y_test,
            y_pred
        )

        precision = precision_score(
            y_test,
            y_pred,
            average="weighted"
        )

        recall = recall_score(
            y_test,
            y_pred,
            average="weighted"
        )

        f1 = f1_score(
            y_test,
            y_pred,
            average="weighted"
        )

        # =================================================
        # ROC AUC SAFE
        # =================================================

        try:

            if len(np.unique(y)) == 2:

                roc_auc = roc_auc_score(
                    y_test,
                    y_prob[:,1]
                )

            else:

                roc_auc = roc_auc_score(
                    y_test,
                    y_prob,
                    multi_class="ovr"
                )

        except:

            roc_auc = 0

        # =================================================
        # CROSS VALIDATION SAFE
        # =================================================

        try:

            cv_scores = cross_val_score(
                model,
                X,
                y,
                cv=5
            )

            cv_mean = cv_scores.mean()

        except:

            cv_scores = [0]

            cv_mean = 0

        # =================================================
        # LOGGING
        # =================================================

        mlflow.log_param("C", C)
        mlflow.log_param("solver", solver)
        mlflow.log_param("max_iter", max_iter)

        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("roc_auc", roc_auc)
        mlflow.log_metric("cv_accuracy", cv_mean)

        mlflow.sklearn.log_model(
            model,
            "model"
        )

        # =================================================
        # SAVE MODEL
        # =================================================

        os.makedirs(
            "saved_models",
            exist_ok=True
        )

        joblib.dump(
            model,
            "saved_models/logistic_model.pkl"
        )

        # =================================================
        # DISPLAY METRICS
        # =================================================

        st.markdown("## 📌 Model Performance")

        d1, d2, d3, d4, d5 = st.columns(5)

        d1.metric(
            "Accuracy",
            f"{accuracy:.4f}"
        )

        d2.metric(
            "Precision",
            f"{precision:.4f}"
        )

        d3.metric(
            "Recall",
            f"{recall:.4f}"
        )

        d4.metric(
            "F1 Score",
            f"{f1:.4f}"
        )

        d5.metric(
            "ROC AUC",
            f"{roc_auc:.4f}"
        )

        # =================================================
        # CONFUSION MATRIX
        # =================================================

        st.markdown("## 🧩 Confusion Matrix")

        cm = confusion_matrix(
            y_test,
            y_pred
        )

        fig4, ax = plt.subplots(figsize=(6,5))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax
        )

        st.pyplot(fig4)

        # =================================================
        # ROC CURVE
        # =================================================

        if len(np.unique(y)) == 2:

            st.markdown("## 📈 ROC Curve")

            fpr, tpr, _ = roc_curve(
                y_test,
                y_prob[:,1]
            )

            roc_auc_value = auc(
                fpr,
                tpr
            )

            fig5 = go.Figure()

            fig5.add_trace(
                go.Scatter(
                    x=fpr,
                    y=tpr,
                    mode="lines",
                    name=f"AUC = {roc_auc_value:.4f}"
                )
            )

            fig5.add_trace(
                go.Scatter(
                    x=[0,1],
                    y=[0,1],
                    mode="lines",
                    line=dict(dash="dash"),
                    name="Random"
                )
            )

            fig5.update_layout(
                template="plotly_dark"
            )

            st.plotly_chart(
                fig5,
                use_container_width=True
            )

        # =================================================
        # FEATURE IMPORTANCE
        # =================================================

        st.markdown("## ⭐ Feature Importance")

        coefficients = np.abs(
            model.named_steps["classifier"].coef_[0]
        )

        importance_df = pd.DataFrame({

            "Feature": X.columns,
            "Importance": coefficients

        })

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=False
        )

        fig6 = px.bar(
            importance_df,
            x="Importance",
            y="Feature",
            orientation="h",
            template="plotly_dark"
        )

        st.plotly_chart(
            fig6,
            use_container_width=True
        )

        # =================================================
        # CROSS VALIDATION
        # =================================================

        st.markdown("## ✅ Cross Validation")

        fig7 = px.line(
            x=list(range(1, len(cv_scores)+1)),
            y=cv_scores,
            markers=True,
            template="plotly_dark",
            title="Cross Validation Accuracy"
        )

        st.plotly_chart(
            fig7,
            use_container_width=True
        )

        # =================================================
        # CLASSIFICATION REPORT
        # =================================================

        st.markdown("## 📋 Classification Report")

        report = classification_report(
            y_test,
            y_pred,
            output_dict=True
        )

        report_df = pd.DataFrame(report).transpose()

        st.dataframe(report_df)

        # =================================================
        # DOWNLOAD MODEL
        # =================================================

        st.markdown("## ⬇️ Download Model")

        with open(
            "saved_models/logistic_model.pkl",
            "rb"
        ) as file:

            st.download_button(
                label="Download Trained Model",
                data=file,
                file_name="logistic_model.pkl",
                mime="application/octet-stream"
            )

        st.success("🎉 Model Training Completed Successfully")

        st.info("Run MLflow using command: mlflow ui")