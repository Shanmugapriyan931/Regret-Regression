"""
Heart Disease Risk — Ridge Regression App
------------------------------------------
Deployable Streamlit app based on Regret_Regression.ipynb.

Pipeline (matches the notebook exactly):
  1. Load data, drop NA + duplicate rows
  2. Split into X (features) / y (target)
  3. One-hot encode categoricals with pd.get_dummies(drop_first=True)
  4. Train/test split (80/20, random_state=42)
  5. StandardScaler on features
  6. GridSearchCV over Ridge alphas [0.001, 0.01, 0.1, 1, 10, 100], cv=5, scoring='r2'
  7. Report MSE / MAE / R2, feature importance, and serve live predictions

Run locally:
    streamlit run app.py

Deploy:
    Push this file + requirements.txt to a repo and deploy on Streamlit
    Community Cloud, or containerize with the Dockerfile-style command:
        streamlit run app.py --server.port $PORT --server.address 0.0.0.0
"""

import io

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Heart Disease Risk — Ridge Regression", layout="wide")

TARGET_COL = "target"
REQUIRED_COLS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target",
]

# Human-friendly ranges/choices for the manual input form.
FEATURE_SPECS = {
    "age":      {"label": "Age", "type": "int", "min": 18, "max": 100, "default": 54},
    "sex":      {"label": "Sex", "type": "cat", "options": {"Female": 0, "Male": 1}, "default": "Male"},
    "cp":       {"label": "Chest pain type (0-3)", "type": "int", "min": 0, "max": 3, "default": 1},
    "trestbps": {"label": "Resting blood pressure (mm Hg)", "type": "int", "min": 80, "max": 220, "default": 130},
    "chol":     {"label": "Serum cholesterol (mg/dl)", "type": "int", "min": 100, "max": 600, "default": 246},
    "fbs":      {"label": "Fasting blood sugar > 120 mg/dl", "type": "cat", "options": {"No": 0, "Yes": 1}, "default": "No"},
    "restecg":  {"label": "Resting ECG results (0-2)", "type": "int", "min": 0, "max": 2, "default": 1},
    "thalach":  {"label": "Max heart rate achieved", "type": "int", "min": 60, "max": 220, "default": 150},
    "exang":    {"label": "Exercise induced angina", "type": "cat", "options": {"No": 0, "Yes": 1}, "default": "No"},
    "oldpeak":  {"label": "ST depression (oldpeak)", "type": "float", "min": 0.0, "max": 7.0, "default": 1.0, "step": 0.1},
    "slope":    {"label": "Slope of peak exercise ST segment (0-2)", "type": "int", "min": 0, "max": 2, "default": 1},
    "ca":       {"label": "Number of major vessels colored (0-4)", "type": "int", "min": 0, "max": 4, "default": 0},
    "thal":     {"label": "Thalassemia (0-3)", "type": "int", "min": 0, "max": 3, "default": 2},
}


@st.cache_data(show_spinner=False)
def load_and_clean(file_bytes: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(file_bytes))
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Uploaded CSV is missing required columns: {missing}. "
            f"Expected columns: {REQUIRED_COLS}"
        )
    df = df.dropna()
    df = df.drop_duplicates()
    return df


@st.cache_resource(show_spinner="Training model...")
def train_pipeline(df: pd.DataFrame):
    X = df.drop(TARGET_COL, axis=1)
    y = df[TARGET_COL]

    # One-hot encode any categorical columns exactly as in the notebook.
    X = pd.get_dummies(X, drop_first=True)
    feature_columns = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    param_grid = {"alpha": [0.001, 0.01, 0.1, 1, 10, 100]}
    grid_search = GridSearchCV(Ridge(), param_grid, cv=5, scoring="r2")
    grid_search.fit(X_train_scaled, y_train)
    model = grid_search.best_estimator_

    y_pred_train = model.predict(X_train_scaled)
    y_pred_test = model.predict(X_test_scaled)

    metrics = {
        "best_alpha": grid_search.best_params_["alpha"],
        "train": {
            "MSE": mean_squared_error(y_train, y_pred_train),
            "MAE": mean_absolute_error(y_train, y_pred_train),
            "R2": r2_score(y_train, y_pred_train),
        },
        "test": {
            "MSE": mean_squared_error(y_test, y_pred_test),
            "MAE": mean_absolute_error(y_test, y_pred_test),
            "R2": r2_score(y_test, y_pred_test),
        },
    }

    feature_importance = (
        pd.DataFrame({"Feature": feature_columns, "Importance": model.coef_})
        .sort_values(by="Importance", ascending=False)
        .reset_index(drop=True)
    )

    return model, scaler, feature_columns, metrics, feature_importance


def build_input_row(feature_columns: list[str]) -> pd.DataFrame:
    st.subheader("Enter patient values")
    cols = st.columns(3)
    values = {}
    for i, (col_name, spec) in enumerate(FEATURE_SPECS.items()):
        target_col = cols[i % 3]
        with target_col:
            if spec["type"] == "int":
                values[col_name] = st.number_input(
                    spec["label"], min_value=spec["min"], max_value=spec["max"],
                    value=spec["default"], step=1, key=f"in_{col_name}",
                )
            elif spec["type"] == "float":
                values[col_name] = st.number_input(
                    spec["label"], min_value=spec["min"], max_value=spec["max"],
                    value=spec["default"], step=spec.get("step", 0.1), key=f"in_{col_name}",
                )
            elif spec["type"] == "cat":
                choice = st.selectbox(
                    spec["label"], list(spec["options"].keys()),
                    index=list(spec["options"].keys()).index(spec["default"]),
                    key=f"in_{col_name}",
                )
                values[col_name] = spec["options"][choice]

    raw_row = pd.DataFrame([values])
    # Re-apply the same dummy-encoding, aligned to the training columns.
    encoded = pd.get_dummies(raw_row, drop_first=True)
    encoded = encoded.reindex(columns=feature_columns, fill_value=0)
    return encoded


def main():
    st.title("❤️ Heart Disease Risk — Ridge Regression")
    st.caption(
        "Deployed from the Regret_Regression notebook: Ridge regression "
        "(tuned via GridSearchCV) predicting heart-disease risk score from "
        "clinical features."
    )

    with st.sidebar:
        st.header("1. Training data")
        st.write(
            "Upload the heart-disease CSV used for training "
            f"(must contain columns: `{', '.join(REQUIRED_COLS)}`)."
        )
        uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
        st.divider()
        st.caption(
            "This app retrains the pipeline once per uploaded dataset "
            "(cached), exactly reproducing the notebook's preprocessing, "
            "scaling, and Ridge/GridSearchCV steps."
        )

    if uploaded_file is None:
        st.info("👈 Upload the training CSV in the sidebar to get started.")
        st.stop()

    try:
        df = load_and_clean(uploaded_file.getvalue())
    except ValueError as e:
        st.error(str(e))
        st.stop()

    model, scaler, feature_columns, metrics, feature_importance = train_pipeline(df)

    tab_predict, tab_metrics, tab_data = st.tabs(
        ["🔮 Predict", "📊 Model performance", "🗂 Data preview"]
    )

    with tab_predict:
        input_row = build_input_row(feature_columns)
        if st.button("Predict risk score", type="primary"):
            scaled_input = scaler.transform(input_row)
            prediction = model.predict(scaled_input)[0]
            prediction_clamped = float(np.clip(prediction, 0, 1))
            st.metric("Predicted risk score (0 = low, 1 = high)", f"{prediction_clamped:.3f}")
            st.caption(
                "Note: the underlying model is a linear regressor trained on a "
                "0/1 target, so the output is a continuous score, not a "
                "calibrated probability. This app is for demonstration only "
                "and is not a medical diagnostic tool."
            )

    with tab_metrics:
        st.write(f"**Best Ridge alpha (via GridSearchCV):** {metrics['best_alpha']}")
        col_train, col_test = st.columns(2)
        with col_train:
            st.markdown("**Training results**")
            st.table(pd.DataFrame(metrics["train"], index=["Value"]).T)
        with col_test:
            st.markdown("**Test results**")
            st.table(pd.DataFrame(metrics["test"], index=["Value"]).T)

        st.markdown("**Feature importance (Ridge coefficients)**")
        st.bar_chart(feature_importance.set_index("Feature"))
        st.dataframe(feature_importance, use_container_width=True)

    with tab_data:
        st.write(f"Rows after dropna + drop_duplicates: **{len(df)}**")
        st.dataframe(df, use_container_width=True)


if __name__ == "__main__":
    main()
