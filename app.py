
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from xgboost import XGBClassifier

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Predictive Maintenance RCA",
    page_icon="⚙️",
    layout="wide"
)

# ==========================================
# 2. LOAD TRAINED MODELS
# ==========================================

@st.cache_resource
def load_models():

    rf_model = joblib.load("random_forest_model.pkl")

    xgb_model = XGBClassifier()
    xgb_model.load_model("xgboost_model.json")

    preprocessor = joblib.load("preprocessor.pkl")

    return rf_model, xgb_model, preprocessor


try:
    rf_model, xgb_model, preprocessor = load_models()

except Exception as e:
    st.error("Unable to load the trained models.")
    st.exception(e)
    st.stop()


# ==========================================
# 3. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("⚙️ Predictive Maintenance")
st.sidebar.caption("AI-Based Machine Failure Prediction")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Failure Prediction",
        "Model Performance",
        "Noise Analysis"
    ]
)

st.sidebar.divider()

st.sidebar.success("Models Loaded Successfully")

st.sidebar.caption("Dataset: AI4I 2020")
st.sidebar.caption("Project: Predictive Maintenance RCA")


# ==========================================
# 4. OVERVIEW PAGE
# ==========================================

if page == "Overview":

    st.title("⚙️ Predictive Maintenance Using Machine Learning")

    st.write(
        "An intelligent machine failure prediction system "
        "using machine operating parameters and sensor data."
    )

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", "10,000")
    col2.metric("Failure Records", "339")
    col3.metric("Normal Records", "9,661")
    col4.metric("Failure Rate", "3.39%")

    st.divider()

    st.subheader("Project Objectives")

    st.markdown("""
    - Predict potential machine failures.
    - Compare multiple machine learning algorithms.
    - Evaluate model performance.
    - Analyze the effect of simulated sensor noise.
    - Support data-driven maintenance decisions.
    """)

    st.subheader("Machine Sensor Parameters")

    sensor_data = pd.DataFrame({
        "Sensor Parameter": [
            "Air Temperature",
            "Process Temperature",
            "Rotational Speed",
            "Torque",
            "Tool Wear"
        ],
        "Unit": [
            "Kelvin (K)",
            "Kelvin (K)",
            "RPM",
            "Newton-metre (Nm)",
            "Minutes"
        ]
    })

    st.dataframe(
        sensor_data,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "This project uses the synthetic AI4I 2020 dataset. "
        "Predictions are experimental model outputs and are "
        "not verified real-world machine diagnoses."
    )


# ==========================================
# 5. FAILURE PREDICTION PAGE
# ==========================================

elif page == "Failure Prediction":

    st.title("🔍 Machine Failure Prediction")

    st.write(
        "Enter the machine operating parameters "
        "to estimate its failure probability."
    )

    model_choice = st.selectbox(
        "Choose Prediction Model",
        ["Random Forest", "XGBoost"]
    )

    st.divider()

    st.subheader("Enter Machine Sensor Values")

    col1, col2 = st.columns(2)

    with col1:

        machine_type = st.selectbox(
            "Machine Type",
            ["L", "M", "H"]
        )

        air_temp = st.number_input(
            "Air Temperature (K)",
            min_value=290.0,
            max_value=310.0,
            value=300.0,
            step=0.1
        )

        process_temp = st.number_input(
            "Process Temperature (K)",
            min_value=300.0,
            max_value=320.0,
            value=310.0,
            step=0.1
        )

    with col2:

        rotational_speed = st.number_input(
            "Rotational Speed (RPM)",
            min_value=1000,
            max_value=3000,
            value=1500
        )

        torque = st.number_input(
            "Torque (Nm)",
            min_value=3.0,
            max_value=80.0,
            value=40.0,
            step=0.1
        )

        tool_wear = st.number_input(
            "Tool Wear (Minutes)",
            min_value=0,
            max_value=300,
            value=100
        )

    st.divider()

    threshold = st.slider(
        "Failure Probability Threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.05
    )

    predict_button = st.button(
        "Predict Machine Failure",
        type="primary",
        use_container_width=True
    )

    if predict_button:

        input_data = pd.DataFrame({
            "Type": [machine_type],
            "Air temperature [K]": [air_temp],
            "Process temperature [K]": [process_temp],
            "Rotational speed [rpm]": [rotational_speed],
            "Torque [Nm]": [torque],
            "Tool wear [min]": [tool_wear]
        })

        try:

            # Apply the original fitted preprocessing pipeline
            processed_data = preprocessor.transform(input_data)

            # Select the model
            if model_choice == "Random Forest":
                selected_model = rf_model
            else:
                selected_model = xgb_model

            # Predict failure probability
            probability = selected_model.predict_proba(
                processed_data
            )[0][1]

            prediction = int(probability >= threshold)

            st.divider()

            st.subheader("Prediction Results")

            col1, col2 = st.columns(2)

            col1.metric(
                "Failure Probability",
                f"{probability * 100:.2f}%"
            )

            col2.metric(
                "Selected Threshold",
                f"{threshold * 100:.0f}%"
            )

            st.progress(float(probability))

            if prediction == 1:

                st.error(
                    "⚠️ Potential Machine Failure Predicted"
                )

                st.write(
                    "The model predicts a potential failure. "
                    "Machine inspection is recommended."
                )

            else:

                st.success(
                    "✅ No Machine Failure Predicted"
                )

                st.write(
                    "The model predicts no failure "
                    "at the selected threshold."
                )

            st.caption(
                f"Prediction Model: {model_choice}"
            )

            st.caption(
                "This is a machine learning prediction, "
                "not a guarantee of machine condition."
            )

        except Exception as e:

            st.error("Prediction failed.")
            st.exception(e)


# ==========================================
# 6. MODEL PERFORMANCE PAGE
# ==========================================

elif page == "Model Performance":

    st.title("📊 Model Performance Comparison")

    st.write(
        "Performance comparison of the machine learning "
        "algorithms evaluated during this project."
    )

    performance = pd.DataFrame({

        "Model": [
            "Decision Tree",
            "Random Forest (0.5)",
            "Random Forest (0.12)",
            "Logistic Regression",
            "SVM",
            "XGBoost"
        ],

        "Accuracy": [
            0.93, 0.98, 0.96, 0.82, 0.92, 0.97
        ],

        "Failure Precision": [
            0.31, 0.91, 0.44, 0.14, 0.28, 0.50
        ],

        "Failure Recall": [
            0.88, 0.47, 0.85, 0.82, 0.90, 0.85
        ],

        "Failure F1": [
            0.46, 0.62, 0.58, 0.24, 0.43, 0.63
        ],

        "ROC-AUC": [
            0.9083, 0.9585, 0.9631,
            0.9070, 0.9655, 0.9698
        ],

        "PR-AUC": [
            0.5179, 0.7753, 0.7407,
            0.3818, 0.6119, 0.7779
        ]
    })

    st.dataframe(
        performance.style.format({
            "Accuracy": "{:.2%}",
            "Failure Precision": "{:.2%}",
            "Failure Recall": "{:.2%}",
            "Failure F1": "{:.2%}",
            "ROC-AUC": "{:.4f}",
            "PR-AUC": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Failure F1-Score Comparison")

    fig, ax = plt.subplots(figsize=(11, 5))

    ax.bar(
        performance["Model"],
        performance["Failure F1"]
    )

    ax.set_ylabel("Failure F1-Score")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=25)

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Performance Observations")

    st.markdown("""
    - XGBoost achieved the highest Failure F1-score (0.63).
    - XGBoost achieved the highest ROC-AUC (0.9698).
    - XGBoost achieved the highest PR-AUC (0.7779).
    - Random Forest at threshold 0.5 achieved 91% failure precision.
    - Random Forest at threshold 0.12 achieved 85% failure recall.
    """)

    st.warning(
        "Model performance depends on the selected threshold "
        "and the cost of false positives and false negatives."
    )


# ==========================================
# 7. SENSOR NOISE ANALYSIS PAGE
# ==========================================

elif page == "Noise Analysis":

    st.title("📉 Sensor Noise Analysis")

    st.write(
        "Analysis of XGBoost performance under simulated "
        "sensor noise conditions."
    )

    noise_data = pd.DataFrame({

        "Condition": [
            "Original Data",
            "Noise 0.1",
            "Noise 0.2"
        ],

        "Precision": [
            0.5043, 0.4583, 0.3741
        ],

        "Recall": [
            0.8529, 0.8088, 0.8088
        ],

        "F1-Score": [
            0.6339, 0.5851, 0.5116
        ],

        "PR-AUC": [
            0.7779, 0.7419, 0.5781
        ]
    })

    st.subheader("Performance Under Different Noise Levels")

    st.dataframe(
        noise_data.style.format({
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1-Score": "{:.2%}",
            "PR-AUC": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    selected_metric = st.selectbox(
        "Select Performance Metric",
        ["Precision", "Recall", "F1-Score", "PR-AUC"]
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        noise_data["Condition"],
        noise_data[selected_metric],
        marker="o"
    )

    ax.set_title(
        f"{selected_metric} Under Different Noise Levels"
    )

    ax.set_ylabel(selected_metric)
    ax.set_ylim(0, 1)
    ax.grid(True)

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Key Observations")

    st.markdown("""
    - Precision decreases as simulated noise increases.
    - Failure F1-score decreases under noisy conditions.
    - PR-AUC decreases as noise increases.
    - Recall remains approximately 80.88% for both tested
      noisy conditions.
    """)

    st.warning(
        "These experiments use simulated sensor noise. "
        "They do not represent actual sensor failures."
    )


# ==========================================
# 8. FOOTER
# ==========================================

st.sidebar.divider()

st.sidebar.caption(
    "Predictive Maintenance RCA Project"
)

st.sidebar.caption(
    "AI4I 2020 Dataset"
)
