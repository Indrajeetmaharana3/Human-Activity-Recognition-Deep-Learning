
import streamlit as st
import pandas as pd
import numpy as np
import json
import os
import joblib

from tensorflow.keras.models import load_model

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Human Activity Recognition",
    page_icon="🏃",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.main-title {
    font-size: 36px;
    font-weight: bold;
    color: #4DA8DA;
}
.subtitle {
    color: #A0A0A0;
    font-size: 17px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------

st.sidebar.title("🏃 HAR System")
st.sidebar.caption("Deep Learning Project")

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Model Performance", "Activity Prediction"]
)

st.sidebar.divider()
st.sidebar.info(
    "Human Activity Recognition using ANN, CNN and RNN (LSTM)."
)

# ---------------- ACTIVITY LABELS ----------------

activity_names = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING"
]

# ---------------- HOME PAGE ----------------

if page == "Home":

    st.markdown(
        '<p class="main-title">Human Activity Recognition</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">Deep Learning based activity classification '
        'using smartphone sensor data.</p>',
        unsafe_allow_html=True
    )

    st.divider()

    st.header("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Activities", "6")
    col2.metric("Sensor Channels", "9")
    col3.metric("Deep Learning Models", "3")

    st.divider()

    st.header("Recognized Activities")

    col1, col2 = st.columns(2)

    with col1:
        st.write("🚶 WALKING")
        st.write("⬆️ WALKING_UPSTAIRS")
        st.write("⬇️ WALKING_DOWNSTAIRS")

    with col2:
        st.write("🪑 SITTING")
        st.write("🧍 STANDING")
        st.write("🛌 LAYING")

    st.divider()

    st.header("Deep Learning Models")

    st.write("""
    - **ANN:** Artificial Neural Network
    - **CNN:** Convolutional Neural Network
    - **RNN:** Recurrent Neural Network using LSTM
    """)

    st.caption("Dataset: UCI Human Activity Recognition Using Smartphones")

# ---------------- MODEL PERFORMANCE ----------------

elif page == "Model Performance":

    st.title("📊 Model Performance Dashboard")

    with open("results/ann_results.json") as file:
        ann_results = json.load(file)

    with open("results/cnn_results.json") as file:
        cnn_results = json.load(file)

    with open("results/rnn_results.json") as file:
        rnn_results = json.load(file)

    comparison_data = pd.DataFrame([
        ann_results,
        cnn_results,
        rnn_results
    ])

    for column in [
        "training_accuracy",
        "validation_accuracy",
        "test_accuracy"
    ]:
        comparison_data[column] *= 100

    best_model = comparison_data.loc[
        comparison_data["test_accuracy"].idxmax()
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "ANN Accuracy",
        f"{ann_results['test_accuracy'] * 100:.2f}%"
    )

    col2.metric(
        "CNN Accuracy",
        f"{cnn_results['test_accuracy'] * 100:.2f}%"
    )

    col3.metric(
        "RNN Accuracy",
        f"{rnn_results['test_accuracy'] * 100:.2f}%"
    )

    st.success(
        f"Best Model: {best_model['model']} "
        f"({best_model['test_accuracy']:.2f}%)"
    )

    st.subheader("Model Comparison")

    st.dataframe(
        comparison_data,
        use_container_width=True
    )

    st.subheader("Test Accuracy Comparison")

    chart_data = comparison_data.set_index("model")[
        ["test_accuracy"]
    ]

    st.bar_chart(chart_data)

# ---------------- ACTIVITY PREDICTION ----------------

elif page == "Activity Prediction":

    st.title("🤖 Human Activity Prediction")

    st.write(
        "Select a deep learning model and upload the "
        "corresponding sensor data CSV."
    )

    model_choice = st.selectbox(
        "Select Model",
        ["ANN", "CNN", "RNN (LSTM)"]
    )

    uploaded_file = st.file_uploader(
        "Upload Sensor Data CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        input_data = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Data Preview")
        st.dataframe(input_data.head())

        if model_choice == "ANN":
            valid_input = input_data.shape == (1, 561)
        else:
            valid_input = input_data.shape == (128, 9)

        if not valid_input:

            st.error(
                "Invalid input shape. ANN requires (1, 561), "
                "while CNN and RNN require (128, 9)."
            )

        elif st.button("Predict Activity"):

            if model_choice == "ANN":

                model = load_model("models/ann_model.keras")
                scaler = joblib.load("models/ann_scaler.pkl")

                model_input = scaler.transform(input_data)

            elif model_choice == "CNN":

                model = load_model("models/cnn_model.keras")

                model_input = input_data.to_numpy().reshape(
                    1, 128, 9
                )

            else:

                model = load_model("models/rnn_model.keras")

                model_input = input_data.to_numpy().reshape(
                    1, 128, 9
                )

            predictions = model.predict(model_input)

            predicted_class = np.argmax(predictions[0])
            confidence = np.max(predictions[0]) * 100

            st.divider()

            st.subheader("Prediction Result")

            st.success(
                f"Predicted Activity: "
                f"{activity_names[predicted_class]}"
            )

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            st.progress(float(confidence / 100))
