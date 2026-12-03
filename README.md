# Human Activity Recognition Using Deep Learning

A Deep Learning-based Human Activity Recognition (HAR) system that classifies six human activities using smartphone sensor data. This project implements and compares three deep learning architectures: Artificial Neural Network (ANN), Convolutional Neural Network (CNN), and Recurrent Neural Network (RNN-LSTM).

## Project Overview

The system uses the UCI Human Activity Recognition Using Smartphones dataset to recognize human activities from accelerometer and gyroscope sensor signals.

**Recognized Activities:**

- Walking
- Walking Upstairs
- Walking Downstairs
- Sitting
- Standing
- Laying

## Deep Learning Models

1. **ANN:** Classifies activities using 561 engineered features.
2. **CNN:** Learns patterns from raw sensor sequences using 1D convolutional layers.
3. **RNN (LSTM):** Learns temporal patterns from sequential sensor data.

## 📸 Project Screenshots

### 1. Home Page

![Home Page](screenshots/home.png)

### 2. Model Performance Dashboard

![Model Performance](screenshots/model_performance.png)

### 3. Activity Prediction Result

![Prediction Result](screenshots/prediction_result.png)

## Model Performance

| Model      | Training Accuracy | Validation Accuracy |    Test Accuracy |
| ---------- | ----------------: | ------------------: | ---------------: |
| ANN        |            99.29% |              95.58% | **93.08%** |
| CNN        |            99.06% |              92.59% |           92.40% |
| RNN (LSTM) |            95.99% |              91.23% |           91.11% |

**Best-performing model:** ANN, with 93.08% test accuracy.

## Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib
- Jupyter Notebook

## Project Structure

```text
Human_Activity_Recognition_DL/
│
├── data/
│   ├── UCI HAR Dataset/
│   └── processed/
│
├── models/
│   ├── ann_model.keras
│   ├── cnn_model.keras
│   ├── rnn_model.keras
│   └── ann_scaler.pkl
│
├── notebooks/
│   ├── 01_dataset_inspection.ipynb
│   ├── 02_ann_training.ipynb
│   ├── 03_cnn_training.ipynb
│   ├── 04_rnn_training.ipynb
│   └── 05_model_comparison.ipynb
│
├── results/
│   ├── ann_results.json
│   ├── cnn_results.json
│   └── rnn_results.json
│
├── src/
│   ├── preprocessing.py
│   ├── ann_model.py
│   ├── cnn_model.py
│   ├── rnn_model.py
│   └── evaluate.py
│
├── screenshots/
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/Indrajeetmaharana3/Human-Activity-Recognition-Deep-Learning.git
```

**2. Create a virtual environment**

```bash
python -m venv .venv
```

**3. Activate the environment**

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

**4. Install dependencies**

```bash
pip install -r requirements.txt
```

**5. Run the Streamlit application**

```bash
streamlit run app.py
```

## Streamlit Application

The application provides:

- Project overview and recognized activities.
- ANN, CNN, and RNN performance comparison.
- Sensor CSV upload and activity prediction.
- Prediction confidence display.

**Input formats:**

- ANN: One row containing 561 preprocessed features.
- CNN: 128 time steps with 9 sensor channels.
- RNN (LSTM): 128 time steps with 9 sensor channels.

## Dataset

**UCI Human Activity Recognition Using Smartphones Dataset**

Source: https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

The dataset contains smartphone accelerometer and gyroscope measurements collected from 30 volunteers performing six activities.

## Future Improvements

- Real-time activity recognition using smartphone sensors.
- Model optimization and hyperparameter tuning.
- Improved prediction confidence and generalization.
- Deployment as a publicly accessible web application.

## Author

**Aspiring AI/ML Engineer**

GitHub: https://github.com/Indrajeetmaharana3

---

*Developed as a Deep Learning portfolio project.*
