
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.utils import to_categorical


ACTIVITY_NAMES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING"
]


def load_har_data(data_path):
    """Load the original UCI HAR train and test data."""

    X_train = pd.read_csv(
        f"{data_path}/train/X_train.txt",
        sep=r"\s+",
        header=None
    )

    X_test = pd.read_csv(
        f"{data_path}/test/X_test.txt",
        sep=r"\s+",
        header=None
    )

    y_train = pd.read_csv(
        f"{data_path}/train/y_train.txt",
        header=None
    ).values.flatten()

    y_test = pd.read_csv(
        f"{data_path}/test/y_test.txt",
        header=None
    ).values.flatten()

    return X_train, X_test, y_train, y_test


def scale_ann_features(X_train, X_test):
    """Scale ANN features using training data only."""

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, scaler


def encode_labels(y_train, y_test):
    """Convert activity labels into one-hot encoded arrays."""

    y_train_encoded = to_categorical(y_train - 1, num_classes=6)
    y_test_encoded = to_categorical(y_test - 1, num_classes=6)

    return y_train_encoded, y_test_encoded


def load_raw_sensor_data(data_path, split):
    """Load the nine raw inertial sensor signals."""

    sensor_names = [
        "body_acc_x", "body_acc_y", "body_acc_z",
        "body_gyro_x", "body_gyro_y", "body_gyro_z",
        "total_acc_x", "total_acc_y", "total_acc_z"
    ]

    signals = []

    for sensor in sensor_names:
        file_path = (
            f"{data_path}/{split}/Inertial Signals/"
            f"{sensor}_{split}.txt"
        )

        signal = pd.read_csv(
            file_path,
            sep=r"\s+",
            header=None
        ).values

        signals.append(signal)

    return np.stack(signals, axis=-1)


def scale_raw_signals(X_train_raw, X_test_raw):
    """Scale raw sensor channels using training statistics."""

    mean = X_train_raw.mean(axis=(0, 1), keepdims=True)
    std = X_train_raw.std(axis=(0, 1), keepdims=True)

    X_train_scaled = (X_train_raw - mean) / (std + 1e-8)
    X_test_scaled = (X_test_raw - mean) / (std + 1e-8)

    return X_train_scaled, X_test_scaled
