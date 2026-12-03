from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    Conv1D,
    MaxPooling1D,
    Flatten,
    Dense,
    Dropout
)


def build_cnn_model():

    model = Sequential([

        Input(shape=(128, 9)),

        Conv1D(64, kernel_size=3, activation="relu"),
        MaxPooling1D(pool_size=2),

        Conv1D(128, kernel_size=3, activation="relu"),
        MaxPooling1D(pool_size=2),

        Flatten(),

        Dense(128, activation="relu"),
        Dropout(0.3),

        Dense(6, activation="softmax")

    ])

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model