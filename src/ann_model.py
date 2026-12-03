import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input


def build_ann_model():

    model = Sequential([
        Input(shape=(561,)),

        Dense(256, activation="relu"),
        Dropout(0.3),

        Dense(128, activation="relu"),
        Dropout(0.2),

        Dense(64, activation="relu"),

        Dense(6, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model

if __name__ == "__main__":

    model = build_ann_model()

    model.summary()