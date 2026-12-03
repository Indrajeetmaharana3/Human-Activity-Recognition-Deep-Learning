
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


ACTIVITY_NAMES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING"
]


def evaluate_model(model, X_test, y_test):
    """Evaluate a trained model and return its performance metrics."""

    predictions = model.predict(X_test)

    y_pred = np.argmax(predictions, axis=1)
    y_true = np.argmax(y_test, axis=1)

    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(
        y_true,
        y_pred,
        target_names=ACTIVITY_NAMES
    )
    matrix = confusion_matrix(y_true, y_pred)

    return accuracy, report, matrix


def print_evaluation_results(accuracy, report, matrix):
    """Display model evaluation results."""

    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")
    print(report)

    print("\nConfusion Matrix:")
    print(matrix)
