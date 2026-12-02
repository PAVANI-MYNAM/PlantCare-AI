
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from config import MODEL_DIR, REPORT_DIR
from src.data_pipeline import run_data_pipeline


# ==========================================================
# CONFIGURATION
# ==========================================================

MODEL_PATH = MODEL_DIR / "plantcare_mobilenetv2.h5"

CLASSIFICATION_REPORT_PATH = (
    REPORT_DIR / "classification_report.csv"
)

CONFUSION_MATRIX_PATH = (
    REPORT_DIR / "confusion_matrix.png"
)

METRICS_PATH = REPORT_DIR / "evaluation_metrics.json"


# ==========================================================
# LOAD TRAINED MODEL
# ==========================================================

def load_trained_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    print("\nLoading trained MobileNetV2 model...")

    model = tf.keras.models.load_model(
        str(MODEL_PATH)
    )

    print("Model loaded successfully.")

    return model


# ==========================================================
# GENERATE TEST PREDICTIONS
# ==========================================================

def generate_predictions(model, test_dataset):

    print("\nGenerating predictions on test dataset...")

    y_true = []
    y_probabilities = []

    for images, labels in test_dataset:

        probabilities = model.predict(
            images,
            verbose=0
        )

        y_true.extend(labels.numpy())
        y_probabilities.extend(probabilities)

    y_true = np.asarray(y_true, dtype=np.int32)
    y_probabilities = np.asarray(y_probabilities)

    y_pred = np.argmax(
        y_probabilities,
        axis=1
    )

    return y_true, y_pred, y_probabilities


# ==========================================================
# CLASSIFICATION REPORT
# ==========================================================

def generate_classification_report(
    y_true,
    y_pred,
    class_names
):

    report = classification_report(
        y_true,
        y_pred,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(
        CLASSIFICATION_REPORT_PATH
    )

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=np.arange(len(class_names)),
            target_names=class_names,
            zero_division=0
        )
    )

    return report_df


# ==========================================================
# CONFUSION MATRIX
# ==========================================================

def generate_confusion_matrix(
    y_true,
    y_pred,
    class_names
):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(len(class_names))
    )

    fig, ax = plt.subplots(figsize=(16, 14))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=90,
        colorbar=True
    )

    ax.set_title(
        "PlantCare AI - Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        CONFUSION_MATRIX_PATH,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        f"\nConfusion matrix saved: {CONFUSION_MATRIX_PATH}"
    )

    return cm


# ==========================================================
# EVALUATION PIPELINE
# ==========================================================

def run_evaluation_pipeline(
    data_pipeline_output=None,
    model=None
):

    print("\n" + "=" * 55)
    print("PLANTCARE AI - MODEL EVALUATION")
    print("=" * 55)

    # Load test dataset
    if data_pipeline_output is None:

        print("\nPreparing test dataset...")

        data_pipeline_output = run_data_pipeline()

    test_dataset = data_pipeline_output["test_dataset"]
    class_names = data_pipeline_output["class_names"]

    # Load model
    if model is None:
        model = load_trained_model()

    # Evaluate test loss and accuracy
    print("\nEvaluating model...")

    test_loss, test_accuracy = model.evaluate(
        test_dataset,
        verbose=1
    )

    # Generate predictions
    y_true, y_pred, y_probabilities = generate_predictions(
        model,
        test_dataset
    )

    # Calculate metrics
    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    macro_f1 = classification_report(
        y_true,
        y_pred,
        output_dict=True,
        zero_division=0
    )["macro avg"]["f1-score"]

    weighted_f1 = classification_report(
        y_true,
        y_pred,
        output_dict=True,
        zero_division=0
    )["weighted avg"]["f1-score"]

    # Classification report
    report_df = generate_classification_report(
        y_true,
        y_pred,
        class_names
    )

    # Confusion matrix
    cm = generate_confusion_matrix(
        y_true,
        y_pred,
        class_names
    )

    # Save overall metrics
    metrics = {
        "test_loss": float(test_loss),
        "test_accuracy": float(accuracy),
        "macro_f1_score": float(macro_f1),
        "weighted_f1_score": float(weighted_f1),
        "total_test_images": int(len(y_true)),
        "number_of_classes": int(len(class_names))
    }

    with open(METRICS_PATH, "w") as file:
        json.dump(
            metrics,
            file,
            indent=4
        )

    # Display final results
    print("\n" + "=" * 55)
    print("PLANTCARE AI - FINAL TEST RESULTS")
    print("=" * 55)

    for metric, value in metrics.items():

        if isinstance(value, float):
            print(f"{metric}: {value:.4f}")
        else:
            print(f"{metric}: {value}")

    print("\nEvaluation completed successfully.")

    print("\nSaved reports:")
    print(CLASSIFICATION_REPORT_PATH)
    print(CONFUSION_MATRIX_PATH)
    print(METRICS_PATH)

    return {
        "model": model,
        "metrics": metrics,
        "classification_report": report_df,
        "confusion_matrix": cm,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_probabilities": y_probabilities
    }


# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    run_evaluation_pipeline()
