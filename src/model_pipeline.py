
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import json

from sklearn.model_selection import StratifiedKFold

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from src.data_pipeline import create_tensorflow_dataset


from src.data_pipeline import create_tensorflow_dataset

from sklearn.utils.class_weight import compute_class_weight

from config import (
    MODEL_DIR,
    REPORT_DIR,
    IMAGE_SIZE,
    EPOCHS,
    LEARNING_RATE,
    RANDOM_SEED
)



# ==========================================================
# 1. REPRODUCIBILITY AND CONFIGURATION
# ==========================================================

tf.keras.utils.set_random_seed(RANDOM_SEED)

FINE_TUNE_EPOCHS = 3
FINE_TUNE_LAYERS = 30
DROPOUT_RATE = 0.30

# ==========================================================
# STRATIFIED K-FOLD CONFIGURATION
# ==========================================================

CV_N_SPLITS = 5

CV_CHECKPOINT_DIR = MODEL_DIR / "cv_checkpoints"
CV_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

CV_RESULTS_PATH = (
    REPORT_DIR / "stratified_kfold_results.csv"
)

CV_SUMMARY_PATH = (
    REPORT_DIR / "stratified_kfold_summary.json"
)

CV_PLOT_PATH = (
    REPORT_DIR / "stratified_kfold_performance.png"
)

# Weights-only checkpoints avoid full-model checkpoint
# serialization compatibility problems.
INITIAL_CHECKPOINT = (
    MODEL_DIR / "plantcare_initial_best.weights.h5"
)

FINE_TUNE_CHECKPOINT = (
    MODEL_DIR / "plantcare_finetuned_best.weights.h5"
)

FINAL_MODEL_PATH = (
    MODEL_DIR / "plantcare_mobilenetv2.h5"
)

HISTORY_PATH = REPORT_DIR / "training_history.csv"
PLOT_PATH = REPORT_DIR / "training_history.png"


# ==========================================================
# 2. BUILD MOBILENETV2 MODEL
# ==========================================================

def build_model(num_classes):

    print("\nBuilding MobileNetV2 architecture...")

    inputs = tf.keras.Input(
        shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
        name="leaf_image"
    )

    # Data pipeline outputs pixel values in [0, 1].
    # MobileNetV2 expects values in [-1, 1].
    x = tf.keras.layers.Rescaling(
        scale=2.0,
        offset=-1.0,
        name="mobilenetv2_preprocessing"
    )(inputs)

    # Load pretrained MobileNetV2.
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(
            IMAGE_SIZE[0],
            IMAGE_SIZE[1],
            3
        ),
        include_top=False,
        weights="imagenet",
        
    )
    base_model._name = "mobilenetv2_base"
    # Freeze pretrained layers initially.
    base_model.trainable = False

    x = base_model(
        x,
        training=False
    )

    x = tf.keras.layers.GlobalAveragePooling2D(
        name="global_average_pooling"
    )(x)

    x = tf.keras.layers.Dropout(
        DROPOUT_RATE,
        name="dropout"
    )(x)

    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        name="disease_predictions"
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="PlantCare_MobileNetV2"
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    print("\nMobileNetV2 model created successfully.")
    print("Number of classes:", num_classes)
    print("Input image size:", IMAGE_SIZE)

    return model


# ==========================================================
# 3. CALCULATE CLASS WEIGHTS
# ==========================================================

def calculate_class_weights(train_dataframe, num_classes):

    print("\nCalculating class weights...")

    labels = train_dataframe["label"].values

    classes = np.arange(num_classes)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=labels
    )

    class_weights = {
        int(class_index): float(weight)
        for class_index, weight in zip(classes, weights)
    }

    print("\nClass weights:")

    for class_index, weight in class_weights.items():
        print(
            "Class {}: {:.4f}".format(
                class_index,
                weight
            )
        )

    return class_weights


# ==========================================================
# 4. TRAINING CALLBACKS
# ==========================================================

def create_training_callbacks(checkpoint_path=None):

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=2,
            restore_best_weights=True,
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            min_lr=1e-7,
            verbose=1
        )
    ]

    if checkpoint_path is not None:

        callbacks.append(
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(checkpoint_path),
                monitor="val_accuracy",
                mode="max",
                save_best_only=True,
                save_weights_only=True,
                verbose=1
            )
        )

    return callbacks


# ==========================================================
# 5. FINE-TUNE MOBILENETV2
# ==========================================================

def unfreeze_model_layers(model):

    print("\nPreparing MobileNetV2 for fine-tuning...")

    base_model = model.get_layer("mobilenetv2_base")

    base_model.trainable = True

    # Freeze earlier layers.
    for layer in base_model.layers[:-FINE_TUNE_LAYERS]:
        layer.trainable = False

    # Fine-tune selected final layers.
    # Keep BatchNormalization layers frozen.
    for layer in base_model.layers[-FINE_TUNE_LAYERS:]:

        if isinstance(
            layer,
            tf.keras.layers.BatchNormalization
        ):
            layer.trainable = False

        else:
            layer.trainable = True

    # Recompile with a smaller learning rate.
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=1e-5
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    trainable_count = sum(
        1 for layer in base_model.layers
        if layer.trainable
    )

    print("Trainable base-model layers:", trainable_count)

    return model


# ==========================================================
# 6. SAVE TRAINING HISTORY
# ==========================================================

def save_training_history(
    initial_history,
    fine_tune_history
):

    records = []

    history_groups = [
        ("Initial Training", initial_history),
        ("Fine Tuning", fine_tune_history)
    ]

    for phase_name, history in history_groups:

        for epoch_index in range(
            len(history.history["loss"])
        ):

            records.append({
                "phase": phase_name,
                "epoch": epoch_index + 1,
                "accuracy": history.history["accuracy"][epoch_index],
                "val_accuracy": history.history["val_accuracy"][epoch_index],
                "loss": history.history["loss"][epoch_index],
                "val_loss": history.history["val_loss"][epoch_index]
            })

    history_dataframe = pd.DataFrame(records)

    history_dataframe.to_csv(
        HISTORY_PATH,
        index=False
    )

    print("\nTraining history saved:", HISTORY_PATH)

    return history_dataframe


# ==========================================================
# 7. VISUALIZE TRAINING PERFORMANCE
# ==========================================================

def plot_training_history(history_dataframe):

    if history_dataframe.empty:
        print("No training history available.")
        return

    epochs = np.arange(
        1,
        len(history_dataframe) + 1
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 5)
    )

    # Accuracy
    axes[0].plot(
        epochs,
        history_dataframe["accuracy"],
        label="Training Accuracy"
    )

    axes[0].plot(
        epochs,
        history_dataframe["val_accuracy"],
        label="Validation Accuracy"
    )

    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Loss
    axes[1].plot(
        epochs,
        history_dataframe["loss"],
        label="Training Loss"
    )

    axes[1].plot(
        epochs,
        history_dataframe["val_loss"],
        label="Validation Loss"
    )

    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.suptitle(
        "PlantCare AI - MobileNetV2 Training Performance",
        fontsize=14,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        PLOT_PATH,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Training plot saved:", PLOT_PATH)


# ==========================================================
# 8. COMPLETE MODEL TRAINING PIPELINE
# ==========================================================

def run_model_pipeline(
    pipeline_output,
    initial_epochs=None,
    fine_tune_epochs=FINE_TUNE_EPOCHS
):

    print("\n========================================")
    print("PLANTCARE AI MODEL TRAINING PIPELINE")
    print("========================================")

    train_dataset = pipeline_output["train_dataset"]

    validation_dataset = pipeline_output["validation_dataset"]

    class_names = pipeline_output["class_names"]

    num_classes = pipeline_output["num_classes"]

    train_dataframe = pipeline_output["splits"]["train"]

    if initial_epochs is None:
        initial_epochs = EPOCHS

    # ------------------------------------------------------
    # 1. Calculate class weights
    # ------------------------------------------------------

    class_weights = calculate_class_weights(
        train_dataframe,
        num_classes
    )

    # ------------------------------------------------------
    # 2. Build model
    # ------------------------------------------------------

    model = build_model(num_classes)

    model.summary()

    # ------------------------------------------------------
    # 3. Initial transfer learning
    # ------------------------------------------------------

    print("\n========== INITIAL TRAINING ==========")

    initial_history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=initial_epochs,
        class_weight=class_weights,
        callbacks=create_training_callbacks(
            INITIAL_CHECKPOINT
        )
    )

    # Restore the best initial-training weights.
    model.load_weights(
        str(INITIAL_CHECKPOINT)
    )

    initial_metrics = model.evaluate(
        validation_dataset,
        verbose=0,
        return_dict=True
    )

    initial_accuracy = initial_metrics["accuracy"]

    print(
        "\nBest initial validation accuracy: {:.4f}".format(
            initial_accuracy
        )
    )

    # ------------------------------------------------------
    # 4. Fine-tuning
    # ------------------------------------------------------

    print("\n========== FINE-TUNING ==========")

    fine_tune_history = None

    if fine_tune_epochs > 0:

        model = unfreeze_model_layers(model)

        fine_tune_history = model.fit(
            train_dataset,
            validation_data=validation_dataset,
            epochs=fine_tune_epochs,
            class_weight=class_weights,
            callbacks=create_training_callbacks(
                FINE_TUNE_CHECKPOINT
            )
        )

        # Restore best fine-tuning weights.
        model.load_weights(
            str(FINE_TUNE_CHECKPOINT)
        )

        fine_tuned_metrics = model.evaluate(
            validation_dataset,
            verbose=0,
            return_dict=True
        )

        fine_tuned_accuracy = fine_tuned_metrics["accuracy"]

        print(
            "\nBest fine-tuned validation accuracy: {:.4f}".format(
                fine_tuned_accuracy
            )
        )

        # Compare both models using validation accuracy.
        if fine_tuned_accuracy >= initial_accuracy:

            print("\nFine-tuned model selected.")

        else:

            print(
                "\nInitial model performed better. "
                "Restoring initial weights."
            )

            model.load_weights(
                str(INITIAL_CHECKPOINT)
            )

    else:

        print("\nFine-tuning skipped.")

    # ------------------------------------------------------
    # 5. Save final model
    # ------------------------------------------------------

    print("\nSaving final model...")

    model.save(
        str(FINAL_MODEL_PATH),
        save_format="h5"
    )

    print("Final model saved:", FINAL_MODEL_PATH)

    # ------------------------------------------------------
    # 6. Save training history
    # ------------------------------------------------------

    if fine_tune_history is None:

        fine_tune_history = tf.keras.callbacks.History()

        fine_tune_history.history = {
            "accuracy": [],
            "val_accuracy": [],
            "loss": [],
            "val_loss": []
        }

    history_dataframe = save_training_history(
        initial_history,
        fine_tune_history
    )

    # ------------------------------------------------------
    # 7. Plot training history
    # ------------------------------------------------------

    plot_training_history(
        history_dataframe
    )

    # ------------------------------------------------------
    # 8. Final summary
    # ------------------------------------------------------

    final_metrics = model.evaluate(
        validation_dataset,
        verbose=0,
        return_dict=True
    )

    print("\n========================================")
    print("MODEL TRAINING COMPLETED")
    print("========================================")

    print("Number of classes:", num_classes)

    print(
        "Final validation accuracy: {:.4f}".format(
            final_metrics["accuracy"]
        )
    )

    print("Final model:", FINAL_MODEL_PATH)

    print("Training history:", HISTORY_PATH)

    return {
        "model": model,
        "class_names": class_names,
        "class_weights": class_weights,
        "initial_history": initial_history,
        "fine_tune_history": fine_tune_history,
        "history_dataframe": history_dataframe,
        "model_path": FINAL_MODEL_PATH,
        "validation_metrics": final_metrics
    }
    
# ==========================================================
# 9. STRATIFIED K-FOLD CROSS-VALIDATION
# ==========================================================

def run_stratified_kfold_cv(
    pipeline_output,
    initial_epochs=None,
    fine_tune_epochs=FINE_TUNE_EPOCHS
):

    print("\n========================================")
    print("STRATIFIED K-FOLD CROSS-VALIDATION")
    print("========================================")

    if initial_epochs is None:
        initial_epochs = EPOCHS

    # ------------------------------------------------------
    # 1. Prepare development dataset
    # ------------------------------------------------------

    splits = pipeline_output["splits"]

    development_dataframe = pd.concat(
        [
            splits["train"],
            splits["validation"]
        ],
        ignore_index=True
    ).reset_index(drop=True)

    class_names = pipeline_output["class_names"]
    num_classes = pipeline_output["num_classes"]

    X = development_dataframe["image_path"].values
    y = development_dataframe["label"].values

    print("Development images:", len(X))
    print("Number of classes:", num_classes)
    print("Number of folds:", CV_N_SPLITS)

    # ------------------------------------------------------
    # 2. Initialize Stratified K-Fold
    # ------------------------------------------------------

    skf = StratifiedKFold(
        n_splits=CV_N_SPLITS,
        shuffle=True,
        random_state=RANDOM_SEED
    )

    results = []

    # ------------------------------------------------------
    # 3. Execute five folds
    # ------------------------------------------------------

    for fold_number, (train_indices, val_indices) in enumerate(
        skf.split(X, y),
        start=1
    ):

        print("\n")
        print("=" * 55)
        print("FOLD {}".format(fold_number))
        print("=" * 55)

        # --------------------------------------------------
        # 3.1 Prepare fold data
        # --------------------------------------------------

        train_dataframe = (
            development_dataframe.iloc[train_indices]
            .reset_index(drop=True)
        )

        validation_dataframe = (
            development_dataframe.iloc[val_indices]
            .reset_index(drop=True)
        )

        print("Training images:", len(train_dataframe))
        print("Validation images:", len(validation_dataframe))

        # --------------------------------------------------
        # 3.2 Create TensorFlow datasets
        # --------------------------------------------------

        train_dataset = create_tensorflow_dataset(
            train_dataframe,
            training=True
        )

        validation_dataset = create_tensorflow_dataset(
            validation_dataframe,
            training=False
        )

        # --------------------------------------------------
        # 3.3 Initialize a fresh model
        # --------------------------------------------------

        tf.keras.backend.clear_session()

        tf.keras.utils.set_random_seed(
            RANDOM_SEED + fold_number
        )

        model = build_model(num_classes)

        # --------------------------------------------------
        # 3.4 Calculate fold-specific class weights
        # --------------------------------------------------

        class_weights = calculate_class_weights(
            train_dataframe,
            num_classes
        )

        # --------------------------------------------------
        # 3.5 Create separate checkpoints
        # --------------------------------------------------

        initial_checkpoint = (
            CV_CHECKPOINT_DIR
            / "fold_{}_initial.weights.h5".format(fold_number)
        )

        fine_tune_checkpoint = (
            CV_CHECKPOINT_DIR
            / "fold_{}_finetuned.weights.h5".format(fold_number)
        )

        # --------------------------------------------------
        # 3.6 Initial transfer learning
        # --------------------------------------------------

        print("\n========== INITIAL TRAINING ==========")

        model.fit(
            train_dataset,
            validation_data=validation_dataset,
            epochs=initial_epochs,
            class_weight=class_weights,
            callbacks=create_training_callbacks(
                initial_checkpoint
            ),
            verbose=1
        )

        model.load_weights(str(initial_checkpoint))

        initial_metrics = model.evaluate(
            validation_dataset,
            verbose=0,
            return_dict=True
        )

        initial_accuracy = initial_metrics["accuracy"]

        best_accuracy = initial_accuracy

        # --------------------------------------------------
        # 3.7 Fine-tuning
        # --------------------------------------------------

        if fine_tune_epochs > 0:

            print("\n========== FINE-TUNING ==========")

            model = unfreeze_model_layers(model)

            model.fit(
                train_dataset,
                validation_data=validation_dataset,
                epochs=fine_tune_epochs,
                class_weight=class_weights,
                callbacks=create_training_callbacks(
                    fine_tune_checkpoint
                ),
                verbose=1
            )

            model.load_weights(str(fine_tune_checkpoint))

            fine_tuned_metrics = model.evaluate(
                validation_dataset,
                verbose=0,
                return_dict=True
            )

            fine_tuned_accuracy = (
                fine_tuned_metrics["accuracy"]
            )

            if fine_tuned_accuracy >= initial_accuracy:

                best_accuracy = fine_tuned_accuracy

                print("\nFine-tuned model selected.")

            else:

                model.load_weights(str(initial_checkpoint))

                best_accuracy = initial_accuracy

                print("\nInitial model selected.")

        # --------------------------------------------------
        # 3.8 Predict validation fold
        # --------------------------------------------------

        probabilities = model.predict(
            validation_dataset,
            verbose=0
        )

        predictions = np.argmax(
            probabilities,
            axis=1
        )

        actual_labels = (
            validation_dataframe["label"].values
        )

        # --------------------------------------------------
        # 3.9 Calculate evaluation metrics
        # --------------------------------------------------

        accuracy = accuracy_score(
            actual_labels,
            predictions
        )

        macro_precision = precision_score(
            actual_labels,
            predictions,
            average="macro",
            zero_division=0
        )

        macro_recall = recall_score(
            actual_labels,
            predictions,
            average="macro",
            zero_division=0
        )

        macro_f1 = f1_score(
            actual_labels,
            predictions,
            average="macro",
            zero_division=0
        )

        weighted_f1 = f1_score(
            actual_labels,
            predictions,
            average="weighted",
            zero_division=0
        )

        # --------------------------------------------------
        # 3.10 Store fold results
        # --------------------------------------------------

        fold_result = {
            "fold": fold_number,
            "accuracy": float(accuracy),
            "macro_precision": float(macro_precision),
            "macro_recall": float(macro_recall),
            "macro_f1": float(macro_f1),
            "weighted_f1": float(weighted_f1)
        }

        results.append(fold_result)

        print("\nFold {} results:".format(fold_number))
        print("Accuracy:", round(accuracy, 4))
        print("Macro Precision:", round(macro_precision, 4))
        print("Macro Recall:", round(macro_recall, 4))
        print("Macro F1:", round(macro_f1, 4))
        print("Weighted F1:", round(weighted_f1, 4))

        # Release resources before the next fold.

        del model
        del train_dataset
        del validation_dataset

        tf.keras.backend.clear_session()

    # ------------------------------------------------------
    # 4. Save fold-wise results
    # ------------------------------------------------------

    results_dataframe = pd.DataFrame(results)

    results_dataframe.to_csv(
        CV_RESULTS_PATH,
        index=False
    )

    # ------------------------------------------------------
    # 5. Calculate mean and standard deviation
    # ------------------------------------------------------

    metric_columns = [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1"
    ]

    summary = {}

    for metric in metric_columns:

        summary[metric] = {
            "mean": float(
                results_dataframe[metric].mean()
            ),
            "std": float(
                results_dataframe[metric].std()
            )
        }

    summary["configuration"] = {
        "method": "StratifiedKFold",
        "n_splits": CV_N_SPLITS,
        "random_state": RANDOM_SEED,
        "development_samples": len(development_dataframe),
        "reserved_test_samples": len(splits["test"]),
        "num_classes": num_classes,
        "class_names": class_names
    }

    with open(
        CV_SUMMARY_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # ------------------------------------------------------
    # 6. Display overall CV performance
    # ------------------------------------------------------

    print("\n========================================")
    print("STRATIFIED K-FOLD SUMMARY")
    print("========================================")

    for metric in metric_columns:

        mean_value = summary[metric]["mean"]
        std_value = summary[metric]["std"]

        print(
            "{}: {:.4f} ± {:.4f}".format(
                metric,
                mean_value,
                std_value
            )
        )

    # ------------------------------------------------------
    # 7. Plot cross-validation performance
    # ------------------------------------------------------

    means = [
        summary[metric]["mean"]
        for metric in metric_columns
    ]

    standard_deviations = [
        summary[metric]["std"]
        for metric in metric_columns
    ]

    plt.figure(figsize=(11, 6))

    plt.bar(
        metric_columns,
        means,
        yerr=standard_deviations,
        capsize=5
    )

    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.xlabel("Evaluation Metrics")

    plt.title(
        "PlantCare AI - Stratified K-Fold Performance"
    )

    plt.xticks(rotation=15)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        CV_PLOT_PATH,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nCV results saved:", CV_RESULTS_PATH)
    print("CV summary saved:", CV_SUMMARY_PATH)
    print("CV plot saved:", CV_PLOT_PATH)

    print("\nStratified K-Fold completed successfully.")

    return {
        "results": results_dataframe,
        "summary": summary,
        "results_path": CV_RESULTS_PATH,
        "summary_path": CV_SUMMARY_PATH,
        "plot_path": CV_PLOT_PATH
    }

