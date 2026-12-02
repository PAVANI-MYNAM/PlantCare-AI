
from pathlib import Path
from collections import Counter, defaultdict
import hashlib
import math
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image, UnidentifiedImageError

from sklearn.model_selection import train_test_split

import tensorflow as tf

from config import (
    DATASET_DIR,
    PROCESSED_DIR,
    REPORT_DIR,
    IMAGE_SIZE,
    BATCH_SIZE,
    RANDOM_SEED,
    TRAIN_RATIO,
    VALIDATION_RATIO,
    TEST_RATIO,
    VALID_IMAGE_EXTENSIONS
)


# ==========================================================
# REPRODUCIBILITY
# ==========================================================

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

AUTOTUNE = tf.data.AUTOTUNE


# ==========================================================
# DATASET DISCOVERY
# ==========================================================

def discover_dataset():

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_DIR}"
        )

    class_folders = sorted([
        folder for folder in DATASET_DIR.iterdir()
        if folder.is_dir()
    ])

    if not class_folders:
        raise ValueError(
            "No class folders found in the dataset."
        )

    class_names = [
        folder.name for folder in class_folders
    ]

    records = []

    for class_index, folder in enumerate(class_folders):

        for image_path in sorted(folder.iterdir()):

            if (
                image_path.is_file()
                and image_path.suffix.lower()
                in VALID_IMAGE_EXTENSIONS
            ):

                records.append({
                    "image_path": str(image_path.resolve()),
                    "class_name": folder.name,
                    "label": class_index
                })

    if not records:
        raise ValueError(
            "No supported images found in the dataset."
        )

    return pd.DataFrame(records), class_names


# ==========================================================
# DATASET INSPECTION
# ==========================================================

def inspect_dataset(dataframe, class_names):

    class_counts = dataframe["class_name"].value_counts()

    print("\n========== DATASET SUMMARY ==========")

    print("Dataset location:", DATASET_DIR)
    print("Number of classes:", len(class_names))
    print("Total images:", len(dataframe))

    print("\nImages per class:")

    for class_name in class_names:

        count = int(class_counts.get(class_name, 0))

        print(f"{class_name}: {count}")

    print("\nMinimum images in a class:", class_counts.min())
    print("Maximum images in a class:", class_counts.max())

    print("=====================================")

    return class_counts


# ==========================================================
# IMAGE VALIDATION
# ==========================================================

def validate_images(dataframe):

    valid_paths = []
    corrupted_paths = []

    print("\nValidating dataset images...")

    for image_path in dataframe["image_path"]:

        try:

            with Image.open(image_path) as image:
                image.verify()

            valid_paths.append(image_path)

        except (
            OSError,
            ValueError,
            UnidentifiedImageError
        ):

            corrupted_paths.append(image_path)

    valid_dataframe = dataframe[
        dataframe["image_path"].isin(valid_paths)
    ].copy()

    corrupted_dataframe = pd.DataFrame({
        "image_path": corrupted_paths
    })

    corrupted_dataframe.to_csv(
        PROCESSED_DIR / "corrupted_images.csv",
        index=False
    )

    print("\nImage validation completed.")
    print("Valid images:", len(valid_dataframe))
    print("Corrupted images:", len(corrupted_paths))

    return valid_dataframe


# ==========================================================
# EXACT DUPLICATE DETECTION
# ==========================================================





def detect_duplicates(dataframe):
    """
    Detect exact duplicate images using SHA256.
    Retain one image per duplicate group.
    Original image files are never deleted.
    """

    dataframe = dataframe.copy()
    dataframe["image_hash"] = dataframe["image_path"].apply(
        lambda path: hashlib.sha256(
            open(path, "rb").read()
        ).hexdigest()
    )

    duplicate_rows = dataframe[
        dataframe.duplicated(
            subset=["image_hash"],
            keep=False
        )
    ].copy()

    if not duplicate_rows.empty:
        # Check whether identical images have conflicting labels.
        label_counts = duplicate_rows.groupby(
            "image_hash"
        )["class_name"].nunique()

        conflicting_hashes = label_counts[
            label_counts > 1
        ]

        if not conflicting_hashes.empty:
            raise ValueError(
                "Identical images found with different class labels. "
                "Review duplicate_images.csv before training."
            )

        duplicate_rows.to_csv(
            PROCESSED_DIR / "duplicate_images.csv",
            index=False
        )

    # Keep only the first image for each unique hash.
    cleaned_dataframe = dataframe.drop_duplicates(
        subset=["image_hash"],
        keep="first"
    ).copy()

    cleaned_dataframe = cleaned_dataframe.drop(
        columns=["image_hash"]
    )

    removed_count = len(dataframe) - len(cleaned_dataframe)

    print("\n========== DUPLICATE CLEANING ==========")
    print("Original images:", len(dataframe))
    print("Duplicate groups:", duplicate_rows["image_hash"].nunique())
    print("Redundant copies removed:", removed_count)
    print("Images after cleaning:", len(cleaned_dataframe))
    print("========================================")

    return cleaned_dataframe



# ==========================================================
# SAMPLE IMAGE VISUALIZATION
# ==========================================================

def visualize_samples(dataframe, class_names):

    columns = 5
    rows = math.ceil(len(class_names) / columns)

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(20, rows * 3.5),
        squeeze=False
    )

    axes = axes.flatten()

    for index, class_name in enumerate(class_names):

        class_images = dataframe[
            dataframe["class_name"] == class_name
        ]

        ax = axes[index]

        if class_images.empty:

            ax.set_title(f"{class_name}\nNo images")
            ax.axis("off")
            continue

        selected_path = random.choice(
            class_images["image_path"].tolist()
        )

        try:

            with Image.open(selected_path) as image:
                ax.imshow(image.convert("RGB"))

            ax.set_title(
                class_name.replace("__", "\n").replace("_", " "),
                fontsize=9
            )

        except (OSError, ValueError) as error:

            ax.set_title(f"{class_name}\nImage error")
            print(f"Unable to display {selected_path}: {error}")

        ax.axis("off")

    for index in range(len(class_names), len(axes)):
        axes[index].axis("off")

    plt.suptitle(
        "Plant Disease Dataset - Sample Images",
        fontsize=18,
        fontweight="bold"
    )

    plt.tight_layout()

    fig.savefig(
        REPORT_DIR / "sample_images.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)

    print("Sample image report saved.")


# ==========================================================
# CLASS DISTRIBUTION VISUALIZATION
# ==========================================================

def visualize_class_distribution(dataframe):

    class_counts = (
        dataframe["class_name"]
        .value_counts()
        .sort_values()
    )

    fig, ax = plt.subplots(figsize=(15, 10))

    colors = plt.cm.tab20(
        np.linspace(0, 1, len(class_counts))
    )

    bars = ax.barh(
        class_counts.index,
        class_counts.values,
        color=colors,
        edgecolor="black"
    )

    for bar, count in zip(bars, class_counts.values):

        ax.text(
            bar.get_width() + 10,
            bar.get_y() + bar.get_height() / 2,
            str(count),
            va="center",
            fontsize=8
        )

    ax.set_xlabel("Number of Images")
    ax.set_ylabel("Plant Disease Classes")

    ax.set_title(
        "Plant Disease Dataset - Class Distribution"
    )

    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.3
    )

    ax.set_xlim(0, max(class_counts.values) * 1.15)

    plt.tight_layout()

    fig.savefig(
        REPORT_DIR / "class_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)

    print("Class distribution report saved.")


# ==========================================================
# DATASET SPLITTING
# ==========================================================

def split_dataset(dataframe):

    if not np.isclose(
        TRAIN_RATIO + VALIDATION_RATIO + TEST_RATIO,
        1.0
    ):
        raise ValueError(
            "Train, validation and test ratios must sum to 1."
        )

    train_dataframe, temporary_dataframe = train_test_split(
        dataframe,
        test_size=(1 - TRAIN_RATIO),
        random_state=RANDOM_SEED,
        stratify=dataframe["label"]
    )

    test_fraction = (
        TEST_RATIO / (VALIDATION_RATIO + TEST_RATIO)
    )

    validation_dataframe, test_dataframe = train_test_split(
        temporary_dataframe,
        test_size=test_fraction,
        random_state=RANDOM_SEED,
        stratify=temporary_dataframe["label"]
    )

    splits = {
        "train": train_dataframe,
        "validation": validation_dataframe,
        "test": test_dataframe
    }

    for split_name, split_dataframe in splits.items():

        split_dataframe.to_csv(
            PROCESSED_DIR / f"{split_name}_manifest.csv",
            index=False
        )

    print("\n========== DATASET SPLIT ==========")

    for name, split_dataframe in splits.items():

        print(
            f"{name.title()}: {len(split_dataframe)} images"
        )

    print("===================================")

    return splits


# ==========================================================
# IMAGE LOADING AND PREPROCESSING
# ==========================================================

def load_and_preprocess_image(image_path, label):

    image_bytes = tf.io.read_file(image_path)

    image = tf.io.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(
        image,
        IMAGE_SIZE
    )

    image = tf.cast(image, tf.float32) / 255.0

    return image, label


# ==========================================================
# DATA AUGMENTATION
# ==========================================================

def create_augmentation_layer():

    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.10),
        tf.keras.layers.RandomZoom(0.10)
    ], name="data_augmentation")


# ==========================================================
# TENSORFLOW DATASET CREATION
# ==========================================================

def create_tensorflow_dataset(
    dataframe,
    training=False
):

    image_paths = dataframe["image_path"].values
    labels = dataframe["label"].values

    dataset = tf.data.Dataset.from_tensor_slices(
        (image_paths, labels)
    )

    if training:

        dataset = dataset.shuffle(
            buffer_size=len(dataframe),
            seed=RANDOM_SEED,
            reshuffle_each_iteration=True
        )

    dataset = dataset.map(
        load_and_preprocess_image,
        num_parallel_calls=AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)

    if training:

        augmentation = create_augmentation_layer()

        dataset = dataset.map(
            lambda images, labels: (
                augmentation(images, training=True),
                labels
            ),
            num_parallel_calls=AUTOTUNE
        )

    dataset = dataset.prefetch(AUTOTUNE)

    return dataset


# ==========================================================
# COMPLETE DATA PIPELINE
# ==========================================================


def run_data_pipeline():

    print("\nStarting PlantCare AI Data Pipeline...")

    # 1. Discover dataset
    dataframe, class_names = discover_dataset()

    # 2. Inspect dataset
    class_counts = inspect_dataset(
        dataframe,
        class_names
    )

    # 3. Validate images
    dataframe = validate_images(dataframe)

    if dataframe.empty:
        raise ValueError("No valid images remain after validation.")

    # 4. Refresh class names and labels
    remaining_classes = sorted(
        dataframe["class_name"].unique().tolist()
    )

    class_to_index = {
        class_name: index
        for index, class_name in enumerate(remaining_classes)
    }

    dataframe["label"] = dataframe["class_name"].map(
        class_to_index
    )

    class_names = remaining_classes

    # 5. Remove exact duplicate entries
    dataframe = detect_duplicates(dataframe)

    print("Duplicate cleaning completed.")
    print("Unique images available:", len(dataframe))

    # 6. Recalculate class counts after cleaning
    class_counts = dataframe["class_name"].value_counts()

    if class_counts.min() < 3:
        raise ValueError(
            "Every class needs at least three images "
            "for stratified splitting."
        )

    # 7. Visualize cleaned dataset
    visualize_samples(
        dataframe,
        class_names
    )

    visualize_class_distribution(dataframe)

    # 8. Split dataset
    splits = split_dataset(dataframe)

    # 9. Create TensorFlow datasets
    train_dataset = create_tensorflow_dataset(
        splits["train"],
        training=True
    )

    validation_dataset = create_tensorflow_dataset(
        splits["validation"],
        training=False
    )

    test_dataset = create_tensorflow_dataset(
        splits["test"],
        training=False
    )

    print("\nPlantCare AI Data Pipeline completed successfully.")

    return {
        "train_dataset": train_dataset,
        "validation_dataset": validation_dataset,
        "test_dataset": test_dataset,
        "class_names": class_names,
        "num_classes": len(class_names),
        "splits": splits,
        "class_counts": class_counts,
        "duplicates": len(dataframe)
    }


# ==========================================================
# PIPELINE EXECUTION
# ==========================================================

if __name__ == "__main__":

    pipeline_output = run_data_pipeline()

    print("\n========== PIPELINE VERIFICATION ==========")

    print("Number of classes:", pipeline_output["num_classes"])

    print("Class names:", pipeline_output["class_names"])

    for dataset_name in [
        "train_dataset",
        "validation_dataset",
        "test_dataset"
    ]:

        dataset = pipeline_output[dataset_name]

        images, labels = next(iter(dataset))

        print(f"\n{dataset_name}:")
        print("Image batch shape:", images.shape)
        print("Label batch shape:", labels.shape)

    print("\nData pipeline execution completed.")
