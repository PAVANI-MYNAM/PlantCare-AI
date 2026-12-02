
from pathlib import Path

from config import DATASET_DIR
from src.data_pipeline import run_data_pipeline
from src.model_pipeline import run_model_pipeline
from src.evaluation_pipeline import run_evaluation_pipeline
from src.explainability import (
    load_trained_model,
    explain_image
)


def main():

    print("\nPLANTCARE AI - COMPLETE ML PIPELINE")
    print("=" * 55)

    # Step 1: Prepare the dataset.
    # The output is reused by later stages.
    print("\nSTEP 1: DATA PREPARATION")
    pipeline_output = run_data_pipeline()

    # Step 2: Train MobileNetV2 and save the model.
    print("\nSTEP 2: MODEL TRAINING")
    model_output = run_model_pipeline(pipeline_output)

    print("\nSaved model:", model_output["model_path"])

    # Step 3: Evaluate the saved model using the test dataset.
    # Reuse the dataset output; do not run data preparation again.
    print("\nSTEP 3: MODEL EVALUATION")
    evaluation_output = run_evaluation_pipeline(
        data_pipeline_output=pipeline_output
    )

    # Step 4: Generate a Grad-CAM explanation for one sample image.
    print("\nSTEP 4: GRAD-CAM EXPLAINABILITY")

    model = load_trained_model()

    class_names = pipeline_output["class_names"]

    sample_folder = DATASET_DIR / "Tomato_healthy"

    image_files = sorted([
        path for path in sample_folder.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ])

    if not image_files:
        raise FileNotFoundError(
            f"No sample images found in: {sample_folder}"
        )

    explain_image(
        image_path=image_files[0],
        class_names=class_names,
        model=model
    )

    print("\nPlantCare AI ML pipeline completed.")
    print("Model:", model_output["model_path"])
    print("Evaluation:", evaluation_output)


if __name__ == "__main__":
    main()
