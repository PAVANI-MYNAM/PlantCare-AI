
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image

from config import MODEL_DIR, REPORT_DIR, IMAGE_SIZE


MODEL_PATH = MODEL_DIR / "plantcare_mobilenetv2.h5"
GRADCAM_DIR = REPORT_DIR / "gradcam"

GRADCAM_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================================
# LOAD TRAINED MODEL
# ==========================================================

def load_trained_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    model = tf.keras.models.load_model(
        str(MODEL_PATH)
    )

    print("PlantCare AI model loaded successfully.")

    return model


# ==========================================================
# FIND MOBILENETV2 BASE MODEL
# ==========================================================

def find_base_model(model):

    for layer in model.layers:

        if isinstance(layer, tf.keras.Model):

            if "mobilenetv2" in layer.name.lower():
                return layer

    raise ValueError(
        "MobileNetV2 base model could not be found."
    )


# ==========================================================
# FIND LAST CONVOLUTIONAL LAYER
# ==========================================================

def find_last_conv_layer(base_model):

    # Prefer MobileNetV2's final activation layer.
    try:
        return base_model.get_layer("out_relu")

    except ValueError:
        pass

    # Fallback: find the last Conv2D layer.
    for layer in reversed(base_model.layers):

        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer

    raise ValueError(
        "No suitable convolutional layer was found."
    )


# ==========================================================
# PREPARE IMAGE
# ==========================================================

def preprocess_image(image_path):

    image = Image.open(image_path).convert("RGB")

    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    # Dataset images were normalized to [0, 1].
    image_array = image_array / 255.0

    image_tensor = np.expand_dims(
        image_array,
        axis=0
    )

    return image, image_tensor


# ==========================================================
# BUILD GRAD-CAM FEATURE EXTRACTOR
# ==========================================================


def build_gradcam_model(model):

    base_model = find_base_model(model)

    last_conv_layer = find_last_conv_layer(base_model)

    # Find MobileNetV2's position in the main model.
    base_index = model.layers.index(base_model)

    if base_index == 0:
        raise ValueError(
            "Expected a preprocessing layer before MobileNetV2."
        )

    # The layer immediately before MobileNetV2
    # should be the Rescaling layer.
    preprocessing_layer = model.layers[base_index - 1]

    if not isinstance(
        preprocessing_layer,
        tf.keras.layers.Rescaling
    ):
        raise ValueError(
            "Expected a Rescaling layer before MobileNetV2, "
            f"but found: {preprocessing_layer.name}"
        )

    # Extract the final convolutional feature maps
    # and MobileNetV2's output.
    feature_extractor = tf.keras.Model(
        inputs=base_model.input,
        outputs=[
            last_conv_layer.output,
            base_model.output
        ]
    )

    classifier_layers = model.layers[base_index + 1:]

    return (
        preprocessing_layer,
        feature_extractor,
        classifier_layers,
        last_conv_layer.name
    )



# ==========================================================
# GENERATE GRAD-CAM HEATMAP
# ==========================================================


def generate_gradcam(
    model,
    image_tensor,
    class_index=None
):

    (
        preprocessing_layer,
        feature_extractor,
        classifier_layers,
        layer_name
    ) = build_gradcam_model(model)

    # Apply the model's original input preprocessing.
    # Input image is already normalized to [0, 1].
    base_input = preprocessing_layer(
        image_tensor,
        training=False
    )

    with tf.GradientTape() as tape:

        # Extract convolutional features.
        conv_outputs, base_outputs = feature_extractor(
            base_input,
            training=False
        )

        tape.watch(conv_outputs)

        # Pass through the classification head.
        predictions = base_outputs

        for layer in classifier_layers:

            predictions = layer(
                predictions,
                training=False
            )

        if class_index is None:

            class_index = tf.argmax(
                predictions[0]
            )

        class_score = predictions[:, class_index]

    # Calculate gradients.
    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    if gradients is None:
        raise RuntimeError(
            "Grad-CAM gradients could not be calculated."
        )

    # Average gradients over spatial dimensions.
    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    # Calculate weighted feature maps.
    heatmap = tf.reduce_sum(
        conv_outputs * pooled_gradients,
        axis=-1
    )

    # Retain positive activations.
    heatmap = tf.maximum(
        heatmap,
        0
    )

    # Normalize between 0 and 1.
    heatmap = heatmap / (
        tf.reduce_max(heatmap)
        + tf.keras.backend.epsilon()
    )

    return (
        heatmap.numpy(),
        predictions.numpy()[0],
        layer_name
    )

# ==========================================================
# CREATE HEATMAP OVERLAY
# ==========================================================

def create_heatmap_overlay(
    original_image,
    heatmap,
    alpha=0.4
):

    heatmap_image = Image.fromarray(
        np.uint8(255 * heatmap)
    )

    heatmap_image = heatmap_image.resize(
        original_image.size,
        Image.Resampling.BILINEAR
    )

    heatmap_array = np.asarray(
        heatmap_image
    ) / 255.0

    # Apply the JET color map.
    colored_heatmap = plt.get_cmap("jet")(
        heatmap_array
    )[:, :, :3]

    colored_heatmap = np.uint8(
        colored_heatmap * 255
    )

    colored_heatmap = Image.fromarray(
        colored_heatmap
    )

    overlay = Image.blend(
        original_image.convert("RGB"),
        colored_heatmap,
        alpha
    )

    return overlay


# ==========================================================
# COMPLETE EXPLAINABILITY PIPELINE
# ==========================================================

def explain_image(
    image_path,
    class_names=None,
    model=None,
    alpha=0.4
):

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    if model is None:
        model = load_trained_model()

    print("\nGenerating Grad-CAM explanation...")

    original_image, image_tensor = preprocess_image(
        image_path
    )

    heatmap, predictions, layer_name = generate_gradcam(
        model,
        image_tensor
    )

    predicted_index = int(
        np.argmax(predictions)
    )

    confidence = float(
        predictions[predicted_index]
    )

    if class_names is not None:
        predicted_class = class_names[predicted_index]
    else:
        predicted_class = str(predicted_index)

    overlay = create_heatmap_overlay(
        original_image,
        heatmap,
        alpha
    )

    # Save individual heatmap.
    heatmap_path = GRADCAM_DIR / (
        f"{image_path.stem}_heatmap.png"
    )

    heatmap_image = Image.fromarray(
        np.uint8(255 * heatmap)
    )

    heatmap_image.save(heatmap_path)

    # Save overlay.
    overlay_path = GRADCAM_DIR / (
        f"{image_path.stem}_gradcam.png"
    )

    overlay.save(overlay_path)

    print("\n========== GRAD-CAM RESULTS ==========")
    print("Predicted class:", predicted_class)
    print(f"Confidence: {confidence:.4f}")
    print("Convolutional layer:", layer_name)
    print("Heatmap saved:", heatmap_path)
    print("Overlay saved:", overlay_path)
    print("======================================")

    return {
        "predicted_class": predicted_class,
        "predicted_index": predicted_index,
        "confidence": confidence,
        "heatmap": heatmap,
        "overlay": overlay,
        "heatmap_path": heatmap_path,
        "overlay_path": overlay_path,
        "layer_name": layer_name
    }


# ==========================================================
# RUN A SAMPLE EXPLANATION
# ==========================================================


if __name__ == "__main__":

    print("\nPLANTCARE AI - GRAD-CAM EXPLAINABILITY")
    print("=" * 50)

    model = load_trained_model()

    # Use the same sorted class order as the dataset pipeline.
    from config import DATASET_DIR

    class_names = sorted([
        folder.name
        for folder in DATASET_DIR.iterdir()
        if folder.is_dir()
    ])

    sample_folder = DATASET_DIR / "Tomato_healthy"

    image_files = [
        path for path in sample_folder.iterdir()
        if path.suffix.lower() in {
            ".jpg", ".jpeg", ".png"
        }
    ]

    if not image_files:
        raise FileNotFoundError(
            "No sample images found."
        )

    explain_image(
        image_path=image_files[0],
        class_names=class_names,
        model=model
    )

    print("\nGrad-CAM completed successfully.")

