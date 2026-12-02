import uuid
import shutil
import markdown
import bleach

from pathlib import Path
from collections import Counter

from flask import Blueprint, render_template, request, redirect, url_for, flash

from werkzeug.utils import secure_filename

from config import DATASET_DIR, UPLOAD_DIR

from src.explainability import load_trained_model, explain_image, preprocess_image

from src.video_processor import extract_video_frames
from src.rag_pipeline import retrieve_information
from src.groq_advisor import generate_advisory


# ==========================================================
# BLUEPRINT CONFIGURATION
# ==========================================================

main = Blueprint("main", __name__)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi"}


# ==========================================================
# LOAD MODEL AND CLASS NAMES
# ==========================================================

_model = None

CLASS_NAMES = sorted(
    [folder.name for folder in DATASET_DIR.iterdir() if folder.is_dir()]
)

if len(CLASS_NAMES) != 15:
    raise ValueError(
        f"Expected 15 disease classes, found {len(CLASS_NAMES)}. "
        "Check the PlantVillage dataset directory."
    )


def get_model():

    global _model

    if _model is None:
        _model = load_trained_model()

    return _model


# ==========================================================
# FILE VALIDATION
# ==========================================================


def allowed_file(filename):
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def allowed_video_file(filename):
    return Path(filename).suffix.lower() in ALLOWED_VIDEO_EXTENSIONS


# ==========================================================
# VIDEO FRAME ANALYSIS
# ==========================================================


def analyze_video_frames(frame_paths, model):

    frame_predictions = []

    for frame_path in frame_paths:
        image_tensor = preprocess_image(frame_path)

        probabilities = model.predict(image_tensor, verbose=0)[0]

        predicted_index = int(probabilities.argmax())
        predicted_class = CLASS_NAMES[predicted_index]
        confidence = float(probabilities[predicted_index])

        frame_predictions.append(
            {
                "frame": frame_path.name,
                "predicted_class": predicted_class,
                "confidence": round(confidence * 100, 2),
                "probabilities": probabilities,
            }
        )

    if not frame_predictions:
        raise ValueError("No video frames were successfully analyzed.")

    # Majority voting
    class_counts = Counter(item["predicted_class"] for item in frame_predictions)

    highest_count = max(class_counts.values())

    tied_classes = [
        disease for disease, count in class_counts.items() if count == highest_count
    ]

    # Resolve ties using average class probability
    winning_class = max(
        tied_classes,
        key=lambda disease: (
            sum(
                item["probabilities"][CLASS_NAMES.index(disease)]
                for item in frame_predictions
            )
            / len(frame_predictions)
        ),
    )

    winning_frames = [
        item for item in frame_predictions if item["predicted_class"] == winning_class
    ]

    average_confidence = sum(item["confidence"] for item in winning_frames) / len(
        winning_frames
    )

    # Select representative frame for Grad-CAM
    representative_frame = max(winning_frames, key=lambda item: item["confidence"])

    return {
        "predicted_class": winning_class,
        "confidence": average_confidence / 100,
        "frame_predictions": frame_predictions,
        "representative_frame": representative_frame,
    }


# ==========================================================
# HOME PAGE
# ==========================================================


@main.route("/", methods=["GET"])
def home():

    return render_template("index.html")


# ==========================================================
# IMAGE PREDICTION AND AI ADVISORY
# ==========================================================


@main.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        flash("Please upload a plant leaf image.")
        return redirect(url_for("main.home"))

    file = request.files["image"]

    if file.filename == "":
        flash("No image was selected.")
        return redirect(url_for("main.home"))

    if not allowed_file(file.filename):
        flash("Only JPG, JPEG and PNG images are supported.")
        return redirect(url_for("main.home"))

    try:
        # 1. Save uploaded image
        original_filename = secure_filename(file.filename)

        extension = Path(original_filename).suffix.lower()

        unique_name = uuid.uuid4().hex

        image_filename = unique_name + extension

        image_path = UPLOAD_DIR / image_filename

        file.save(str(image_path))

        # 2. Load trained model
        model = get_model()

        # 3. Prediction and Grad-CAM
        explanation = explain_image(
            image_path=image_path, class_names=CLASS_NAMES, model=model
        )

        predicted_class = explanation["predicted_class"]
        confidence = explanation["confidence"]
        predicted_index = explanation["predicted_index"]

        # 4. Copy Grad-CAM overlay
        gradcam_filename = unique_name + "_gradcam.png"

        gradcam_path = UPLOAD_DIR / gradcam_filename

        shutil.copy2(explanation["overlay_path"], gradcam_path)

        # 5. Retrieve information from Pinecone
        user_question = request.form.get("question", "").strip()

        if not user_question:
            user_question = (
                "Explain the symptoms, causes, prevention "
                "and management of this plant disease."
            )

        retrieved_results = retrieve_information(
            query=user_question, predicted_class=predicted_class, top_k=4
        )

        # 6. Generate Groq advisory
        advisory = generate_advisory(
            predicted_class=predicted_class,
            user_question=user_question,
            retrieved_results=retrieved_results,
        )

        allowed_tags = [
            "p",
            "br",
            "strong",
            "em",
            "ul",
            "ol",
            "li",
            "h1",
            "h2",
            "h3",
            "h4",
            "hr",
            "blockquote",
        ]

        advisory_html = bleach.clean(
            markdown.markdown(advisory, extensions=["extra"]),
            tags=allowed_tags,
            attributes={},
            strip=True,
        )

        # 7. Display image results
        return render_template(
            "result.html",
            predicted_class=predicted_class,
            confidence=round(confidence * 100, 2),
            predicted_index=predicted_index,
            original_image=image_filename,
            gradcam_image=gradcam_filename,
            advisory=advisory,
            advisory_html=advisory_html,
            retrieved_count=len(retrieved_results),
        )

    except Exception as error:
        print("\nPLANTCARE IMAGE ERROR:", str(error))

        flash(
            "Something went wrong while processing the image. "
            "Please check the terminal for details."
        )

        return redirect(url_for("main.home"))


# ==========================================================
# VIDEO PREDICTION AND AI ADVISORY
# ==========================================================


@main.route("/predict-video", methods=["POST"])
def predict_video():

    if "video" not in request.files:
        flash("Please upload a plant video.")
        return redirect(url_for("main.home"))

    file = request.files["video"]

    if file.filename == "":
        flash("No video was selected.")
        return redirect(url_for("main.home"))

    if not allowed_video_file(file.filename):
        flash("Only MP4, MOV and AVI videos are supported.")
        return redirect(url_for("main.home"))

    unique_name = uuid.uuid4().hex

    original_filename = secure_filename(file.filename)
    extension = Path(original_filename).suffix.lower()

    video_filename = unique_name + extension
    video_path = UPLOAD_DIR / video_filename

    frame_dir = UPLOAD_DIR / f"{unique_name}_frames"

    try:
        # 1. Save uploaded video
        file.save(str(video_path))

        # 2. Extract video frames
        frame_paths = extract_video_frames(
            video_path=video_path, output_dir=frame_dir, max_frames=10
        )

        # 3. Reuse existing trained model
        model = get_model()

        # 4. Analyze extracted frames
        analysis = analyze_video_frames(frame_paths=frame_paths, model=model)

        predicted_class = analysis["predicted_class"]
        confidence = analysis["confidence"]

        frame_predictions = analysis["frame_predictions"]

        # 5. Select representative frame
        representative_frame = analysis["representative_frame"]

        representative_source = frame_dir / representative_frame["frame"]

        representative_filename = unique_name + "_representative.jpg"

        representative_destination = UPLOAD_DIR / representative_filename

        shutil.copy2(representative_source, representative_destination)

        # 6. Generate Grad-CAM
        explanation = explain_image(
            image_path=representative_destination, class_names=CLASS_NAMES, model=model
        )

        gradcam_filename = unique_name + "_video_gradcam.png"

        gradcam_path = UPLOAD_DIR / gradcam_filename

        shutil.copy2(explanation["overlay_path"], gradcam_path)

        # 7. Retrieve disease information from Pinecone
        user_question = request.form.get("question", "").strip()

        if not user_question:
            user_question = (
                "Explain the symptoms, causes, prevention "
                "and management of this plant disease."
            )

        retrieved_results = retrieve_information(
            query=user_question, predicted_class=predicted_class, top_k=4
        )

        # 8. Generate Groq advisory
        advisory = generate_advisory(
            predicted_class=predicted_class,
            user_question=user_question,
            retrieved_results=retrieved_results,
        )

        allowed_tags = [
            "p",
            "br",
            "strong",
            "em",
            "ul",
            "ol",
            "li",
            "h1",
            "h2",
            "h3",
            "h4",
            "hr",
            "blockquote",
        ]

        advisory_html = bleach.clean(
            markdown.markdown(advisory, extensions=["extra"]),
            tags=allowed_tags,
            attributes={},
            strip=True,
        )

        # 9. Display video results
        return render_template(
            "video_result.html",
            predicted_class=predicted_class,
            confidence=round(confidence * 100, 2),
            video_filename=video_filename,
            representative_image=representative_filename,
            gradcam_image=gradcam_filename,
            frame_predictions=frame_predictions,
            frame_count=len(frame_predictions),
            advisory_html=advisory_html,
            retrieved_count=len(retrieved_results),
        )

    except Exception as error:
        print("\nPLANTCARE VIDEO ERROR:", str(error))

        flash(
            "Something went wrong while processing the video. "
            "Please check the terminal for details."
        )

        return redirect(url_for("main.home"))

    finally:
        # Remove temporary extracted frames
        if frame_dir.exists():
            shutil.rmtree(frame_dir, ignore_errors=True)
