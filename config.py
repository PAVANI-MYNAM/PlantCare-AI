from pathlib import Path

# ==========================================================
# PROJECT DIRECTORIES
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "data" / "raw" / "PlantVillage"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

KNOWLEDGE_BASE_DIR = BASE_DIR / "knowledge_base"
DISEASE_INFO_PATH = KNOWLEDGE_BASE_DIR / "disease_information.json"

APP_DIR = BASE_DIR / "app"
UPLOAD_DIR = APP_DIR / "static" / "uploads"


# ==========================================================
# DATASET CONFIGURATION
# ==========================================================

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

RANDOM_SEED = 42

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# ==========================================================
# MODEL CONFIGURATION
# ==========================================================

NUM_CHANNELS = 3

MODEL_NAME = "MobileNetV2"

EPOCHS = 5
LEARNING_RATE = 0.0001


# ==========================================================
# CREATE REQUIRED DIRECTORIES
# ==========================================================

for directory in [PROCESSED_DIR, MODEL_DIR, REPORT_DIR, KNOWLEDGE_BASE_DIR, UPLOAD_DIR]:
    directory.mkdir(parents=True, exist_ok=True)
