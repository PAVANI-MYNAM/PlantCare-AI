from flask import Flask

from config import UPLOAD_DIR


def create_app():

    app = Flask(__name__)

    app.secret_key = "plantcare-ai-local-secret-key"

    app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)
    app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    from app.routes import main

    app.register_blueprint(main)

    return app