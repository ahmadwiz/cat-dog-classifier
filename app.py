"""Flask upload service. Start locally with: python -m flask --app app run"""

import json
import logging
import os
from pathlib import Path
import threading

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

from flask import Flask, jsonify, render_template, request
import numpy as np
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from images import IMAGE_SIZE, InvalidImage, decode_image

ROOT = Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = 5 * 1024 * 1024


def load_predictor(directory):
    """Load trusted local artifacts only; uploads are always images, never models."""
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if (metadata.get("class_names") != ["cat", "dog"]
            or metadata.get("image_size") != list(IMAGE_SIZE)
            or metadata.get("preprocessing") != "rgb_bilinear_raw_0_255_rescaling_in_model"):
        raise ValueError("Model metadata is incompatible with the server.")
    import tensorflow as tf
    model = tf.keras.models.load_model(directory / "cat_dog.keras", compile=False, safe_mode=True)
    if tuple(model.input_shape[1:]) != (*IMAGE_SIZE, 3) or model.output_shape != (None, 1):
        raise ValueError("Model must accept 256x256 RGB and return one sigmoid score.")
    model.predict(np.zeros((1, *IMAGE_SIZE, 3), dtype=np.float32), verbose=0)
    return model


def create_app(predictor=None, model_dir=None):
    application = Flask(__name__)
    application.config.update(
        MAX_CONTENT_LENGTH=MAX_UPLOAD_BYTES,
        MAX_FORM_MEMORY_SIZE=64 * 1024,
        MAX_FORM_PARTS=4,
        DEBUG=False,
    )
    if predictor is None:
        directory = Path(model_dir or os.environ.get("MODEL_DIR", ROOT / "model"))
        if (directory / "cat_dog.keras").is_file() and (directory / "metadata.json").is_file():
            predictor = load_predictor(directory)  # invalid present artifacts fail startup
        else:
            application.logger.warning("Model missing. Train it and copy artifacts into model/.")
    application.config["MODEL_READY"] = predictor is not None
    prediction_slot = threading.BoundedSemaphore(1)

    @application.after_request
    def security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "img-src 'self' blob:; connect-src 'self'; object-src 'none'; "
            "base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
        )
        response.headers["Cache-Control"] = "no-store"
        return response

    @application.get("/")
    def index():
        return render_template("index.html", model_ready=application.config["MODEL_READY"])

    @application.get("/health")
    def health():
        ready = application.config["MODEL_READY"]
        return jsonify(status="ready" if ready else "model_missing", model_ready=ready), 200 if ready else 503

    @application.post("/predict")
    def predict():
        if request.mimetype != "multipart/form-data":
            return jsonify(error="Use a multipart form with one image file."), 415
        uploads = list(request.files.items(multi=True))
        if len(uploads) != 1 or uploads[0][0] != "image" or not uploads[0][1].filename:
            return jsonify(error="Select exactly one image in the 'image' field."), 400
        if request.form:
            return jsonify(error="Unexpected form fields."), 400
        try:
            pixels = decode_image(uploads[0][1].read(MAX_UPLOAD_BYTES + 1))
        except InvalidImage as exc:
            return jsonify(error=str(exc)), 400
        if predictor is None:
            return jsonify(error="The trained model is not installed yet."), 503
        if not prediction_slot.acquire(blocking=False):
            response = jsonify(error="The classifier is busy. Try again shortly.")
            response.headers["Retry-After"] = "2"
            return response, 429
        try:
            output = np.asarray(predictor.predict(pixels[np.newaxis, ...], verbose=0))
            if output.shape != (1, 1):
                raise ValueError("Unexpected prediction shape.")
            score = float(output[0, 0])
            if not np.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Invalid model score.")
            label = "dog" if score >= 0.5 else "cat"
            return jsonify(label=label, dog_score=round(score, 6))
        finally:
            prediction_slot.release()

    @application.errorhandler(RequestEntityTooLarge)
    def oversized(_error):
        return jsonify(error="Upload is too large. The entire request must be under 5 MB."), 413

    @application.errorhandler(Exception)
    def unexpected(error):
        if isinstance(error, HTTPException):
            return jsonify(error=error.description), error.code
        application.logger.exception("Request failed")
        return jsonify(error="The server could not process this request. Please try again."), 500

    return application


logging.basicConfig(level=logging.INFO)
app = create_app()
