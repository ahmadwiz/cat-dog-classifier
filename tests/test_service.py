"""Security boundary and model integration checks; no real training data needed."""

from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from app import MAX_UPLOAD_BYTES, create_app
from images import IMAGE_SIZE, InvalidImage, decode_image
from train import collect_records, find_dataset_root


def image_bytes(mode="RGB", size=(24, 16), color=None, format="PNG"):
    stream = BytesIO()
    Image.new(mode, size, color).save(stream, format=format)
    return stream.getvalue()


class Predictor:
    def __init__(self, score=0.8):
        self.score = score
        self.last_input = None

    def predict(self, values, verbose=0):
        self.last_input = values
        return np.array([[self.score]])


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.predictor = Predictor()
        self.app = create_app(predictor=self.predictor)
        self.client = self.app.test_client()

    def upload(self, payload=None, name="photo.png"):
        return self.client.post("/predict", data={"image": (BytesIO(payload if payload is not None else image_bytes()), name)})

    def test_page_and_health(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Classify photo", response.data)
        self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(self.client.get("/health").json["model_ready"], True)

    def test_predicts_with_expected_shape_and_raw_pixels(self):
        response = self.upload(image_bytes(color=(255, 128, 0)))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["label"], "dog")
        self.assertEqual(self.predictor.last_input.shape, (1, 256, 256, 3))
        np.testing.assert_array_equal(self.predictor.last_input[0, 0, 0], [255, 128, 0])

    def test_cat_and_threshold_mapping(self):
        self.predictor.score = 0.1
        self.assertEqual(self.upload().json["label"], "cat")
        self.predictor.score = 0.5
        self.assertEqual(self.upload().json["label"], "dog")

    def test_rejects_missing_file_empty_file_and_wrong_content_type(self):
        self.assertEqual(self.client.post("/predict", json={"image": "abc"}).status_code, 415)
        response = self.client.post("/predict", data={}, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.upload(b"").status_code, 400)
        self.assertEqual(self.upload(name="").status_code, 400)

    def test_rejects_renamed_text_corrupt_and_unsupported_images(self):
        self.assertEqual(self.upload(b"<script>alert(1)</script>", "cat.jpg").status_code, 400)
        self.assertEqual(self.upload(image_bytes()[:40]).status_code, 400)
        self.assertEqual(self.upload(image_bytes(format="BMP"), "image.bmp").status_code, 400)

    def test_rejects_multiple_images_and_extra_fields(self):
        response = self.client.post("/predict", data={"image": [(BytesIO(image_bytes()), "a.png"), (BytesIO(image_bytes()), "b.png")]})
        self.assertEqual(response.status_code, 400)
        response = self.client.post("/predict", data={"image": (BytesIO(image_bytes()), "a.png"), "extra": "value"})
        self.assertEqual(response.status_code, 400)

    def test_rejects_oversized_request(self):
        self.assertEqual(self.upload(b"x" * MAX_UPLOAD_BYTES).status_code, 413)

    def test_rejects_excessive_pixels_before_inference(self):
        with patch("images.MAX_PIXELS", 10):
            response = self.upload()
        self.assertEqual(response.status_code, 400)
        self.assertIsNone(self.predictor.last_input)

    def test_converts_grayscale_and_rgba(self):
        for mode in ("L", "RGBA"):
            self.assertEqual(self.upload(image_bytes(mode=mode)).status_code, 200)

    def test_missing_model_is_truthful(self):
        with tempfile.TemporaryDirectory() as directory:
            client = create_app(model_dir=directory).test_client()
            self.assertEqual(client.get("/health").status_code, 503)
            self.assertIn(b"Model not installed yet.", client.get("/").data)
            response = client.post("/predict", data={"image": (BytesIO(image_bytes()), "a.png")})
            self.assertEqual(response.status_code, 503)

    def test_invalid_scores_do_not_leak_internal_errors(self):
        self.predictor.score = float("nan")
        with self.assertLogs(self.app.logger, level="ERROR"):
            response = self.upload()
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("Invalid model score", response.get_data(as_text=True))
        self.predictor.score = 0.8
        self.assertEqual(self.upload().status_code, 200)  # semaphore released on failure

    def test_parallel_prediction_is_rejected(self):
        original = self.predictor.predict
        nested_status = []
        def predict(values, verbose=0):
            nested_status.append(self.upload().status_code)
            return original(values, verbose)
        self.predictor.predict = predict
        self.assertEqual(self.upload().status_code, 200)
        self.assertEqual(nested_status, [429])

    def test_filename_is_never_used_as_a_path(self):
        self.assertEqual(self.upload(name="../../outside.png").status_code, 200)


class DatasetTests(unittest.TestCase):
    def test_split_deduplicates_and_keeps_all_sets_disjoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ("train", "test"):
                for label, name in enumerate(("cats", "dogs")):
                    folder = root / split / name
                    folder.mkdir(parents=True)
                    for number in range(4 if split == "train" else 2):
                        payload = image_bytes(color=(label * 90 + number, 50 if split == "train" else 150, 30))
                        (folder / f"{number}.png").write_bytes(payload)
            (root / "train/cats/duplicate.png").write_bytes((root / "test/cats/0.png").read_bytes())
            (root / "train/cats/corrupt.jpg").write_bytes(b"invalid")
            splits = collect_records(find_dataset_root(root))
            hashes = [{item["sha256"] for item in splits[name]} for name in ("train", "validation", "test")]
            self.assertFalse(hashes[0] & hashes[1] or hashes[0] & hashes[2] or hashes[1] & hashes[2])
            self.assertEqual(len(splits["skipped"]), 2)
            self.assertEqual(splits, collect_records(root))


class TensorFlowIntegrationTests(unittest.TestCase):
    def test_loads_real_keras_artifact_and_runs_predict(self):
        import tensorflow as tf
        from train import PREPROCESSING
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = tf.keras.Sequential([
                tf.keras.layers.Input(shape=(*IMAGE_SIZE, 3)),
                tf.keras.layers.Rescaling(1 / 255),
                tf.keras.layers.Conv2D(1, 1),
                tf.keras.layers.GlobalAveragePooling2D(),
                tf.keras.layers.Dense(1, activation="sigmoid"),
            ])
            # Deterministic test-only model; never installed as the trained project model.
            for variable in model.weights:
                variable.assign(np.zeros(variable.shape))
            model.save(root / "cat_dog.keras")
            (root / "metadata.json").write_text(json.dumps({"image_size": list(IMAGE_SIZE), "class_names": ["cat", "dog"], "preprocessing": PREPROCESSING}), encoding="utf-8")
            client = create_app(model_dir=root).test_client()
            self.assertEqual(client.get("/health").status_code, 200)
            response = client.post("/predict", data={"image": (BytesIO(image_bytes()), "test.png")})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json, {"label": "dog", "dog_score": 0.5})


if __name__ == "__main__":
    unittest.main()
