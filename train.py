"""Train the assigned tutorial CNN with separate validation and test data."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import zipfile

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

from images import IMAGE_SIZE, InvalidImage, decode_image

CLASS_NAMES = ["cat", "dog"]
PREPROCESSING = "rgb_bilinear_raw_0_255_rescaling_in_model"


def find_dataset_root(path):
    path = Path(path).resolve()
    candidates = [path, path / "dogs_vs_cats", path / "dogsvscats"]
    for candidate in candidates:
        if (candidate / "train").is_dir() and (candidate / "test").is_dir():
            return candidate
    raise ValueError("Choose the extracted directory containing train/ and test/.")


def collect_records(root, validation_fraction=0.2, seed=42):
    """Verify images and prevent exact duplicates leaking between data splits."""
    seen = {}
    skipped = []

    def scan(split):
        records = []
        folders = sorted(path for path in (root / split).iterdir() if path.is_dir())
        labels_found = set()
        for folder in folders:
            name = folder.name.lower()
            aliases = {"cat": "cat", "cats": "cat", "dog": "dog", "dogs": "dog"}
            if name not in aliases:
                raise ValueError(f"Unexpected class directory: {folder}")
            label = CLASS_NAMES.index(aliases[name])
            if label in labels_found:
                raise ValueError(f"Multiple directories for class {aliases[name]} in {split}.")
            labels_found.add(label)
            for path in sorted(folder.iterdir()):
                if not path.is_file():
                    continue
                relative = path.relative_to(root).as_posix()
                try:
                    content = path.read_bytes()
                    decode_image(content)
                except (InvalidImage, OSError) as exc:
                    skipped.append({"path": relative, "reason": str(exc)})
                    continue
                digest = hashlib.sha256(content).hexdigest()
                if digest in seen:
                    if seen[digest]["label"] != label:
                        raise ValueError(f"Identical image has conflicting labels: {relative}")
                    skipped.append({"path": relative, "reason": "exact duplicate", "original": seen[digest]["path"]})
                    continue
                record = {"path": relative, "label": label, "sha256": digest}
                seen[digest] = record
                records.append(record)
        if labels_found != {0, 1}:
            raise ValueError(f"{split}/ must contain cats/ and dogs/ (or cat/ and dog/).")
        return records

    # Test images take precedence: matching training images are excluded.
    test = scan("test")
    source = scan("train")
    training, validation = [], []
    rng = random.Random(seed)
    for label in (0, 1):
        records = [record for record in source if record["label"] == label]
        if len(records) < 2 or not any(record["label"] == label for record in test):
            raise ValueError("Need at least two unique training images and one test image per class.")
        rng.shuffle(records)
        count = max(1, int(len(records) * validation_fraction))
        validation.extend(records[:count])
        training.extend(records[count:])
    rng.shuffle(training)
    return {"train": training, "validation": validation, "test": test, "skipped": skipped}


def make_dataset(root, records, batch_size, training=False, seed=42):
    import tensorflow as tf
    paths = [str(root / record["path"]) for record in records]
    labels = np.asarray([record["label"] for record in records], dtype=np.float32)
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        dataset = dataset.shuffle(len(records), seed=seed, reshuffle_each_iteration=True)

    def load(path, label):
        def read(value):
            raw_path = value.item() if isinstance(value, np.ndarray) else value
            return decode_image(Path(raw_path.decode("utf-8")).read_bytes())
        image = tf.numpy_function(read, [path], tf.float32)
        image.set_shape((*IMAGE_SIZE, 3))
        return image, tf.reshape(label, (1,))

    # Bound buffering; never cache the entire image dataset in RAM.
    return dataset.map(load, num_parallel_calls=2).batch(batch_size).prefetch(1)


def build_model():
    import tensorflow as tf
    layers = tf.keras.layers
    model = tf.keras.Sequential([
        layers.Input(shape=(*IMAGE_SIZE, 3)),
        layers.Rescaling(1.0 / 255),
    ], name="tutorial_cat_dog_cnn")
    for filters in (32, 64, 128):
        model.add(layers.Conv2D(filters, (3, 3), padding="valid", activation="relu"))
        model.add(layers.BatchNormalization())
        model.add(layers.MaxPooling2D((2, 2), strides=(2, 2)))
    model.add(layers.Flatten())
    for units in (128, 64, 32):
        model.add(layers.Dense(units, activation="relu"))
        model.add(layers.Dropout(0.1))
    model.add(layers.Dense(1, activation="sigmoid"))
    return model


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def train(data_root, output_dir=".", epochs=15, batch_size=32, seed=42):
    import tensorflow as tf
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if epochs < 1 or batch_size < 1:
        raise ValueError("Epochs and batch size must be positive.")
    tf.keras.utils.set_random_seed(seed)
    root = find_dataset_root(data_root)
    output = Path(output_dir).resolve()
    model_dir = output / "model"
    reports = output / "training-output"
    model_dir.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    print("Checking dataset integrity and removing exact duplicates...", flush=True)
    splits = collect_records(root, seed=seed)
    write_json(reports / "split-manifest.json", {"seed": seed, "class_names": CLASS_NAMES, **splits})
    counts = {name: dict(Counter(CLASS_NAMES[r["label"]] for r in splits[name]))
              for name in ("train", "validation", "test")}
    print("Split counts:", counts, "Skipped:", len(splits["skipped"]), flush=True)
    datasets = {name: make_dataset(root, splits[name], batch_size, name == "train", seed)
                for name in ("train", "validation", "test")}
    model = build_model()
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    model.summary()
    checkpoint = reports / "best.weights.h5"
    csv_logger = tf.keras.callbacks.CSVLogger(str(reports / "history.csv"))
    try:
        history = model.fit(
            datasets["train"], validation_data=datasets["validation"], epochs=epochs, shuffle=False,
            callbacks=[
                tf.keras.callbacks.ModelCheckpoint(str(checkpoint), monitor="val_loss", save_best_only=True, save_weights_only=True),
                tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
                csv_logger,
            ],
        )
    finally:
        if getattr(csv_logger, "csv_file", None) is not None:
            csv_logger.csv_file.close()
    model.load_weights(checkpoint)
    loss, accuracy = model.evaluate(datasets["test"], verbose=1)
    probabilities = model.predict(datasets["test"], verbose=1).reshape(-1)
    actual = np.asarray([record["label"] for record in splits["test"]])
    predicted = (probabilities >= 0.5).astype(int)
    confusion = tf.math.confusion_matrix(actual, predicted, num_classes=2).numpy()
    per_class = {}
    for index, name in enumerate(CLASS_NAMES):
        tp = int(confusion[index, index])
        precision = tp / max(1, int(confusion[:, index].sum()))
        recall = tp / max(1, int(confusion[index, :].sum()))
        per_class[name] = {"precision": precision, "recall": recall,
                           "f1": 2 * precision * recall / max(1e-12, precision + recall)}
    metrics = {
        "test_accuracy": float(accuracy), "test_loss": float(loss),
        "epochs_run": len(history.history["loss"]), "best_epoch": int(np.argmin(history.history["val_loss"]) + 1),
        "split_counts": counts, "skipped_images": len(splits["skipped"]),
        "class_names": CLASS_NAMES, "confusion_matrix_rows_actual_columns_predicted": confusion.tolist(),
        "per_class": per_class, "tensorflow_version": tf.__version__,
    }
    write_json(reports / "metrics.json", metrics)
    write_json(reports / "history.json", {key: [float(value) for value in values] for key, values in history.history.items()})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, metric in zip(axes, ("accuracy", "loss")):
        epoch_numbers = range(1, len(history.history[metric]) + 1)
        axis.plot(epoch_numbers, history.history[metric], label="Training")
        axis.plot(epoch_numbers, history.history["val_" + metric], label="Validation")
        axis.set(xlabel="Epoch", ylabel=metric.title(), title=f"CNN {metric}")
        axis.legend()
    fig.tight_layout()
    fig.savefig(reports / "training-curves.png", dpi=160)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(5, 4))
    axis.imshow(confusion, cmap="Blues")
    axis.set(xticks=[0, 1], yticks=[0, 1], xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
             xlabel="Predicted label", ylabel="Actual label", title="Held-out test set")
    for row in range(2):
        for col in range(2):
            axis.text(col, row, str(confusion[row, col]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(reports / "confusion-matrix.png", dpi=160)
    plt.close(fig)

    # Save inference architecture + trained weights without bulky Adam optimizer state.
    inference_model = build_model()  # fresh, uncompiled: clone_model may copy compile state
    inference_model.set_weights(model.get_weights())
    artifact = model_dir / "cat_dog.keras"
    inference_model.save(artifact)
    metadata = {
        "class_names": CLASS_NAMES, "class_mapping": {"0": "cat", "1": "dog"},
        "image_size": list(IMAGE_SIZE), "preprocessing": PREPROCESSING,
        "threshold": 0.5, "tensorflow_version": tf.__version__, "keras_version": tf.keras.__version__,
        "model_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(), "test_accuracy": float(accuracy),
    }
    write_json(model_dir / "metadata.json", metadata)
    reloaded = tf.keras.models.load_model(artifact, compile=False, safe_mode=True)
    sample = next(iter(datasets["test"]))[0][:2]
    np.testing.assert_allclose(model.predict(sample, verbose=0), reloaded.predict(sample, verbose=0), rtol=1e-5, atol=1e-6)
    with zipfile.ZipFile(output / "trained-artifacts.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in (artifact, model_dir / "metadata.json", reports / "metrics.json", reports / "history.csv",
                     reports / "training-curves.png", reports / "confusion-matrix.png", reports / "split-manifest.json"):
            archive.write(path, path.relative_to(output))
    print(json.dumps(metrics, indent=2))
    print(f"Saved and reload-verified: {artifact} ({artifact.stat().st_size / 1024**2:.1f} MB)")
    print(f"Download: {output / 'trained-artifacts.zip'}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(args.data_root, args.output_dir, args.epochs, args.batch_size, args.seed)
