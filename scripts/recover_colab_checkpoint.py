"""Paste this entire file into a NEW Colab code cell after interrupting training.

Keep the same runtime connected. At least one epoch must have completed.
This restores the best saved epoch, evaluates it, and creates the normal ZIP.
"""

import csv
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from train import (
    CLASS_NAMES, PREPROCESSING, build_model, find_dataset_root,
    make_dataset, write_json,
)
from images import IMAGE_SIZE

output = Path(globals().get("recovery_output", "/content/cat-dog-results"))
reports = output / "training-output"
checkpoint = reports / "best.weights.h5"
if not checkpoint.is_file():
    raise FileNotFoundError("No saved epoch found. Finish at least one full epoch before stopping.")

# dataset_path is set by the notebook's earlier dataset-download cell.
root = find_dataset_root(dataset_path)
manifest = json.loads((reports / "split-manifest.json").read_text())
test_data = make_dataset(root, manifest["test"], batch_size=16)
recovered_model = build_model()
recovered_model.load_weights(checkpoint)
artifact = output / "model/cat_dog.keras"
recovered_model.save(artifact)  # save before compile to exclude optimizer state

recovered_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
evaluation = recovered_model.evaluate(test_data, return_dict=True)
scores = recovered_model.predict(test_data, verbose=0).reshape(-1)
actual = [record["label"] for record in manifest["test"]]
confusion = tf.math.confusion_matrix(actual, scores >= 0.5, num_classes=2).numpy()
with (reports / "history.csv").open(newline="") as file:
    history = list(csv.DictReader(file))
write_json(reports / "metrics.json", {
    "test_accuracy": float(evaluation["accuracy"]), "test_loss": float(evaluation["loss"]),
    "epochs_completed": len(history), "recovered_after_interrupt": True,
    "class_names": CLASS_NAMES,
    "confusion_matrix_rows_actual_columns_predicted": confusion.tolist(),
})
write_json(output / "model/metadata.json", {
    "class_names": CLASS_NAMES, "class_mapping": {"0": "cat", "1": "dog"},
    "image_size": list(IMAGE_SIZE), "preprocessing": PREPROCESSING, "threshold": 0.5,
    "tensorflow_version": tf.__version__, "keras_version": tf.keras.__version__,
    "model_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
    "test_accuracy": float(evaluation["accuracy"]),
})
if history:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, metric in zip(axes, ("accuracy", "loss")):
        for key, label in ((metric, "Training"), ("val_" + metric, "Validation")):
            axis.plot(range(1, len(history) + 1), [float(row[key]) for row in history], label=label)
        axis.set(xlabel="Completed epoch", ylabel=metric.title())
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
with zipfile.ZipFile(output / "trained-artifacts.zip", "w", zipfile.ZIP_DEFLATED) as archive:
    for folder in (output / "model", reports):
        for file in folder.iterdir():
            if file.is_file() and file.suffix in {".keras", ".json", ".csv", ".png"}:
                archive.write(file, file.relative_to(output))
print(f"Recovered model test accuracy: {evaluation['accuracy']:.2%}")
print("Model and evidence saved. Run the notebook's final download cell now.")
