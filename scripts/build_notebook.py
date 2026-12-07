"""Generate a self-contained Colab notebook from the actual project sources."""

import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]


def markdown(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)}


cells = [
    markdown("""# Cat vs. Dog CNN — training and export

This notebook follows Pratham Bisht's [CNN tutorial](https://medium.com/@officialbishtpratham/cat-vs-dog-image-classification-using-cnn-a29aab7ba9b9) and its [source notebook](https://github.com/prathambisht2/Cat-VS-Dog-Classifier), using the assignment's [updated dataset](https://www.kaggle.com/datasets/salader/dogsvscats).

**Before running:** In Colab choose **Runtime → Change runtime type → T4 GPU** (or another available GPU). Run cells in order. GPU availability is not guaranteed.

We retain the tutorial's 256×256 input, Conv2D filters 32/64/128, BatchNormalization, MaxPooling, Flatten, dense layers 128/64/32, dropout 0.1, and sigmoid output with binary cross-entropy. Changes: normalization is inside the model, shared Pillow preprocessing is used for both training and Flask, 20% of the training images are held out for validation, exact duplicates are removed across splits, and early stopping selects the best validation loss. The provided test folder is evaluated after model selection.

You must run training to produce your own model and results. No pretrained weights or invented accuracy are included.
"""),
    markdown("## 1. Install matching versions\nIf Colab requests a restart, choose **Runtime → Restart session**, then continue with the next cell. Installation can take several minutes."),
    code('%pip install -q "tensorflow==2.22.0" "keras==3.16.0" "numpy==2.2.6" "Pillow==13.0.0" "matplotlib==3.11.2" "kagglehub==1.0.3"'),
    code('import tensorflow as tf\nprint("TensorFlow:", tf.__version__)\nprint("GPUs:", tf.config.list_physical_devices("GPU"))\nassert tf.__version__ == "2.22.0", "Restart the session after installing, then rerun this cell."'),
    markdown("## 2. Download the assigned dataset\nThe download is large. If Kaggle requests authentication, use `kagglehub.login()` interactively in a temporary cell. Never put an API token into notebook source or saved outputs. If access is unavailable, download the dataset ZIP from Kaggle, extract it into Colab, and set `dataset_path` to its directory containing `train/` and `test/`."),
    code('import kagglehub\ndataset_path = kagglehub.dataset_download("salader/dogsvscats")\nprint("Dataset directory:", dataset_path)'),
    markdown("## 3. Create the shared image preprocessing module\nFiles are verified, converted to RGB, corrected for EXIF orientation, and resized with bilinear interpolation. The CNN rescales raw pixel values from [0,255] to [0,1]."),
    code('%%writefile images.py\n' + (root / "images.py").read_text(encoding="utf-8")),
    markdown("## 4. Create the training program\nThis is the same `train.py` included in the Flask project. Expand this cell to inspect the architecture, data splitting, evaluation, and export code."),
    code('%%writefile train.py\n' + (root / "train.py").read_text(encoding="utf-8")),
    markdown("## 5. Train, test, save, and verify reloading\nStart with 15 epochs and batch size 32. Early stopping may finish sooner. If GPU memory is exhausted, restart the session, recreate the modules, and change `batch_size` to 16. Training duration depends on available hardware. Keep the test data out of tuning decisions."),
    code('from train import train\nmetrics = train(dataset_path, output_dir="/content/cat-dog-results", epochs=15, batch_size=32)\nprint(f"Your held-out test accuracy: {metrics[\'test_accuracy\']:.2%}")'),
    markdown("## 6. Inspect your results\nExplain whether training and validation diverge, inspect cat/dog errors in the confusion matrix, and record the test accuracy. The model score is not a guarantee of correctness."),
    code('from IPython.display import display, Image\ndisplay(Image("/content/cat-dog-results/training-output/training-curves.png"))\ndisplay(Image("/content/cat-dog-results/training-output/confusion-matrix.png"))'),
    markdown("## 7. Download your model and evidence\nKeep this ZIP. Extract its `model/` contents into the local Flask project's `model/` folder. Upload `cat_dog.keras` itself to D2L as the trained-model deliverable. Save this notebook with its training outputs for your GitHub repository. Colab runtime storage is temporary."),
    code('from google.colab import files\nfiles.download("/content/cat-dog-results/trained-artifacts.zip")'),
]
notebook = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"name": "train_colab.ipynb"},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
            "nbformat": 4, "nbformat_minor": 5}
for index, cell in enumerate(cells):
    cell["id"] = f"cat-dog-{index:02d}"
(root / "train_colab.ipynb").write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
print("Generated train_colab.ipynb")
