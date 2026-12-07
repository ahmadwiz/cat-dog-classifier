"""Exercise the full pipeline on temporary SYNTHETIC images, never a submission model."""

import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image
from train import train


if __name__ == "__main__":
    print("SYNTHETIC PIPELINE CHECK ONLY. Accuracy here has no assignment meaning.")
    with tempfile.TemporaryDirectory(prefix="cat-dog-pipeline-check-") as directory:
        root = Path(directory)
        rng = np.random.default_rng(42)
        for split in ("train", "test"):
            for name in ("cats", "dogs"):
                folder = root / "data" / split / name
                folder.mkdir(parents=True)
                for number in range(3 if split == "train" else 1):
                    pixels = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
                    Image.fromarray(pixels).save(folder / f"{number}.png")
        metrics = train(root / "data", root / "results", epochs=1, batch_size=2)
        assert (root / "results/model/cat_dog.keras").is_file()
        assert (root / "results/model/cat_dog.keras").stat().st_size < 65 * 1024**2, "Export unexpectedly includes optimizer state."
        assert (root / "results/trained-artifacts.zip").is_file()
        assert metrics["epochs_run"] == 1
        print("Full training, evaluation, serialization, reload, and artifact packaging passed.")
