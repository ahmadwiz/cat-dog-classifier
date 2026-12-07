"""Package only deployable files, excluding data, notebooks, secrets and the venv."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

root = Path(__file__).resolve().parents[1]


def package(allow_missing_model=False):
    files = [root / name for name in ("app.py", "images.py", "requirements.txt", ".deployment")]
    for directory in ("templates", "static"):
        files.extend(path for path in (root / directory).rglob("*") if path.is_file())
    artifact = root / "model/cat_dog.keras"
    metadata = root / "model/metadata.json"
    if artifact.is_file() and metadata.is_file():
        details = json.loads(metadata.read_text(encoding="utf-8"))
        if details.get("model_sha256") != hashlib.sha256(artifact.read_bytes()).hexdigest():
            raise ValueError("Model and metadata do not match. Copy both from the same training run.")
        files.extend([artifact, metadata])
    elif allow_missing_model:
        print("WARNING: packaging a setup check without a model. Prediction will return 503.")
    else:
        raise FileNotFoundError("Train first and install model/cat_dog.keras and model/metadata.json.")
    destination = root / "azure-app.zip"
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(root).as_posix())
    print(f"Created {destination} ({destination.stat().st_size / 1024**2:.1f} MB)")
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-missing-model", action="store_true", help="Early Azure setup check only")
    package(parser.parse_args().allow_missing_model)
