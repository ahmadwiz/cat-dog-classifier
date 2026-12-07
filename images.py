"""Identical image decoding and resizing for training and inference."""

from io import BytesIO
import warnings

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

IMAGE_SIZE = (256, 256)  # height, width
MAX_PIXELS = 20_000_000
MAX_SIDE = 10_000
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


class InvalidImage(ValueError):
    pass


def decode_image(data, size=IMAGE_SIZE):
    """Return raw RGB float32 pixels in [0,255]; model owns normalization."""
    if not data:
        raise InvalidImage("The image is empty.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as image:
                if image.format not in ALLOWED_FORMATS:
                    raise InvalidImage("Upload a JPEG, PNG, or WebP image.")
                width, height = image.size
                if width * height > MAX_PIXELS or max(width, height) > MAX_SIDE:
                    raise InvalidImage("Image exceeds 20 megapixels or 10,000 pixels per side.")
                if getattr(image, "n_frames", 1) != 1:
                    raise InvalidImage("Animated and multi-frame images are not supported.")
                image.verify()
            with Image.open(BytesIO(data)) as image:
                image.load()  # reject truncation before running TensorFlow
                image = ImageOps.exif_transpose(image).convert("RGB")
                image = image.resize((size[1], size[0]), Image.Resampling.BILINEAR)
                return np.asarray(image, dtype=np.float32)
    except InvalidImage:
        raise
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError,
            Image.DecompressionBombWarning, Image.DecompressionBombError) as exc:
        raise InvalidImage("This file is not a valid, complete supported image.") from exc
