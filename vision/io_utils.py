"""JSON and image file helpers shared by the vision tools and the panel."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    """Write UTF-8 JSON; NaN/inf are rejected (allow_nan=False) so every output is strict JSON."""
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def read_image(path):
    """Read an image as BGR uint8 with the EXIF orientation applied. HEIC/HEIF needs the optional pillow-heif."""
    if Path(path).suffix.lower() in (".heic", ".heif"):
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
        except ImportError as exc:
            raise ValueError("HEIC input needs the pillow-heif package; or export the image as JPEG/PNG.") from exc
    with Image.open(path) as im:
        return cv2.cvtColor(np.array(ImageOps.exif_transpose(im).convert("RGB")), cv2.COLOR_RGB2BGR)


def save_image(path, im):
    """Save a BGR (or single-channel) image; the format follows the file extension."""
    Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if im.ndim == 3 else im).save(path)
