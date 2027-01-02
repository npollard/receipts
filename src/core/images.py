"""Image ingestion: which files are receipt images, and decoding them once for OCR and models.

Every consumer (EasyOCR, the Vision OCR call, eval/draft_labels.py) goes through
`load_image`, so all of them see the same pixels:

- HEIC/HEIF (iPhone photos) open through pillow-heif's Pillow plugin.
- EXIF orientation is applied (`ImageOps.exif_transpose`), so a photo taken sideways is
  read upright. Pillow does not do this by itself.
- The result is RGB (alpha, palette and grayscale images are converted).

Model calls get the decoded image re-encoded as JPEG (quality 90), so a HEIC or PNG goes
out as `image/jpeg`, scaled down so its long side is at most 2048 px (OpenAI scales to that
anyway; it keeps 24-48 MP phone photos from making huge uploads). EasyOCR gets the full-size
image. Duplicate detection does not use any of this: it
hashes the original file's bytes (core.hashing.calculate_image_hash).

PIL and numpy are imported inside the functions, so discovering files never loads them.
"""

import base64
import io
import math
from functools import lru_cache
from pathlib import Path
from typing import List, Tuple, Union

from core.exceptions import ImageProcessingError

SUPPORTED_IMAGE_SUFFIXES: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif")
HEIF_SUFFIXES = (".heic", ".heif")
JPEG_QUALITY = 90
MAX_UPLOAD_SIDE = 2048  # long side of images sent to OpenAI

PathLike = Union[str, Path]


def is_supported_image(path: PathLike) -> bool:
    """True for a supported image suffix, in any case (iPhone exports `.HEIC`)."""
    return Path(path).suffix.lower() in SUPPORTED_IMAGE_SUFFIXES


def find_images(directory: PathLike, recursive: bool = False) -> List[Path]:
    """Supported image files in `directory` (and below, if recursive), sorted by path."""
    folder = Path(directory)
    if not folder.is_dir():
        return []
    candidates = folder.rglob("*") if recursive else folder.iterdir()
    return sorted(path for path in candidates if path.is_file() and is_supported_image(path))


def _register_heif_opener() -> bool:
    """Register pillow-heif with Pillow; False if pillow-heif is not installed."""
    try:
        from pillow_heif import register_heif_opener
    except ImportError:
        return False
    register_heif_opener()
    return True


def load_image(path: PathLike):
    """Decode an image file into an upright RGB PIL image.

    Raises ImageProcessingError for a missing, unsupported or unreadable file. The
    last image decoded is cached (keyed by path, size and modification time), so the
    EasyOCR and Vision steps for one receipt decode it once; callers get a copy.
    """
    file = Path(path)
    if not file.is_file():
        raise ImageProcessingError(f"Image file not found: {file}")
    if not is_supported_image(file):
        raise ImageProcessingError(
            f"Unsupported image type '{file.suffix or '(none)'}' for {file.name}; "
            f"supported: {', '.join(SUPPORTED_IMAGE_SUFFIXES)}")
    stat = file.stat()
    return _decode(str(file.resolve()), stat.st_size, stat.st_mtime_ns).copy()


@lru_cache(maxsize=1)
def _decode(path: str, size: int, mtime_ns: int):
    from PIL import Image, ImageOps, UnidentifiedImageError

    name = Path(path).name
    heif_available = _register_heif_opener()
    if Path(path).suffix.lower() in HEIF_SUFFIXES and not heif_available:
        raise ImageProcessingError(
            f"Cannot read {name}: pillow-heif is not installed (needed for HEIC/HEIF images)")
    try:
        with Image.open(path) as image:
            image.load()
            upright = ImageOps.exif_transpose(image)
            return upright.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as e:
        raise ImageProcessingError(f"Unreadable image file {name}: {e}") from e


def to_array(image):
    """HxWx3 uint8 numpy array (what EasyOCR takes)."""
    import numpy as np
    return np.array(image.convert("RGB"))


# -- strips for Vision OCR -------------------------------------------------------------------------
#
# OpenAI's "high" detail scales an image to fit 2048 x 2048, then (if larger) so its shortest side
# is 768 px. A whole receipt photo (3024 x 4032) arrives at about 1/4 of its resolution, too small
# for item text. Full-width horizontal strips keep most of it: the image is cut top to bottom into
# strips short enough that each keeps STRIP_MIN_RESOLUTION after that scaling, each overlapping
# the next by STRIP_OVERLAP of a strip's height.

OPENAI_FIT_SIDE = 2048
OPENAI_SHORT_SIDE = 768
STRIP_MIN_RESOLUTION = 0.6  # share of the original resolution each strip should keep
STRIP_OVERLAP = 0.15        # of a strip's height


def openai_high_detail_size(width: int, height: int) -> Tuple[int, int]:
    """The size OpenAI scales an image to at detail "high" (fit 2048 x 2048, shortest side 768)."""
    fit = min(1.0, OPENAI_FIT_SIDE / max(width, height))
    w, h = width * fit, height * fit
    short = min(1.0, OPENAI_SHORT_SIDE / min(w, h))
    return max(1, round(w * short)), max(1, round(h * short))


def retained_resolution(width: int, height: int) -> float:
    """Linear share of the image's resolution left after OpenAI's high-detail scaling (<= 1)."""
    fit = min(1.0, OPENAI_FIT_SIDE / max(width, height))
    return fit * min(1.0, OPENAI_SHORT_SIDE / (min(width, height) * fit))


def strip_boxes(width: int, height: int, min_resolution: float = STRIP_MIN_RESOLUTION,
                overlap: float = STRIP_OVERLAP) -> List[Tuple[int, int]]:
    """(top, bottom) rows of full-width strips, top to bottom, covering the whole height.

    The strip height is the largest that keeps `min_resolution` after OpenAI's scaling (for a
    very wide image, where even a thin strip can't, the best that full width allows), so a
    3024 x 4032 photo gives 4 strips of about 2.7:1. An image that keeps it whole is one strip.
    Strips are equal in height and overlap by `overlap` of it.
    """
    goal = min(min_resolution, retained_resolution(width, 1))
    if retained_resolution(width, height) >= goal - 1e-9:
        return [(0, height)]
    low, high = 1, height          # largest strip height that keeps the goal (monotone in height)
    while low < high:
        mid = (low + high + 1) // 2
        if retained_resolution(width, mid) >= goal - 1e-9:
            low = mid
        else:
            high = mid - 1
    max_strip = low
    count = math.ceil((height / max_strip - overlap) / (1 - overlap))
    strip = min(max_strip, math.ceil(height / (count - overlap * (count - 1))))
    step = (height - strip) / (count - 1)
    boxes = []
    for i in range(count):
        top = round(i * step)
        boxes.append((top, min(height, top + strip)))
    boxes[-1] = (height - strip, height)
    return boxes


def split_into_strips(image, min_resolution: float = STRIP_MIN_RESOLUTION,
                      overlap: float = STRIP_OVERLAP) -> List:
    """The image as full-width horizontal strips (PIL images), top to bottom; see strip_boxes."""
    width, height = image.size
    return [image.crop((0, top, width, bottom))
            for top, bottom in strip_boxes(width, height, min_resolution, overlap)]


def fit_for_upload(image, max_side: int = MAX_UPLOAD_SIDE):
    """The image scaled down (aspect kept) so its long side is at most max_side; smaller ones as is."""
    from PIL import Image

    width, height = image.size
    if max(width, height) <= max_side:
        return image
    scale = max_side / max(width, height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)


def to_jpeg_bytes(image, quality: int = JPEG_QUALITY) -> bytes:
    """The image as JPEG bytes, at its original size."""
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def to_data_url(image, quality: int = JPEG_QUALITY, max_side: int = MAX_UPLOAD_SIDE) -> str:
    """`data:image/jpeg;base64,...` for an OpenAI image_url, long side at most max_side."""
    jpeg = to_jpeg_bytes(fit_for_upload(image, max_side), quality)
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")


def image_data_url(path: PathLike, quality: int = JPEG_QUALITY, max_side: int = MAX_UPLOAD_SIDE) -> str:
    """Decode an image file (see load_image) and return it as a JPEG data URL for upload."""
    return to_data_url(load_image(path), quality, max_side)
