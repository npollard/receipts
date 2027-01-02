"""Image ingestion (core.images) on images generated in tmp_path; no real photos."""

import base64
import builtins
import hashlib
import io

import pillow_heif
import pytest
from PIL import Image

import core.images as images
from core.exceptions import ImageProcessingError
from core.hashing import calculate_image_hash
from core.images import find_images, image_data_url, is_supported_image, load_image, to_array, to_jpeg_bytes
from pipeline.processor import validate_and_get_image_files


@pytest.fixture(autouse=True)
def fresh_cache():
    images._decode.cache_clear()
    yield
    images._decode.cache_clear()


def write_heic(path, size=(48, 32), mode="RGB"):
    pillow_heif.from_pillow(Image.new(mode, size, "white")).save(str(path))
    return path


def write_rotated_jpeg(path, size=(40, 20), orientation=6):
    exif = Image.Exif()
    exif[0x0112] = orientation
    Image.new("RGB", size, "white").save(path, format="JPEG", exif=exif.tobytes())
    return path


def test_heic_loads_as_rgb_with_its_size(tmp_path):
    image = load_image(write_heic(tmp_path / "photo.HEIC"))

    assert image.mode == "RGB" and image.size == (48, 32)


def test_heic_with_alpha_becomes_rgb(tmp_path):
    image = load_image(write_heic(tmp_path / "photo.heif", mode="RGBA"))

    assert image.mode == "RGB"


def test_exif_orientation_is_applied(tmp_path):
    path = write_rotated_jpeg(tmp_path / "sideways.jpg")

    assert Image.open(path).size == (40, 20)          # as stored
    assert load_image(path).size == (20, 40)          # upright
    assert to_array(load_image(path)).shape == (40, 20, 3)


def test_supported_files_are_discovered_in_any_case(tmp_path):
    write_heic(tmp_path / "one.HEIC")
    write_heic(tmp_path / "two.heic")
    Image.new("RGB", (4, 4)).save(tmp_path / "three.jpg", format="JPEG")
    Image.new("RGB", (4, 4)).save(tmp_path / "four.JPG", format="JPEG")
    Image.new("RGB", (4, 4)).save(tmp_path / "five.gif", format="GIF")
    (tmp_path / "notes.txt").write_text("not an image")

    expected = ["four.JPG", "one.HEIC", "three.jpg", "two.heic"]
    assert [p.name for p in find_images(tmp_path)] == expected
    assert [p.rsplit("/", 1)[-1] for p in validate_and_get_image_files(str(tmp_path))] == expected
    assert validate_and_get_image_files(str(tmp_path / "one.HEIC")) == [str(tmp_path / "one.HEIC")]
    assert validate_and_get_image_files(str(tmp_path / "five.gif")) == []
    assert is_supported_image("x.HeIf") and not is_supported_image("x.gif") and not is_supported_image("x")


def test_unreadable_unsupported_and_missing_files_raise(tmp_path):
    bad = tmp_path / "broken.jpg"
    bad.write_bytes(b"not an image")
    truncated = tmp_path / "truncated.jpg"
    Image.new("RGB", (64, 64), "white").save(truncated, format="JPEG")
    truncated.write_bytes(truncated.read_bytes()[:100])
    gif = tmp_path / "anim.gif"
    Image.new("RGB", (4, 4)).save(gif, format="GIF")

    with pytest.raises(ImageProcessingError, match="Unreadable image file broken.jpg"):
        load_image(bad)
    with pytest.raises(ImageProcessingError, match="Unreadable image file truncated.jpg"):
        load_image(truncated)
    with pytest.raises(ImageProcessingError, match="Unsupported image type '.gif'"):
        load_image(gif)
    with pytest.raises(ImageProcessingError, match="not found"):
        load_image(tmp_path / "missing.jpg")


def test_missing_pillow_heif_gives_a_clear_error(tmp_path, monkeypatch):
    heic = write_heic(tmp_path / "photo.HEIC")
    jpeg = tmp_path / "plain.jpg"
    Image.new("RGB", (4, 4)).save(jpeg, format="JPEG")
    real_import = builtins.__import__

    def without_pillow_heif(name, *args, **kwargs):
        if name == "pillow_heif" or name.startswith("pillow_heif."):
            raise ImportError("No module named 'pillow_heif'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_pillow_heif)

    with pytest.raises(ImageProcessingError, match="pillow-heif is not installed"):
        load_image(heic)
    assert load_image(jpeg).size == (4, 4)   # other formats don't need it


def test_jpeg_encoding_keeps_the_size(tmp_path):
    heic = write_heic(tmp_path / "photo.HEIC", size=(300, 200))

    data_url = image_data_url(heic)
    sent = Image.open(io.BytesIO(base64.b64decode(data_url.split(",", 1)[1])))

    assert data_url.startswith("data:image/jpeg;base64,")
    assert sent.format == "JPEG" and sent.size == (300, 200)
    assert to_jpeg_bytes(load_image(heic))[:2] == b"\xff\xd8"


def test_an_image_is_decoded_once_and_callers_get_copies(tmp_path):
    path = write_heic(tmp_path / "photo.HEIC")

    first, second = load_image(path), load_image(path)

    assert images._decode.cache_info().misses == 1 and images._decode.cache_info().hits == 1
    assert first is not second
    first.paste((0, 0, 0), (0, 0, 10, 10))
    assert load_image(path).getpixel((0, 0)) == (255, 255, 255)


def test_a_rewritten_file_is_decoded_again(tmp_path):
    path = write_heic(tmp_path / "photo.HEIC", size=(48, 32))
    assert load_image(path).size == (48, 32)

    write_heic(path, size=(64, 40))

    assert load_image(path).size == (64, 40)


def test_duplicate_detection_still_hashes_the_original_bytes(tmp_path):
    path = write_heic(tmp_path / "photo.HEIC")

    assert calculate_image_hash(str(path)) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_easyocr_input_is_the_decoded_upright_image(tmp_path):
    from services.ocr_service import OCRService

    service = OCRService()
    heic = service._preprocess_image(str(write_heic(tmp_path / "photo.HEIC", size=(48, 32))))
    sideways = service._preprocess_image(str(write_rotated_jpeg(tmp_path / "sideways.jpg")))

    assert heic["image_array"].shape == (32, 48, 3)
    assert sideways["image_array"].shape == (40, 20, 3)

    bad = tmp_path / "broken.png"
    bad.write_bytes(b"nope")
    with pytest.raises(ImageProcessingError):
        service._preprocess_image(str(bad))


def test_uploads_are_capped_at_2048_but_easyocr_gets_the_full_size(tmp_path):
    from core.images import fit_for_upload
    from services.ocr_service import OCRService

    large = tmp_path / "large.jpg"
    Image.new("RGB", (4000, 3000), "white").save(large, format="JPEG")
    small = Image.new("RGB", (1000, 800), "white")

    sent = Image.open(io.BytesIO(base64.b64decode(image_data_url(large).split(",", 1)[1])))
    assert sent.size == (2048, 1536)
    assert fit_for_upload(small) is small
    assert fit_for_upload(Image.new("RGB", (2048, 100))).size == (2048, 100)
    assert OCRService()._preprocess_image(str(large))["image_array"].shape == (3000, 4000, 3)


def test_vision_ocr_sends_large_images_as_strips_capped_at_2048(tmp_path):
    from types import SimpleNamespace
    from services.ocr_service import OCRService

    large = tmp_path / "large.png"
    Image.new("RGB", (4000, 3000), "white").save(large, format="PNG")
    service, sent = OCRService(), []

    class LLM:
        def invoke(self, messages):
            sent.extend(part["image_url"]["url"] for part in messages[0].content[1:])
            return SimpleNamespace(content="text")

    service.vision_llm = LLM()
    service._extract_vision_text(str(large))

    sizes = [Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).size for url in sent]
    assert len(sizes) == 3 and all(max(size) <= 2048 for size in sizes)   # wide: 3 full-width strips


# -- strips for Vision OCR ------------------------------------------------------------------------

from core.images import (  # noqa: E402
    STRIP_MIN_RESOLUTION, openai_high_detail_size, retained_resolution, split_into_strips, strip_boxes,
)


def test_openai_scaling_rule():
    assert openai_high_detail_size(3024, 4032) == (768, 1024)     # fit 2048, then shortest side 768
    assert openai_high_detail_size(1000, 800) == (960, 768)
    assert openai_high_detail_size(500, 400) == (500, 400)         # small: unchanged
    assert retained_resolution(3024, 4032) == pytest.approx(768 / 3024)


def test_a_tall_photo_becomes_overlapping_full_width_strips_covering_the_height():
    boxes = strip_boxes(3024, 4032)
    heights = [bottom - top for top, bottom in boxes]

    assert len(boxes) == 4
    assert boxes[0][0] == 0 and boxes[-1][1] == 4032
    assert [top for top, _ in boxes] == sorted(top for top, _ in boxes)
    assert len(set(heights)) == 1
    for (_, bottom), (next_top, _) in zip(boxes, boxes[1:]):
        assert (bottom - next_top) / heights[0] == pytest.approx(0.15, abs=0.01)
    assert all(retained_resolution(3024, h) >= STRIP_MIN_RESOLUTION for h in heights)
    assert 2.4 <= 3024 / heights[0] <= 2.8                          # about 2.5:1


@pytest.mark.parametrize("size", [(1000, 800), (4000, 1000), (1170, 2532), (640, 640)])
def test_small_or_wide_images_are_one_strip(size):
    assert strip_boxes(*size) == [(0, size[1])]


def test_very_long_receipts_get_more_strips_each_keeping_the_resolution():
    boxes = strip_boxes(3024, 12000)

    assert len(boxes) > 4 and boxes[-1][1] == 12000
    assert all(retained_resolution(3024, b - t) >= STRIP_MIN_RESOLUTION for t, b in boxes)


def test_split_into_strips_returns_crops_in_order_top_to_bottom():
    image = Image.new("RGB", (3024, 4032), "white")
    bands = [(0, 0, 0), (60, 60, 60), (120, 120, 120), (180, 180, 180)]
    for i, color in enumerate(bands):                  # 4 horizontal bands, darkest at the top
        image.paste(color, (0, i * 1008, 3024, (i + 1) * 1008))

    strips = split_into_strips(image)

    assert len(strips) == 4 and all(strip.size[0] == 3024 for strip in strips)
    tops = [strip.getpixel((10, 0)) for strip in strips]
    assert tops[0] == bands[0] and tops == sorted(tops)
    assert strips[-1].getpixel((10, strips[-1].size[1] - 1)) == bands[-1]
