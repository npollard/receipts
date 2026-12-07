import os
import time
from unittest import mock

# Tests never talk to OpenAI. A fake key lets clients be constructed; the unroutable base
# URL makes any accidental real request fail at once. Set before anything calls
# load_dotenv(), which does not override variables that are already set.
os.environ['OPENAI_API_KEY'] = 'sk-test-not-a-real-key'
os.environ['OPENAI_BASE_URL'] = 'http://127.0.0.1:9/v1'

# Disable EasyOCR model downloads in test environment
# Must be set BEFORE any easyocr imports
os.environ['EASYOCR_MODULE_PATH'] = '/dev/null/easyocr_models'

# Mock EasyOCR Reader to prevent any model downloads or initialization
# This is a safety net in case something imports easyocr directly
_mock_easyocr_patcher = None

def _mock_easyocr_reader(*args, **kwargs):
    """Mock EasyOCR Reader that returns a no-op object"""
    class MockReader:
        def readtext(self, img, **kwargs):
            return []
        def detect(self, img, **kwargs):
            return [], []
        def recognize(self, img, **kwargs):
            return []
    return MockReader()

try:
    import easyocr
    _mock_easyocr_patcher = mock.patch('easyocr.Reader', _mock_easyocr_reader)
    _mock_easyocr_patcher.start()
except ImportError:
    pass  # easyocr not installed, nothing to mock

# Global OCR mocking - prevents any real OCR execution in tests
def _create_mock_ocr_response():
    """Create a mock OCR response with observability"""
    from services.ocr_service import OCRObservability

    start_time = time.time()
    end_time = start_time + 0.1  # Fake 100ms duration

    obs = OCRObservability(
        method='mock',
        start_time=start_time,
        end_time=end_time,
        quality_score=0.85,
        text_length=150,
        confidence_threshold=0.5,
    )
    return "FAKE OCR TEXT FOR TESTING - Sample receipt content", obs


# Monkeypatch OCRService before any tests run
# This prevents EasyOCR from ever being initialized
from services.ocr_service import OCRService
OCRService.extract_text = lambda self, image_path, use_vision_fallback=False: "FAKE OCR TEXT FOR TESTING - Sample receipt content"
OCRService.extract_text_with_observability = lambda self, image_path, use_vision_fallback=False: _create_mock_ocr_response()


import pytest


@pytest.fixture(autouse=True)
def _dispose_cached_db_engines():
    """Tests create many temp SQLite files; drop cached engines after each one."""
    yield
    from infrastructure.database.session import close_all_sessions
    close_all_sessions()
