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

# No global OCR patch: OCRService's routing is tested for real (engines stubbed per test in
# tests/services/ocr/test_ocr_routing.py); pipeline tests use the harness's ScriptedOCR.


import pytest


@pytest.fixture(autouse=True)
def _dispose_cached_db_engines():
    """Tests create many temp SQLite files; drop cached engines after each one."""
    yield
    from infrastructure.database.session import close_all_sessions
    close_all_sessions()
