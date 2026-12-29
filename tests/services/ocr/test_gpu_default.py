"""GPU defaults to on when torch can use MPS or CUDA; OCR_USE_GPU overrides it.

Detection is tested with a stand-in torch module, so results don't depend on the machine.
"""

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from config.ocr_config import OCRConfig, gpu_available


def fake_torch(mps=False, cuda=False):
    return SimpleNamespace(
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
        cuda=SimpleNamespace(is_available=lambda: cuda),
    )


@pytest.mark.parametrize("mps, cuda, expected", [
    (True, False, True),
    (False, True, True),
    (False, False, False),
])
def test_gpu_available_follows_torch(monkeypatch, mps, cuda, expected):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(mps=mps, cuda=cuda))
    assert gpu_available() is expected


def test_gpu_unavailable_without_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # makes `import torch` raise ImportError
    assert gpu_available() is False


@pytest.mark.parametrize("mps, expected", [(True, True), (False, False)])
def test_default_config_uses_gpu_when_available(monkeypatch, mps, expected):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(mps=mps))
    monkeypatch.delenv("OCR_USE_GPU", raising=False)

    assert OCRConfig().use_gpu is expected
    assert OCRConfig.from_environment().use_gpu is expected
    assert OCRConfig.from_dict({}).use_gpu is expected


@pytest.mark.parametrize("value, mps, expected", [
    ("false", True, False),
    ("true", False, True),
    ("0", True, False),
    ("1", False, True),
])
def test_ocr_use_gpu_overrides_detection(monkeypatch, value, mps, expected):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(mps=mps))
    monkeypatch.setenv("OCR_USE_GPU", value)

    assert OCRConfig.from_environment().use_gpu is expected


def test_explicit_use_gpu_argument_wins(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(mps=True))
    assert OCRConfig(use_gpu=False).use_gpu is False
    assert OCRConfig().override(use_gpu=False).use_gpu is False


def _env_after_importing_ocr_service(**env):
    base = {k: v for k, v in os.environ.items() if k != "PYTORCH_ENABLE_MPS_FALLBACK"}
    code = ("import sys, os; import services.ocr_service; "
            "print(os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK'))")
    out = subprocess.run([sys.executable, "-c", code], env={**base, **env},
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    return out.stdout.split()[-1]


def test_mps_fallback_is_enabled_before_torch_loads():
    assert _env_after_importing_ocr_service() == "1"


def test_mps_fallback_setting_is_respected():
    assert _env_after_importing_ocr_service(PYTORCH_ENABLE_MPS_FALLBACK="0") == "0"
