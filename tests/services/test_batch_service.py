"""BatchProcessingService over the real pipeline (fake OCR and LLM only)."""

import pytest

from config.runtime_config import ExecutionMode, RuntimeConfig
from pipeline.processor import PipelineStatus
from services import batch_service as batch_module
from services.batch_service import BatchProcessingService
from tests.harness.pipeline_harness import PipelineHarness, receipt_json

OCR_TEXT = "STORE\nMILK 3.49\nBREAD 2.50\nTOTAL 5.99"


def sequential_config(workers=1):
    return RuntimeConfig(mode=ExecutionMode.DEV, max_workers=workers, ocr_threads=1, torch_threads=1,
                         omp_threads=1, mkl_threads=1, openblas_threads=1)


@pytest.fixture
def harness(tmp_path):
    return PipelineHarness(tmp_path)


def batch(harness, **kwargs):
    return BatchProcessingService(sequential_config(), processor=harness.processor, verbose=False, **kwargs)


def test_empty_batch_returns_zero_counts(harness):
    successful, failed, tokens, obs = batch(harness).process_batch([])

    assert (successful, failed, tokens.get_total_tokens()) == (0, 0, 0)
    assert obs.total_images == 0 and obs.results == []


def test_counts_each_outcome_and_sums_tokens(harness):
    good, partial, broken = harness.image(), harness.image(), harness.image()
    duplicate = good
    harness.ocr.then_text(OCR_TEXT).then_text(OCR_TEXT).then_raise(RuntimeError("x"))
    harness.ocr.default = RuntimeError("x")
    harness.llm.then_json(receipt_json(5.99, 3.49, 2.50))
    for _ in range(3):
        harness.llm.then_json(receipt_json(9.99, 3.49, 2.50))

    successful, failed, tokens, obs = batch(harness).process_batch([good, partial, broken, duplicate])

    assert (successful, failed) == (1, 1)
    assert (obs.partial, obs.duplicates, obs.total_images) == (1, 1, 4)
    assert [r.status for r in obs.results] == [
        PipelineStatus.SUCCESS, PipelineStatus.PARTIAL, PipelineStatus.FAILURE, PipelineStatus.DUPLICATED,
    ]
    assert tokens.input_tokens == 400  # 1 call for the good one, 3 for the partial
    assert obs.ocr_breakdown == {"easyocr": 2, "none": 1}
    assert len(harness.saved_receipts()) == 2


def test_one_bad_image_does_not_stop_the_batch(harness):
    missing = str(harness.tmp_path / "missing.jpg")
    good = harness.image()
    harness.ocr.then_text(OCR_TEXT)
    harness.llm.then_json(receipt_json(5.99, 3.49, 2.50))

    successful, failed, _, obs = batch(harness).process_batch([missing, good])

    assert (successful, failed) == (1, 1)
    assert "Image not found" in obs.results[0].error


def test_results_are_printed(harness, capsys):
    image = harness.image("lunch.jpg")
    harness.ocr.then_text(OCR_TEXT)
    for _ in range(3):
        harness.llm.then_json({"total": "n/a", "items": [{"description": "Soup", "price": "??"}]})

    service = BatchProcessingService(sequential_config(), processor=harness.processor, verbose=True)
    _, _, _, obs = service.process_batch([image])
    service.print_batch_summary_clean(obs)

    out = capsys.readouterr().out
    assert "RECEIPT: lunch.jpg" in out
    assert "Soup .... N/A" in out  # non-numeric price from partial data doesn't crash the formatter
    assert "BATCH SUMMARY" in out and "Estimated cost: $" in out


def test_without_injected_processor_one_processor_is_built_per_batch(harness, monkeypatch):
    built = []

    def fake_build(database_url=None, user_id=None):
        built.append((database_url, user_id))
        return harness.processor

    monkeypatch.setattr(batch_module, "build_processor", fake_build)
    images = [harness.image(), harness.image(), harness.image()]
    harness.ocr.then_text(OCR_TEXT).then_text("PEN 1.00\nTOTAL 1.00").then_text("INK 2.00\nTOTAL 2.00")
    harness.llm.then_json(receipt_json(5.99, 3.49, 2.50)).then_json(receipt_json(1.0, 1.0)).then_json(receipt_json(2.0, 2.0))

    service = BatchProcessingService(sequential_config(), database_url="sqlite:///x.db", user_id="u1", verbose=False)
    successful, _, _, _ = service.process_batch(images)

    assert successful == 3
    assert built == [("sqlite:///x.db", "u1")]


def test_worker_initializer_builds_the_processor_once(harness, monkeypatch):
    built = []
    monkeypatch.setattr(batch_module, "build_processor", lambda url, user: built.append(1) or harness.processor)
    monkeypatch.setattr(batch_module, "_worker_processor", None)
    harness.ocr.then_text(OCR_TEXT).then_text("PEN 1.00\nTOTAL 1.00")
    harness.llm.then_json(receipt_json(5.99, 3.49, 2.50)).then_json(receipt_json(1.0, 1.0))

    batch_module._init_worker(1, "sqlite:///x.db", "u1")
    results = [batch_module._process_in_worker(harness.image()) for _ in range(2)]

    assert built == [1]
    assert [r.status for r in results] == [PipelineStatus.SUCCESS, PipelineStatus.SUCCESS]


def test_build_processor_without_user_does_not_persist():
    processor = batch_module.build_processor(None, None)

    assert processor.repository is None
