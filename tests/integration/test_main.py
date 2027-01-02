"""main() end to end: real batch service, pipeline and SQLite; scripted OCR and LLM."""

import pytest

import main as main_module
from config.runtime_config import ExecutionMode, RuntimeConfig
from infrastructure.database import ReceiptRepository, UserRepository
from services import batch_service as batch_module
from tests.harness.pipeline_harness import ScriptedLLM, ScriptedOCR, receipt_json

OCR_TEXT = "STORE\nMILK 3.49\nBREAD 2.50\nTOTAL 5.99"
CONFIG = RuntimeConfig(mode=ExecutionMode.DEV, max_workers=1, ocr_threads=1, torch_threads=1,
                       omp_threads=1, mkl_threads=1, openblas_threads=1)


@pytest.fixture
def env(tmp_path, monkeypatch):
    """imgs dir with two receipts; build_processor uses scripted OCR/LLM but the real rest."""
    from domain.parsing.receipt_parser import ReceiptParser
    from domain.validation.validation_service import ValidationService
    from pipeline.processor import Processor

    imgs = tmp_path / "imgs"
    imgs.mkdir()
    (imgs / "a.jpg").write_bytes(b"a")
    (imgs / "b.jpg").write_bytes(b"b")

    ocr, llm = ScriptedOCR(default=OCR_TEXT), ScriptedLLM()
    ocr.then_text(OCR_TEXT).then_text("STORE\nTEA 4.00\nJAM 3.00\nTOTAL 7.00")   # each prints its total
    llm.then_json(receipt_json(5.99, 3.49, 2.50)).then_json(receipt_json(7.0, 4.0, 3.0))

    def build(database_url=None, user_id=None):
        repository = ReceiptRepository(user_id, database_url) if user_id else None
        return Processor(ocr, ReceiptParser(llm=llm, ocr_service=ocr), ValidationService(), repository)

    monkeypatch.setattr(batch_module, "build_processor", build)
    return {"imgs": str(imgs), "url": f"sqlite:///{tmp_path / 'receipts.db'}", "llm": llm}


def run(env, *args):
    return main_module.main(["--imgs-dir", env["imgs"], *args], database_url=env["url"], runtime_config=CONFIG)


def test_main_saves_receipts_for_the_given_user(env, capsys):
    assert run(env, "--user-email", "pat@example.com") == 0

    user = UserRepository(env["url"]).get_user_by_email("pat@example.com")
    totals = ReceiptRepository(user.id, env["url"]).get_usage_totals()
    assert totals["by_outcome"] == {"success": 2}
    assert totals["input_tokens"] == 200
    out = capsys.readouterr().out
    assert "SAVED USAGE (all runs)" in out and "Runs: 2 (success: 2)" in out
    assert "Parse tokens: 200 input / 40 output" in out
    assert "Vision tokens: 0 input / 0 output" in out


def test_second_run_skips_duplicates_without_llm_calls(env, capsys):
    run(env)
    calls_after_first_run = len(env["llm"].prompts)

    assert run(env) == 0

    assert len(env["llm"].prompts) == calls_after_first_run
    assert "Duplicates (skipped): 2" in capsys.readouterr().out


def test_no_db_processes_without_saving(env, tmp_path):
    assert run(env, "--no-db") == 0

    assert not (tmp_path / "receipts.db").exists()


def test_usage_summary_only_reads_saved_totals(env, capsys):
    run(env, "--user-email", "pat@example.com")
    capsys.readouterr()

    assert run(env, "--usage-summary-only", "--user-email", "pat@example.com") == 0

    out = capsys.readouterr().out
    assert "Runs: 2" in out and "Total tokens: 240" in out
    assert len(env["llm"].prompts) == 2  # nothing reprocessed


def test_usage_summary_only_with_no_db_is_an_error(env):
    assert run(env, "--usage-summary-only", "--no-db") == 2
