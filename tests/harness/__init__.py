"""Test harness: the real pipeline with fakes only at the edges (OCR, LLM).

`pipeline_harness.PipelineHarness` is the entry point. `fakes/` and `builders/` hold
the legacy fakes still used by tests/services/test_batch_service.py.
"""

from .builders import HarnessBuilder

__all__ = ["HarnessBuilder"]
