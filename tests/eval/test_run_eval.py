"""run_eval end to end on a tiny invented dataset, and download_cord with a fake fetch.

The real Processor, ReceiptParser and ValidationService run; OCR and the LLM are the
harness's scripted fakes; there is no database. Nothing touches the network or EasyOCR.
"""

import json
from datetime import datetime, timezone
from decimal import Decimal

import pytest

import eval.run_eval as run_eval
from eval.download_cord import download, image_extension, rows_url
from eval.labels import read_label, write_label
from tests.harness.pipeline_harness import PipelineHarness


def item(name, price):
    return {"name": name, "quantity": Decimal(1), "price": Decimal(price)}


def write_receipt(folder, stem, items, total, has_savings=False):
    (folder / f"{stem}.jpg").write_bytes(f"invented image {stem}".encode())
    write_label(folder / f"{stem}.json", {
        "items": items, "subtotal": None, "order_credit": Decimal(1000) if has_savings else None, "tax": None,
        "total": Decimal(total), "currency": "IDR", "has_savings": has_savings,
    })


def llm_json(total, *items):
    return {"date": "2026-01-15", "total": total,
            "items": [{"description": name, "price": price} for name, price in items]}


@pytest.fixture
def dataset(tmp_path):
    folder = tmp_path / "cord" / "test"
    folder.mkdir(parents=True)
    write_receipt(folder, "test-0000", [item("ICED TEA", 15000), item("FRIED RICE", 25000)], 40000)
    write_receipt(folder, "test-0001", [item("NOODLES", 18000)], 18000, has_savings=True)
    write_receipt(folder, "test-0002", [item("COFFEE", 22000)], 22000)
    (folder / "orphan.json").write_text("{}")   # a label without an image is skipped
    return tmp_path / "cord"


class CrashOn:
    """Wraps a Processor; raises for one image, like an unexpected bug would."""

    def __init__(self, processor, name):
        self.processor, self.name = processor, name

    def process(self, image_path):
        if image_path.endswith(self.name):
            raise RuntimeError("invented crash")
        return self.processor.process(image_path)


def test_run_eval_end_to_end(tmp_path, dataset):
    harness = PipelineHarness(tmp_path, persist=False)
    harness.ocr.then_text("ICED TEA 15.000\nFRIED RICE 25.000\nTOTAL 40.000")
    # OCR itself read the thousands separator as a decimal point: the wrong total is in the
    # text, so it is grounded and the parse validates (a false success grounding can't catch)
    harness.ocr.then_text("NOODLES 18.00\nTOTAL 18.00")
    harness.llm.then_json(llm_json(40000, ("Iced Tea", 15000), ("Fried Rice", 25000)))
    harness.llm.then_json(llm_json(18.0, ("Noodles", 18.0)))
    output = []

    path = run_eval.main(["--data-dir", str(dataset), "--split", "test"],
                         processor=CrashOn(harness.processor, "test-0002.jpg"),
                         results_dir=tmp_path / "results", log=output.append,
                         now=lambda: datetime(2026, 12, 29, 9, 30, tzinfo=timezone.utc))

    assert path == tmp_path / "results" / "20261229T093000Z.json"
    results = json.loads(path.read_text())
    first, second, crashed = (record["metrics"] for record in results["receipts"])
    assert [record["id"] for record in results["receipts"]] == ["test-0000", "test-0001", "test-0002"]

    assert first["outcome"] == "success" and first["total_correct"] and first["price_f1"] == 1.0
    assert first["false_success"] is False
    assert first["parse_input_tokens"] == 100 and first["vision_calls"] == 0
    assert first["ocr_methods"] == ["easyocr"] and first["estimated_cost"] > 0

    assert second["outcome"] == "success" and second["total_x1000"] and second["false_success"]
    assert second["has_savings"] is True

    assert crashed["outcome"] == "failure"
    assert crashed["error"] == "RuntimeError: invented crash"

    overall = results["aggregate"]["overall"]
    assert overall["receipts"] == 3 and overall["outcomes"] == {"success": 2, "failure": 1}
    assert overall["false_success_rate"] == pytest.approx(1 / 3)
    assert results["aggregate"]["with_savings"]["receipts"] == 1
    assert results["meta"]["split"] == "test" and results["meta"]["receipts"] == 3
    assert results["receipts"][0]["label"]["total"] == "40000"

    text = "\n".join(output)
    assert "Evaluating 3 receipts" in text and "Rough cost: about $0.0009" in text
    assert "overall" in text and "with savings" in text and "without savings" in text
    assert harness.ocr.vision_calls == []


def test_limit_and_missing_data(tmp_path, dataset):
    assert [label.stem for _, label in run_eval.find_receipts(dataset, "test", 2)] == ["test-0000", "test-0001"]
    output = []
    assert run_eval.main(["--data-dir", str(tmp_path / "nowhere")], processor=object(),
                         results_dir=tmp_path / "results", log=output.append) is None
    assert "python -m eval.download_cord" in output[0]
    assert not (tmp_path / "results").exists()


def test_cost_estimate_uses_the_parse_price_and_the_vision_tile_math():
    typical, worst = run_eval.estimate_cost(20)

    assert typical == pytest.approx(20 * 0.0003)
    assert worst == pytest.approx(20 * (3 * 0.0003 + run_eval.VISION_COST))


# -- download_cord ------------------------------------------------------------------------------

def fake_rows(start, count, total_rows):
    rows = []
    for index in range(start, min(start + count, total_rows)):
        ground_truth = {"gt_parse": {"menu": {"nm": f"ITEM {index}", "cnt": "1", "price": "10.000"},
                                     "total": {"total_price": "10.000"}},
                        "meta": {"image_id": index}}
        rows.append({"row_idx": index, "row": {
            "image": {"src": f"https://example.invalid/{index}/image.jpg?Expires=1"},
            "ground_truth": json.dumps(ground_truth)}})
    return {"rows": rows, "num_rows_total": total_rows}


def test_download_writes_images_and_labels_without_the_network(tmp_path):
    calls = []

    def fetch(url):
        calls.append(url)
        if url.startswith("https://datasets-server.huggingface.co/rows"):
            query = dict(part.split("=") for part in url.split("?")[1].split("&"))
            return json.dumps(fake_rows(int(query["offset"]), int(query["length"]), total_rows=3)).encode()
        return b"invented image bytes"

    written = download("test", limit=5, out_dir=tmp_path, fetch=fetch, log=lambda *_: None)

    assert [path.name for path in written] == ["test-0000.json", "test-0001.json", "test-0002.json"]
    assert (tmp_path / "test" / "test-0001.jpg").read_bytes() == b"invented image bytes"
    label = read_label(tmp_path / "test" / "test-0001.json")
    assert label["items"][0]["price"] == Decimal(10000) and label["total"] == Decimal(10000)
    assert label["image"] == "test-0001.jpg" and label["source"]["row"] == 1
    assert "CC BY 4.0" in (tmp_path / "ATTRIBUTION.txt").read_text()
    assert calls[0] == rows_url("test", 0, 5)


def test_download_pages_through_the_rows_api(tmp_path):
    offsets = []

    def fetch(url):
        if "rows?" in url:
            query = dict(part.split("=") for part in url.split("?")[1].split("&"))
            offsets.append((int(query["offset"]), int(query["length"])))
            return json.dumps(fake_rows(int(query["offset"]), int(query["length"]), total_rows=1000)).encode()
        return b"x"

    written = download("validation", limit=150, out_dir=tmp_path, fetch=fetch, log=lambda *_: None)

    assert offsets == [(0, 100), (100, 50)]
    assert len(written) == 150 and written[-1].name == "validation-0149.json"


def test_image_extension():
    assert image_extension("https://x.invalid/a/image.jpg?Expires=1") == ".jpg"
    assert image_extension("https://x.invalid/a/image.png") == ".png"
    assert image_extension("https://x.invalid/a/image") == ".jpg"


# -- private dataset -----------------------------------------------------------------------------

SECRETS = ("Maple Corner Bakery", "Sourdough", "Oat Latte", "Mystery Muffin", "2026-03-14", "15.50", "6.50", "9.00")


def write_private(folder, stem, verified):
    (folder / "images").mkdir(parents=True, exist_ok=True)
    (folder / "labels").mkdir(parents=True, exist_ok=True)
    (folder / "images" / f"{stem}.jpg").write_bytes(f"invented {stem}".encode())
    (folder / "labels" / f"{stem}.json").write_text(json.dumps({
        "merchant": "Maple Corner Bakery", "date": "2026-03-14",
        "items": [{"name": "Sourdough Loaf", "quantity": "1", "price": "6.50"},
                  {"name": "Oat Latte", "quantity": "1", "price": "9.00"}],
        "subtotal": "15.50", "order_credit": None, "tax": None, "tip": None, "total": "15.50",
        "has_savings": False, "verified": verified}))


def test_run_eval_private_scores_verified_labels_only(tmp_path):
    private = tmp_path / "private"
    write_private(private, "r1", verified=True)
    write_private(private, "r2", verified=False)
    (private / "labels" / "r3.json").write_text('{"verified": true, "items": []}')   # no image: ignored
    harness = PipelineHarness(tmp_path, persist=False)
    harness.ocr.default = "SOURDOUGH LOAF 6.50\nOAT LATTE 9.00\nTOTAL 15.50"
    harness.llm.then_json({"date": "2026-03-14", "total": 15.5,
                           "items": [{"description": "Sourdough Loaf", "price": 6.5},
                                     {"description": "Mystery Muffin", "price": 9.0}]})
    output = []

    path = run_eval.main(["--dataset", "private", "--data-dir", str(private)], processor=harness.processor,
                         results_dir=tmp_path / "results", log=output.append,
                         now=lambda: datetime(2026, 12, 29, 9, 30, tzinfo=timezone.utc))

    results = json.loads(path.read_text())
    assert [record["id"] for record in results["receipts"]] == ["r1"]
    metrics = results["receipts"][0]["metrics"]
    assert metrics["outcome"] == "success" and metrics["total_correct"] and metrics["price_f1"] == 1.0
    assert metrics["date_correct"] is True
    assert metrics["merchant_correct"] is False   # the pipeline doesn't extract a merchant yet
    assert results["meta"]["dataset"] == "private" and results["meta"]["split"] is None
    assert results["aggregate"]["overall"]["labeled"] == {"total": 1, "items": 1, "merchant": 1, "date": 1}

    text = "\n".join(output)
    assert "Skipped 1 unverified label(s)" in text and "Evaluating 1 receipts" in text
    assert "[1/1] r1: success, total ok, price F1 1.00" in text
    assert "merchant ok" in text and "date ok" in text and "lab merch" in text
    for secret in SECRETS:
        assert secret not in text, secret


def test_summary_table_and_lines_hold_no_receipt_contents():
    from eval.metrics import aggregate, score_receipt

    gold = {"items": [{"name": "Sourdough Loaf", "quantity": None, "price": Decimal("6.50")}],
            "total": Decimal("15.50"), "merchant": "Maple Corner Bakery", "date": "2026-03-14",
            "has_savings": False}
    guess = {"outcome": "partial", "total": Decimal("9.00"), "merchant": "Maple Corner",
             "date": "2026-03-14", "items": [{"name": "Oat Latte", "price": Decimal("9.00")}],
             "error": "Total 9.00 does not match sum of items 6.50"}
    row = score_receipt(gold, guess)

    text = run_eval.summary_table(aggregate([row])) + "\n" + run_eval.receipt_line(1, 1, "r1", row)

    for secret in SECRETS + ("Maple Corner",):
        assert secret not in text, secret


def test_private_with_nothing_verified(tmp_path):
    private = tmp_path / "private"
    write_private(private, "r1", verified=False)
    output = []

    assert run_eval.main(["--dataset", "private", "--data-dir", str(private)], processor=object(),
                         results_dir=tmp_path / "results", log=output.append) is None
    assert "Skipped 1 unverified" in output[0] and "No verified receipts" in output[1]


def test_private_mode_mutes_library_logs_only_while_running(tmp_path, monkeypatch):
    import logging

    private = tmp_path / "private"
    write_private(private, "r1", verified=True)
    seen = []

    class Processor:
        def process(self, image_path):
            seen.append(logging.getLogger("domain").isEnabledFor(logging.ERROR))
            raise RuntimeError("invented")

    run_eval.main(["--dataset", "private", "--data-dir", str(private)], processor=Processor(),
                  results_dir=tmp_path / "results", log=lambda *_: None)

    assert seen == [False]
    assert logging.getLogger("domain").isEnabledFor(logging.ERROR)


def test_private_set_finds_heic_photos_in_any_case(tmp_path):
    private = tmp_path / "private"
    write_private(private, "r1", verified=True)
    (private / "images" / "r1.jpg").rename(private / "images" / "r1.HEIC")
    write_private(private, "r2", verified=True)
    (private / "images" / "r2.jpg").rename(private / "images" / "r2.JPG")
    (private / "images" / "r3.gif").write_bytes(b"x")
    (private / "labels" / "r3.json").write_text('{"verified": true, "items": []}')

    pairs, unverified = run_eval.find_private_receipts(private, 10)

    assert [(image.name, label.name) for image, label in pairs] == [("r1.HEIC", "r1.json"), ("r2.JPG", "r2.json")]
    assert unverified == 0


def test_tables_split_by_savings():
    from eval.metrics import aggregate, score_receipt

    rows = [score_receipt({"items": [], "total": Decimal(1), "has_savings": flag}, {"outcome": "failure"})
            for flag in (True, False, False)]
    summary = aggregate(rows)

    text = run_eval.summary_table(summary)
    assert summary["with_savings"]["receipts"] == 1 and summary["without_savings"]["receipts"] == 2
    assert "with savings" in text and "without savings" in text and "discount" not in text


# -- OCR mode ---------------------------------------------------------------------------------------

def test_cost_estimate_per_ocr_mode():
    assert run_eval.estimate_cost(10) == run_eval.estimate_cost(10, "auto")
    vision = run_eval.VISION_COST
    assert run_eval.estimate_cost(10, "auto") == pytest.approx((10 * 0.0003, 10 * (3 * 0.0003 + vision)))
    assert run_eval.estimate_cost(10, "easyocr") == pytest.approx((10 * 0.0003, 10 * 3 * 0.0003))
    assert run_eval.estimate_cost(10, "vision") == pytest.approx((10 * (0.0003 + vision), 10 * (3 * 0.0003 + vision)))


@pytest.mark.parametrize("mode", ["auto", "easyocr", "vision"])
def test_ocr_mode_goes_into_the_header_meta_and_processor(tmp_path, dataset, monkeypatch, mode):
    built = []

    class Processor:
        def process(self, image_path):
            raise RuntimeError("invented")

    def fake_build(database_url=None, user_id=None, ocr_mode="auto"):
        built.append((database_url, user_id, ocr_mode))
        return Processor()

    monkeypatch.setattr("services.batch_service.build_processor", fake_build)
    output = []
    argv = ["--data-dir", str(dataset), "--limit", "1"] + ([] if mode == "auto" else ["--ocr", mode])

    path = run_eval.main(argv, results_dir=tmp_path / "results", log=output.append)

    assert built == [(None, None, mode)]
    assert f"Evaluating 1 receipts from {dataset / 'test'} (ocr: {mode})" in output
    assert json.loads(path.read_text())["meta"]["ocr"] == mode
    typical, _ = run_eval.estimate_cost(1, mode)
    assert f"Rough cost: about ${typical:.4f}" in output[1]


def test_unknown_ocr_mode_is_rejected(tmp_path, dataset):
    with pytest.raises(SystemExit):
        run_eval.main(["--data-dir", str(dataset), "--ocr", "tesseract"], processor=object(),
                      results_dir=tmp_path / "results", log=lambda *_: None)


# -- --save-ocr and truncated Vision replies ------------------------------------------------------------

OCR_SECRET = "SOURDOUGH LOAF 6.50\nOAT LATTE 9.00\nTOTAL 15.50"
STAMP = datetime(2027, 1, 2, 8, 15, tzinfo=timezone.utc)


def private_harness(tmp_path):
    private = tmp_path / "private"
    write_private(private, "r1", verified=True)
    write_private(private, "r2", verified=True)
    harness = PipelineHarness(tmp_path, persist=False)
    harness.ocr.default = OCR_SECRET
    for _ in range(2):
        harness.llm.then_json({"date": "2026-03-14", "total": 15.5,
                               "items": [{"description": "Sourdough Loaf", "price": 6.5},
                                         {"description": "Oat Latte", "price": 9.0}]})
    return private, harness


def test_save_ocr_writes_one_file_per_receipt_under_the_run_timestamp(tmp_path):
    private, harness = private_harness(tmp_path)
    output = []

    path = run_eval.main(["--dataset", "private", "--data-dir", str(private), "--save-ocr"],
                         processor=harness.processor, results_dir=tmp_path / "results",
                         log=output.append, now=lambda: STAMP)

    folder = private / "debug" / "ocr" / "20270102T081500Z"
    assert path.name == "20270102T081500Z.json"
    assert sorted(p.name for p in folder.iterdir()) == ["r1.txt", "r2.txt"]
    saved = (folder / "r1.txt").read_text()
    assert saved.startswith("# ocr method: easyocr (attempted: easyocr)\n"
                            f"# text length: {len(OCR_SECRET)}\n"
                            "# vision strips: 0\n"
                            "# vision reply cut off: no\n# ----\n")
    assert OCR_SECRET in saved

    text = "\n".join(output)
    assert f"OCR text: 2 file(s) in {folder}" in text
    for secret in SECRETS + ("SOURDOUGH", "OAT LATTE", "15.50"):
        assert secret not in text, secret


def test_without_save_ocr_nothing_is_written(tmp_path):
    private, harness = private_harness(tmp_path)
    output = []

    run_eval.main(["--dataset", "private", "--data-dir", str(private)], processor=harness.processor,
                  results_dir=tmp_path / "results", log=output.append, now=lambda: STAMP)

    assert not (private / "debug").exists()
    assert not any(line.startswith("OCR text:") for line in output)


def test_save_ocr_for_a_crashed_receipt(tmp_path):
    private, _ = private_harness(tmp_path)

    class Crash:
        def process(self, image_path):
            raise RuntimeError("invented")

    run_eval.main(["--dataset", "private", "--data-dir", str(private), "--save-ocr", "--limit", "1"],
                  processor=Crash(), results_dir=tmp_path / "results", log=lambda *_: None, now=lambda: STAMP)

    saved = (private / "debug" / "ocr" / "20270102T081500Z" / "r1.txt").read_text()
    assert saved.startswith("# ocr method: none (the receipt crashed") and "# text length: 0" in saved


def test_a_truncated_vision_reply_is_counted_in_results_and_the_closing_line(tmp_path):
    private, harness = private_harness(tmp_path)
    harness.ocr.then_text(OCR_SECRET, method="vision", quality=0.8)   # r1: Vision, cut off
    original = harness.ocr._obs
    calls = []

    def obs(*args):
        result = original(*args)
        calls.append(1)
        result.vision_truncated = len(calls) == 1
        return result

    harness.ocr._obs = obs
    output = []

    path = run_eval.main(["--dataset", "private", "--data-dir", str(private), "--save-ocr"],
                         processor=harness.processor, results_dir=tmp_path / "results",
                         log=output.append, now=lambda: STAMP)

    results = json.loads(path.read_text())
    flags = [record["metrics"]["vision_truncated"] for record in results["receipts"]]
    assert flags == [True, False]
    assert [record["prediction"]["vision_truncated"] for record in results["receipts"]] == [True, False]
    assert results["aggregate"]["overall"]["vision_truncated"] == 1
    assert any("Vision calls 1 (1 cut off at max_tokens)" in line for line in output)
    saved = (private / "debug" / "ocr" / "20270102T081500Z" / "r1.txt").read_text()
    assert "# vision reply cut off: yes" in saved


# -- strips: results, header, cost ------------------------------------------------------------

def test_vision_strips_reach_the_results_and_the_save_ocr_header(tmp_path):
    private, harness = private_harness(tmp_path)
    harness.ocr.then_text(OCR_SECRET, method="vision", quality=0.8)
    original = harness.ocr._obs
    calls = []

    def obs(*args):
        result = original(*args)
        calls.append(1)
        result.vision_strips = 4 if len(calls) == 1 else 0
        return result

    harness.ocr._obs = obs

    path = run_eval.main(["--dataset", "private", "--data-dir", str(private), "--save-ocr"],
                         processor=harness.processor, results_dir=tmp_path / "results",
                         log=lambda *_: None, now=lambda: STAMP)

    results = json.loads(path.read_text())
    assert [r["metrics"]["vision_strips"] for r in results["receipts"]] == [4, 0]
    assert [r["prediction"]["vision_strips"] for r in results["receipts"]] == [4, 0]
    assert results["aggregate"]["overall"]["vision_strips"] == 4
    folder = private / "debug" / "ocr" / "20270102T081500Z"
    assert "# vision strips: 4\n" in (folder / "r1.txt").read_text()
    assert "# vision strips: 0\n" in (folder / "r2.txt").read_text()


def test_vision_cost_comes_from_the_tile_math():
    assert run_eval.image_tokens(3024, 4032) == 2833 + 4 * 5667          # 768 x 1024: 2 x 2 tiles
    assert run_eval.image_tokens(3024, 1136) == 2833 + 8 * 5667          # a strip: 2045 x 768: 4 x 2 tiles
    cost, strips = run_eval.vision_call_cost(3024, 4032)
    assert strips == 4 and cost == pytest.approx(4 * (2833 + 8 * 5667) * 0.15 / 1_000_000)
    assert (run_eval.VISION_COST, run_eval.TYPICAL_STRIPS) == (cost, strips)
    small_cost, one = run_eval.vision_call_cost(1000, 800)
    assert one == 1 and small_cost < cost


def test_the_estimate_line_says_vision_cost_grows_with_strips(tmp_path, dataset):
    for mode, expected in (("vision", True), ("auto", True), ("easyocr", False)):
        output = []
        run_eval.main(["--data-dir", str(dataset), "--limit", "1", "--ocr", mode],
                      processor=type("P", (), {"process": lambda self, p: (_ for _ in ()).throw(RuntimeError())})(),
                      results_dir=tmp_path / mode, log=output.append)
        note = [line for line in output if line.startswith("Vision cost grows with the strip count")]
        assert bool(note) is expected, mode
        if note:
            assert "3024 x 4032 photo sent as 4 strips" in note[0]


# -- grounded totals ----------------------------------------------------------------------------

def test_total_grounded_reaches_the_results_the_aggregate_and_the_closing_line(tmp_path):
    private = tmp_path / "private"
    write_private(private, "r1", verified=True)
    write_private(private, "r2", verified=True)
    harness = PipelineHarness(tmp_path, persist=False)
    harness.ocr.default = OCR_SECRET                           # prints TOTAL 15.50
    harness.llm.then_json({"date": "2026-03-14", "total": 15.5,
                           "items": [{"description": "Sourdough Loaf", "price": 6.5},
                                     {"description": "Oat Latte", "price": 9.0}]})
    for _ in range(3):                                         # r2: every attempt has an unprinted total
        harness.llm.then_json({"date": "2026-03-14", "total": 15.0,
                               "items": [{"description": "Sourdough Loaf", "price": 6.0},
                                         {"description": "Oat Latte", "price": 9.0}]})
    output = []

    path = run_eval.main(["--dataset", "private", "--data-dir", str(private)],
                         processor=harness.processor, results_dir=tmp_path / "results",
                         log=output.append, now=lambda: STAMP)

    results = json.loads(path.read_text())
    r1, r2 = results["receipts"]
    assert r1["prediction"]["total_grounded"] is True and r1["metrics"]["total_grounded"] is True
    assert r1["metrics"]["outcome"] == "success"
    assert r2["prediction"]["total_grounded"] is False and r2["metrics"]["total_grounded"] is False
    assert r2["metrics"]["outcome"] == "partial" and r2["metrics"]["false_success"] is False
    assert results["aggregate"]["overall"]["ungrounded_totals"] == 1
    assert any("totals not in OCR text 1" in line for line in output)


def test_total_grounded_is_none_without_a_total():
    from eval.metrics import score_receipt

    label = {"total": "15.50", "items": [], "currency": "USD"}
    row = score_receipt(label, {"outcome": "failure", "total": None, "items": []})
    assert row["total_grounded"] is None
    row = score_receipt(label, {"outcome": "success", "total": "15.50", "items": [], "total_grounded": True})
    assert row["total_grounded"] is True
