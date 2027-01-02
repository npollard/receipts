"""eval.compare on invented results files in tmp_path."""

import json
from decimal import Decimal as D

import pytest

from eval.compare import compare, main, marker
from eval.metrics import score_receipt

SECRETS = ("Maple Corner Bakery", "Sourdough Loaf", "Oat Latte", "2026-03-14", "15.50", "6.50", "9.00")


def label():
    return {"items": [{"name": "Sourdough Loaf", "quantity": None, "price": D("6.50")},
                      {"name": "Oat Latte", "quantity": None, "price": D("9.00")}],
            "total": D("15.50"), "merchant": "Maple Corner Bakery", "date": "2026-03-14", "has_savings": False}


def prediction(outcome, total, prices, cost=0.0003, seconds=4.0, date="2026-03-14"):
    names = ["Sourdough Loaf", "Oat Latte", "Mystery Muffin"]
    return {"outcome": outcome, "total": None if total is None else D(total), "date": date,
            "items": [{"name": names[i], "price": D(p)} for i, p in enumerate(prices)],
            "estimated_cost": cost, "seconds": seconds}


def record(receipt_id, pred):
    gold = label()
    return {"id": receipt_id, "image": f"{receipt_id}.HEIC",
            "label": {**gold, "total": "15.50", "items": [{"name": i["name"], "price": str(i["price"])}
                                                          for i in gold["items"]]},
            "prediction": {**pred, "total": str(pred["total"]), "items": [
                {"name": i["name"], "price": str(i["price"])} for i in pred["items"]]},
            "metrics": score_receipt(gold, pred)}


def write(path, records, ocr="auto", started="2027-01-01T10:00:00+00:00"):
    meta = {"dataset": "private", "split": None, "receipts": len(records), "started_at": started}
    if ocr is not None:
        meta["ocr"] = ocr
    path.write_text(json.dumps({"meta": meta, "aggregate": {}, "receipts": records}))
    return path


@pytest.fixture
def runs(tmp_path):
    a = write(tmp_path / "a.json", [
        record("r1", prediction("partial", "15.50", ["6.50"])),                        # total ok, F1 0.67
        record("r2", prediction("failure", None, [], cost=0.0002, seconds=3.0)),       # nothing
        record("r3", prediction("success", "15.50", ["6.50", "9.00"])),                # perfect
        record("r4", prediction("success", "15.50", ["6.50", "9.00"])),                # perfect
        record("only_a", prediction("success", "15.50", ["6.50", "9.00"])),
    ])
    b = write(tmp_path / "b.json", [
        record("r1", prediction("success", "15.50", ["6.50", "9.00"], cost=0.0041, seconds=6.0)),   # better
        record("r2", prediction("partial", "15.50", ["6.50", "9.00", "1.00"], cost=0.0041)),        # better
        record("r3", prediction("success", "9.99", ["6.50", "3.49"], cost=0.0041)),                 # worse
        record("r4", prediction("success", "15.50", ["6.50", "9.00"], cost=0.0041)),                # unchanged
        record("only_b", prediction("failure", None, [])),
    ], ocr="vision", started="2027-01-01T11:00:00+00:00")
    return a, b


def run(a, b):
    output = []
    counts = compare(a, b, log=output.append)
    return counts, output


def test_receipts_are_matched_by_id_with_markers(runs):
    counts, output = run(*runs)

    assert counts == (4, 1, 1)
    lines = {line.split("  ")[0]: line for line in output if line.startswith("r")}
    assert lines["r1"] == "r1  partial → success  total ok → ok  F1 0.67 → 1.00  [better]"
    assert lines["r2"] == "r2  failure → partial  total wrong → ok  F1 0.00 → 0.80  [better]"
    assert lines["r3"] == "r3  success → success  total ok → wrong  F1 1.00 → 0.50  [worse]"
    assert lines["r4"] == "r4  success → success  total ok → ok  F1 1.00 → 1.00"
    assert "4 receipts in both: 2 better, 1 worse, 0 mixed, 1 unchanged" in "\n".join(output)


def test_only_in_one_file_and_meta(runs):
    _, output = run(*runs)
    text = "\n".join(output)

    assert "Only in A (1): only_a" in text and "Only in B (1): only_b" in text
    assert output[0] == "A: a.json  dataset private, ocr auto, started 2027-01-01T10:00:00+00:00, 5 receipts"
    assert output[1] == "B: b.json  dataset private, ocr vision, started 2027-01-01T11:00:00+00:00, 5 receipts"


def test_summary_is_over_the_shared_receipts_with_deltas(runs):
    _, output = run(*runs)

    assert "Summary over the 4 receipts in both:" in output
    rows = {line[:16].strip(): line[16:].split() for line in output[output.index("Summary over the 4 receipts in both:") + 2:]}
    assert rows["success"] == ["50%", "75%", "+25", "pts"]
    assert rows["failure"] == ["25%", "0%", "-25", "pts"]
    assert rows["total correct"] == ["75%", "75%", "+0", "pts"]
    assert rows["false success"] == ["0%", "25%", "+25", "pts"]
    assert rows["mean price F1"][:2] == ["0.67", "0.82"]
    assert rows["mean cost"] == ["$0.0003", "$0.0041", "+0.0038"]
    assert rows["mean seconds"] == ["3.8s", "4.5s", "+0.8s"]
    assert rows["date correct"] == ["100%", "100%", "+0", "pts"]


def test_output_holds_no_receipt_contents(runs):
    _, output = run(*runs)

    text = "\n".join(output)
    for secret in SECRETS + ("Mystery Muffin", "9.99", "3.49"):
        assert secret not in text, secret


def test_marker_rules():
    same = {"total_correct": True, "price_f1": 0.5}
    assert marker(same, same) == ""
    assert marker(same, {"total_correct": False, "price_f1": 0.9}) == "mixed"
    assert marker({"total_correct": None, "price_f1": None}, {"total_correct": True, "price_f1": 1.0}) == ""


def test_old_results_without_an_ocr_mode_and_different_datasets(tmp_path):
    a = write(tmp_path / "a.json", [record("r1", prediction("success", "15.50", ["6.50", "9.00"]))], ocr=None)
    data = json.loads(a.read_text())
    data["meta"]["dataset"] = "naver-clova-ix/cord-v2"
    b = tmp_path / "b.json"
    b.write_text(json.dumps(data))
    write(a, [record("r1", prediction("success", "15.50", ["6.50", "9.00"]))], ocr=None)

    _, output = run(a, b)

    assert "ocr auto (not recorded)" in output[0]
    assert "Note: the two runs are on different datasets" in output


def test_main_and_a_bad_file(tmp_path, runs):
    assert main([str(runs[0]), str(runs[1])], log=lambda *_: None) == 0
    bad = tmp_path / "bad.json"
    bad.write_text('{"meta": {}}')
    with pytest.raises(ValueError, match="not a run_eval results file"):
        compare(bad, runs[1], log=lambda *_: None)
