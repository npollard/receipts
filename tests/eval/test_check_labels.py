"""check_labels on invented labels and generated images in tmp_path."""

import json
from decimal import Decimal

import pytest
from PIL import Image

from eval.check_labels import balance, main

SECRETS = ("Maple Corner Bakery", "Sourdough Loaf", "Oat Latte", "2026-03-14")


def write_label(data_dir, stem, items, total, verified=True, image=True, **fields):
    (data_dir / "labels").mkdir(parents=True, exist_ok=True)
    (data_dir / "images").mkdir(parents=True, exist_ok=True)
    if image:
        Image.new("RGB", (8, 8), "white").save(data_dir / "images" / f"{stem}.jpg", format="JPEG")
    label = {"merchant": "Maple Corner Bakery", "date": "2026-03-14",
             "items": [{"name": name, "quantity": "1", "price": price} for name, price in items],
             "total": total, "verified": verified, "image": f"{stem}.jpg", **fields}
    (data_dir / "labels" / f"{stem}.json").write_text(json.dumps(label))


def run(data_dir):
    output = []
    code = main(["--data-dir", str(data_dir)], log=output.append)
    return code, output


def line_for(output, stem):
    return next(line for line in output if line.startswith(f"{stem}  "))


def test_balanced_label(tmp_path):
    write_label(tmp_path, "r1", [("Sourdough Loaf", "6.50"), ("Oat Latte", "4.25")], "10.75")

    code, output = run(tmp_path)

    assert code == 0
    assert line_for(output, "r1") == "r1  verified  ok"
    assert "all         1 labels, 1 balanced, 0 off, 0 with problems" in output


def test_off_by_positive_and_negative(tmp_path):
    write_label(tmp_path, "r1", [("Sourdough Loaf", "6.50"), ("Oat Latte", "4.25")], "9.75")
    write_label(tmp_path, "r2", [("Sourdough Loaf", "6.50")], "8.00")

    code, output = run(tmp_path)

    assert code == 1
    assert line_for(output, "r1") == "r1  verified  off by +1.00"   # items come to more
    assert line_for(output, "r2") == "r2  verified  off by -1.50"
    assert "verified    2 labels, 0 balanced, 2 off, 0 with problems" in output


def test_order_credit_tax_and_tip_count_and_nulls_are_zero(tmp_path):
    # 20.00 - 2.00 + 1.44 + 3.00 = 22.44
    write_label(tmp_path, "r1", [("Sourdough Loaf", "12.00"), ("Oat Latte", "8.00")], "22.44",
                order_credit="2.00", tax="1.44", tip="3.00")
    write_label(tmp_path, "r2", [("Sourdough Loaf", "12.00")], "12.00", order_credit=None, tax=None, tip=None)
    write_label(tmp_path, "r3", [("Sourdough Loaf", "12.00")], "12.004")   # within 0.005

    code, output = run(tmp_path)

    assert code == 0
    assert [line_for(output, s) for s in ("r1", "r2", "r3")] == [
        "r1  verified  ok", "r2  verified  ok", "r3  verified  ok"]


def test_balance_function():
    label = {"items": [{"price": Decimal("5")}, {"price": None}], "order_credit": None,
             "tax": Decimal("0.40"), "tip": None, "total": Decimal("5.00")}
    assert balance(label) == Decimal("0.40")
    assert balance({"items": [], "total": None}) is None
    assert balance({"items": [{"price": Decimal("-5")}], "total": Decimal("-5")}) == 0   # refund


def test_problems_are_flagged_on_the_line(tmp_path):
    write_label(tmp_path, "r1", [("Sourdough Loaf", "6.50")], None)
    write_label(tmp_path, "r2", [("Sourdough Loaf", "6.50")], "6.50")
    labels = tmp_path / "labels"
    data = json.loads((labels / "r2.json").read_text())
    data["image"] = "r7.HEIC"
    (labels / "r2.json").write_text(json.dumps(data))
    write_label(tmp_path, "r3", [("Sourdough Loaf", "9.50"), ("Oat Latte", "-3.00")], "6.50")
    write_label(tmp_path, "r4", [("Sourdough Loaf", "6.50")], "6.50", image=False)
    (labels / "r5.json").write_text("{not json")

    code, output = run(tmp_path)

    assert code == 1
    assert line_for(output, "r1") == "r1  verified  problem  [no total]"
    assert line_for(output, "r2") == "r2  verified  ok  [image field names r7]"
    assert line_for(output, "r3") == "r3  verified  ok  [1 negative item price(s)]"
    assert line_for(output, "r4") == "r4  verified  ok  [no image]"
    assert line_for(output, "r5") == "r5  unverified  problem  [unreadable label (JSONDecodeError)]"
    assert "verified    4 labels, 0 balanced, 0 off, 4 with problems" in output


def test_images_without_labels_are_listed(tmp_path):
    write_label(tmp_path, "r1", [("Sourdough Loaf", "6.50")], "6.50")
    Image.new("RGB", (8, 8)).save(tmp_path / "images" / "IMG_0002.png", format="PNG")
    (tmp_path / "images" / "notes.txt").write_text("x")

    code, output = run(tmp_path)

    assert code == 0
    assert "Images with no label: 1" in output and "  IMG_0002" in output


def test_exit_code_ignores_unverified_problems(tmp_path):
    write_label(tmp_path, "r1", [("Sourdough Loaf", "6.50")], "6.50")
    write_label(tmp_path, "r2", [("Sourdough Loaf", "6.50")], "9.00", verified=False)
    write_label(tmp_path, "r3", [("Sourdough Loaf", "6.50")], None, verified=False)

    code, output = run(tmp_path)

    assert code == 0
    assert line_for(output, "r2") == "r2  unverified  off by -2.50"
    assert "unverified  2 labels, 0 balanced, 1 off, 1 with problems" in output

    write_label(tmp_path, "r4", [("Sourdough Loaf", "6.50")], "9.00")
    assert run(tmp_path)[0] == 1


def test_output_never_contains_receipt_contents(tmp_path):
    write_label(tmp_path, "r1", [("Sourdough Loaf", "6.50"), ("Oat Latte", "4.25")], "9.75")
    write_label(tmp_path, "r2", [("Oat Latte", "4.25")], None, image=False)

    _, output = run(tmp_path)

    text = "\n".join(output)
    for secret in SECRETS:
        assert secret not in text


def test_empty_data_dir(tmp_path):
    code, output = run(tmp_path / "nothing")

    assert code == 0 and output[0].startswith("No labels or images")


def test_old_field_names_are_flagged_and_still_balance(tmp_path):
    # 20.00 - 2.00 + 1.44 = 19.44, with the credit under its old name
    write_label(tmp_path, "r1", [("Sourdough Loaf", "12.00"), ("Oat Latte", "8.00")], "19.44",
                discount="2.00", tax="1.44", has_discount=True)
    write_label(tmp_path, "r2", [("Sourdough Loaf", "12.00")], "12.00", has_discount=False)
    write_label(tmp_path, "r3", [("Sourdough Loaf", "12.00")], "10.00", order_credit="2.00", has_savings=True)
    write_label(tmp_path, "r4", [("Sourdough Loaf", "12.00")], "10.00", discount="2.00", verified=False)

    code, output = run(tmp_path)

    assert code == 1
    assert line_for(output, "r1") == "r1  verified  ok  [old field names]"
    assert line_for(output, "r2") == "r2  verified  ok  [old field names]"
    assert line_for(output, "r3") == "r3  verified  ok"
    assert line_for(output, "r4") == "r4  unverified  ok  [old field names]"
    assert "verified    3 labels, 1 balanced, 0 off, 2 with problems" in output
