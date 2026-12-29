"""Image and receipt content hashing (duplicate lookups are tested in test_repository_save.py)."""

from core.hashing import calculate_receipt_data_hash

RECEIPT_DATA = {
    "date": "2024-03-15",
    "total": 25.50,
    "merchant": "Grocery Store",
    "items": [
        {"description": "Milk", "price": 4.50, "quantity": 1},
        {"description": "Bread", "price": 3.00, "quantity": 2},
        {"description": "Eggs", "price": 5.50, "quantity": 1},
    ],
}


def test_receipt_data_hash_ignores_key_order_case_and_item_order():
    reordered = {
        "merchant": "Grocery Store",
        "date": "2024-03-15",
        "total": 25.50,
        "items": [
            {"quantity": 1, "description": "EGGS", "price": 5.50},
            {"quantity": 1, "description": "milk", "price": 4.50},
            {"quantity": 2, "description": "bread", "price": 3.00},
        ],
    }
    different = dict(RECEIPT_DATA, total=30.00)

    assert calculate_receipt_data_hash(RECEIPT_DATA) == calculate_receipt_data_hash(reordered)
    assert calculate_receipt_data_hash(RECEIPT_DATA) != calculate_receipt_data_hash(different)


def test_image_hash_is_the_file_content_hash(tmp_path):
    import hashlib

    from core.hashing import calculate_image_hash

    image = tmp_path / "r.jpg"
    image.write_bytes(b"pixels")

    assert calculate_image_hash(str(image)) == hashlib.sha256(b"pixels").hexdigest()


def test_hashing_a_missing_file_raises(tmp_path):
    import pytest

    from core.hashing import calculate_image_hash

    with pytest.raises(FileNotFoundError):
        calculate_image_hash(str(tmp_path / "missing.jpg"))
