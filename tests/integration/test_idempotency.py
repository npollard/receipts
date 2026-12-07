"""Receipt content hashing (duplicate lookups are tested in test_repository_save.py)."""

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
