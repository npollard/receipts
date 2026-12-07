"""Receipt-data idempotency: content hashing and data-hash duplicate lookups on real SQLite."""

import pytest

from api_response import APIResponse
from core.hashing import calculate_receipt_data_hash
from infrastructure.database import ReceiptRepository, UserRepository
from infrastructure.database.session import create_tables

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


@pytest.fixture
def repository(tmp_path):
    url = f"sqlite:///{tmp_path / 'receipts.db'}"
    create_tables(url)
    user = UserRepository(url).get_or_create_user("test@example.com")
    return ReceiptRepository(user.id, url)


def test_data_hash_lookup_finds_only_matching_receipts(repository):
    assert repository.check_duplicate_receipt_data(RECEIPT_DATA) is None

    pending = repository.create_pending_receipt("test_image_1.jpg", "OCR text here")
    saved = repository.update_receipt_success(pending.id, APIResponse.success(RECEIPT_DATA), 100, 50)

    duplicate = repository.check_duplicate_receipt_data(RECEIPT_DATA)
    assert duplicate is not None
    assert duplicate.id == saved.id

    different = dict(RECEIPT_DATA, total=30.00)
    assert repository.check_duplicate_receipt_data(different) is None
