"""Round-trip a successfully parsed receipt through the real SQLite repository."""

from decimal import Decimal

import pytest
from PIL import Image

from api_response import APIResponse
from domain.models.receipt import Receipt
from infrastructure.database import ReceiptRepository, UserRepository
from infrastructure.database.models import Receipt as OrmReceipt, ReceiptItem as OrmReceiptItem
from infrastructure.database.session import create_tables, get_read_session


@pytest.fixture
def db_url(tmp_path):
    url = f"sqlite:///{tmp_path / 'receipts.db'}"
    create_tables(url)
    return url


@pytest.fixture
def repository(db_url):
    user = UserRepository(db_url).get_or_create_user("repo-test@example.com")
    return ReceiptRepository(user.id, db_url)


@pytest.fixture
def image_path(tmp_path):
    path = tmp_path / "receipt.png"
    Image.new("RGB", (8, 8), color="white").save(path)
    return str(path)


def _parsed_receipt() -> Receipt:
    return Receipt(
        date="2026-01-15",
        items=[
            {"description": "Milk", "price": "3.49"},
            {"description": "Bread", "price": "2.50"},
        ],
        total=Decimal("5.99"),
    )


def test_save_receipt_persists_receipt_and_items(repository, db_url, image_path):
    dto, outcome = repository.save_receipt(
        image_path,
        "CORNER GROCERY\nMILK 3.49\nBREAD 2.50\nTOTAL 5.99",
        APIResponse.success(_parsed_receipt()),
        input_tokens=100,
        output_tokens=20,
    )

    assert outcome == "created"
    assert dto.id is not None

    with get_read_session(db_url) as session:
        receipt = session.query(OrmReceipt).one()
        assert receipt.status == "success"
        assert receipt.total_amount == Decimal("5.99")
        assert receipt.merchant_name == "CORNER GROCERY"
        assert receipt.receipt_data_hash is not None

        items = (
            session.query(OrmReceiptItem)
            .filter(OrmReceiptItem.receipt_id == receipt.id)
            .order_by(OrmReceiptItem.line_number)
            .all()
        )
        assert [(i.description, i.unit_price) for i in items] == [
            ("Milk", Decimal("3.49")),
            ("Bread", Decimal("2.50")),
        ]


def test_save_receipt_is_idempotent_for_same_image(repository, image_path):
    first, first_outcome = repository.save_receipt(
        image_path, "MILK 3.49\nBREAD 2.50", APIResponse.success(_parsed_receipt())
    )
    second, second_outcome = repository.save_receipt(
        image_path, "MILK 3.49\nBREAD 2.50", APIResponse.success(_parsed_receipt())
    )

    assert first_outcome == "created"
    assert second_outcome == "duplicate"
    assert second.id == first.id
