"""Round-trip a successfully parsed receipt through the real SQLite repository."""

from decimal import Decimal

import pytest
from PIL import Image

from domain.models.receipt import Receipt
from infrastructure.database import ReceiptRepository, UserRepository
from infrastructure.database.models import Receipt as OrmReceipt, ReceiptItem as OrmReceiptItem
from infrastructure.database.session import create_tables, get_read_session, get_session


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
        _parsed_receipt(),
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
        image_path, "MILK 3.49\nBREAD 2.50", _parsed_receipt()
    )
    second, second_outcome = repository.save_receipt(
        image_path, "MILK 3.49\nBREAD 2.50", _parsed_receipt()
    )

    assert first_outcome == "created"
    assert second_outcome == "duplicate"
    assert second.id == first.id


def test_find_by_image_hash_returns_saved_receipt(repository, image_path):
    from core.hashing import calculate_image_hash

    saved, _ = repository.save_receipt(image_path, "MILK 3.49", _parsed_receipt())

    found = repository.find_by_image_hash(calculate_image_hash(image_path))

    assert found is not None and found.id == saved.id
    assert repository.find_by_image_hash("0" * 64) is None


def test_partial_receipt_is_saved_with_raw_data_and_no_items(repository, db_url, image_path):
    raw = {"date": "2026-01-15", "total": 6.49, "items": [{"description": "Milk", "price": 3.49}]}

    dto, outcome = repository.save_receipt(
        image_path, "MILK 3.49\nTOTAL 6.49", None,
        status="partial", raw_data=raw, retry_count=2,
        processing_error="Total 6.49 does not match sum of items 3.49",
    )

    assert outcome == "created"
    assert dto.status == "partial"
    with get_read_session(db_url) as session:
        receipt = session.query(OrmReceipt).one()
        assert receipt.total_amount == Decimal("6.49")
        assert receipt.retry_count == 2
        assert "does not match" in receipt.processing_error
        assert session.query(OrmReceiptItem).count() == 0


def test_partial_with_odd_json_types_still_saves(repository, image_path):
    raw = {"merchant": [None], "total": [], "date": 20260115, "items": [{"description": "Milk", "price": "x"}]}

    dto, outcome = repository.save_receipt(image_path, "MILK", None, status="partial", raw_data=raw)

    assert outcome == "created"
    assert dto.merchant_name == "MILK"  # falls back to the first OCR line
    assert dto.total_amount is None


def test_usage_totals_sum_this_users_runs_only(repository, db_url, image_path):
    """Totals come from processing_runs (failures included), not from saved receipts."""
    dto, _ = repository.save_receipt(image_path, "MILK", _parsed_receipt(), input_tokens=999, output_tokens=999)
    repository.record_run(image_hash="h1", outcome="success", parse_input_tokens=100, parse_output_tokens=20,
                          estimated_cost=Decimal("0.000027"), receipt_id=dto.id)
    repository.record_run(image_hash="h2", outcome="failure", parse_input_tokens=50, parse_output_tokens=5,
                          vision_input_tokens=1000, vision_output_tokens=10, estimated_cost=Decimal("0.0002"),
                          error="No receipt data extracted")
    someone_else = ReceiptRepository(UserRepository(db_url).get_or_create_user("b@example.com").id, db_url)
    someone_else.record_run(image_hash="h3", outcome="failure", parse_input_tokens=999, estimated_cost=Decimal("1"))

    totals = repository.get_usage_totals()

    assert totals["runs"] == 2
    assert totals["by_outcome"] == {"success": 1, "failure": 1}
    assert (totals["parse_input_tokens"], totals["parse_output_tokens"]) == (150, 25)
    assert (totals["vision_input_tokens"], totals["vision_output_tokens"]) == (1000, 10)
    assert (totals["input_tokens"], totals["output_tokens"], totals["total_tokens"]) == (1150, 35, 1185)
    assert totals["estimated_cost"] == Decimal("0.000227")


def test_same_content_from_another_photo_is_a_duplicate(repository, image_path, tmp_path):
    first, _ = repository.save_receipt(image_path, "MILK", _parsed_receipt())
    other = tmp_path / "other.png"
    other.write_bytes(b"different photo, same receipt")

    second, outcome = repository.save_receipt(str(other), "MILK", _parsed_receipt())

    assert outcome == "duplicate" and second.id == first.id


def test_two_users_can_save_the_same_image(db_url, image_path):
    users = UserRepository(db_url)
    alice = ReceiptRepository(users.get_or_create_user("alice@example.com").id, db_url)
    bob = ReceiptRepository(users.get_or_create_user("bob@example.com").id, db_url)

    a, a_outcome = alice.save_receipt(image_path, "MILK", _parsed_receipt())
    b, b_outcome = bob.save_receipt(image_path, "MILK", _parsed_receipt())

    assert (a_outcome, b_outcome) == ("created", "created")
    assert a.id != b.id
    assert alice.save_receipt(image_path, "MILK", _parsed_receipt())[1] == "duplicate"


def test_legacy_failed_row_does_not_block_and_is_replaced(repository, db_url, image_path):
    from core.hashing import calculate_image_hash

    image_hash = calculate_image_hash(image_path)
    with get_session(db_url) as session:
        session.add(OrmReceipt(user_id=str(repository.user_id), image_path=image_path,
                               image_hash=image_hash, status="failed"))

    assert repository.find_by_image_hash(image_hash) is None
    dto, outcome = repository.save_receipt(image_path, "MILK", _parsed_receipt())

    assert outcome == "created"
    with get_read_session(db_url) as session:
        assert [r.status for r in session.query(OrmReceipt).all()] == ["success"]


def test_saving_a_missing_image_is_a_storage_error(repository, tmp_path):
    from core.exceptions import StorageError

    with pytest.raises(StorageError, match="Failed to calculate image hash"):
        repository.save_receipt(str(tmp_path / "missing.jpg"), "MILK", _parsed_receipt())
