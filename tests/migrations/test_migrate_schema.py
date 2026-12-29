"""migrations/migrate_schema.py on seeded temp databases (never the real receipts.db)."""

import importlib.util
import sqlite3
from decimal import Decimal
from pathlib import Path

import pytest

from infrastructure.database import ReceiptRepository, UserRepository
from infrastructure.database.session import create_tables

_spec = importlib.util.spec_from_file_location(
    "migrate_schema", Path(__file__).resolve().parents[2] / "migrations" / "migrate_schema.py")
migrate_schema = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(migrate_schema)

# The hand-written schema the first version of the app created (the layout of the
# local receipts.db before this migration). Schema only, no data.
LEGACY_SCHEMA = """
CREATE TABLE users (
    id TEXT PRIMARY KEY, email TEXT UNIQUE NOT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP, updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    is_active BOOLEAN DEFAULT 1
);
CREATE TRIGGER update_users_updated_at AFTER UPDATE ON users FOR EACH ROW
BEGIN UPDATE users SET updated_at = CURRENT_TIMESTAMP WHERE id = NEW.id; END;
CREATE TABLE receipts (
    id TEXT PRIMARY KEY, user_id TEXT NOT NULL, image_path TEXT NOT NULL,
    receipt_hash TEXT UNIQUE NOT NULL, status TEXT NOT NULL DEFAULT 'pending',
    receipt_date DATE, merchant_name TEXT, total_amount DECIMAL(10, 2), subtotal DECIMAL(10, 2),
    tax_amount DECIMAL(10, 2), tip_amount DECIMAL(10, 2), raw_ocr_text TEXT, parsed_data TEXT,
    ocr_confidence DECIMAL(3, 2), processing_started_at DATETIME, processing_completed_at DATETIME,
    processing_error TEXT, retry_count INTEGER DEFAULT 0, input_tokens INTEGER DEFAULT 0,
    output_tokens INTEGER DEFAULT 0, estimated_cost DECIMAL(8, 4) DEFAULT 0.0000,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP, updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);
CREATE INDEX idx_receipts_user_id ON receipts(user_id);
CREATE INDEX idx_receipts_status ON receipts(status);
CREATE TABLE line_items (
    id TEXT PRIMARY KEY, receipt_id TEXT NOT NULL, line_number INTEGER NOT NULL,
    description TEXT NOT NULL, quantity DECIMAL(8, 2) DEFAULT 1.00, unit_price DECIMAL(10, 2) NOT NULL,
    total_price DECIMAL(10, 2) NOT NULL, category TEXT, is_taxable BOOLEAN DEFAULT 1,
    tax_rate DECIMAL(5, 4) DEFAULT 0.0000,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP, updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (receipt_id) REFERENCES receipts(id) ON DELETE CASCADE
);
CREATE TRIGGER update_line_items_updated_at AFTER UPDATE ON line_items FOR EACH ROW
BEGIN UPDATE line_items SET updated_at = CURRENT_TIMESTAMP WHERE id = NEW.id; END;
CREATE TABLE receipt_items (
    id VARCHAR(36) NOT NULL PRIMARY KEY, receipt_id VARCHAR(36) NOT NULL, description VARCHAR(255) NOT NULL,
    unit_price NUMERIC(10, 2) NOT NULL, total_price NUMERIC(10, 2) NOT NULL
);
CREATE INDEX idx_receipt_items_receipt_id ON receipt_items (receipt_id);
"""

USER = "11111111-1111-1111-1111-111111111111"
HASH_OK, HASH_PARTIAL, HASH_FAILED = "a" * 64, "b" * 64, "c" * 64


def _receipt(conn, rid, hash_, status, tokens=(0, 0), cost="0", created="2026-04-01 10:00:00"):
    conn.execute(
        "INSERT INTO receipts (id, user_id, image_path, receipt_hash, status, total_amount, "
        "input_tokens, output_tokens, estimated_cost, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (rid, USER, f"imgs/{rid}.jpg", hash_, status, "5.99", tokens[0], tokens[1], cost, created),
    )


@pytest.fixture
def legacy_db(tmp_path):
    path = tmp_path / "receipts.db"
    conn = sqlite3.connect(path)
    conn.executescript(LEGACY_SCHEMA)
    conn.execute("INSERT INTO users (id, email) VALUES (?, ?)", (USER, "pat@example.com"))
    _receipt(conn, "r-ok", HASH_OK, "success", tokens=(1000, 200), cost="0.2700")  # old 1000x cost
    _receipt(conn, "r-partial", HASH_PARTIAL, "partial", tokens=(3000, 600))
    _receipt(conn, "r-failed", HASH_FAILED, "failed")
    conn.execute("INSERT INTO line_items (id, receipt_id, line_number, description, unit_price, total_price) "
                 "VALUES ('li-1', 'r-ok', 1, 'Milk', 3.49, 3.49), ('li-2', 'r-ok', 2, 'Bread', 2.50, 2.50), "
                 "('li-3', 'r-failed', 1, 'Eggs', 4.00, 4.00)")
    conn.execute("INSERT INTO receipt_items (id, receipt_id, description, unit_price, total_price) "
                 "VALUES ('x', 'r-ok', 'stray', 1, 1)")
    conn.commit()
    conn.close()
    return path


def rows(path, sql):
    conn = sqlite3.connect(path)
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.close()


def test_legacy_database_is_migrated_with_its_data(legacy_db):
    backup = migrate_schema.migrate(str(legacy_db), log=lambda *_: None)

    conn = sqlite3.connect(legacy_db)
    assert migrate_schema.is_current(conn)
    conn.close()
    assert rows(legacy_db, "SELECT id, email, is_active FROM users") == [(USER, "pat@example.com", 1)]
    assert rows(legacy_db, "SELECT id, image_hash, status FROM receipts ORDER BY id") == [
        ("r-ok", HASH_OK, "success"), ("r-partial", HASH_PARTIAL, "partial"),
    ]
    assert rows(legacy_db, "SELECT id FROM line_items ORDER BY id") == [("li-1",), ("li-2",)]
    assert rows(legacy_db, "SELECT name FROM sqlite_master WHERE type IN ('trigger') "
                           "OR name IN ('receipt_items', 'idx_receipts_status')") == []

    # backup is the untouched original
    assert backup.exists() and backup.name.startswith("receipts.backup-")
    assert rows(backup, "SELECT COUNT(*) FROM receipts") == [(3,)]
    assert rows(backup, "SELECT COUNT(*) FROM receipt_items") == [(1,)]


def test_estimated_cost_is_recomputed_at_per_million_prices(legacy_db):
    migrate_schema.migrate(str(legacy_db), log=lambda *_: None)

    cost = dict(rows(legacy_db, "SELECT id, estimated_cost FROM receipts"))
    assert Decimal(str(cost["r-ok"])) == Decimal("0.00027")      # 1000*0.15e-6 + 200*0.60e-6
    assert Decimal(str(cost["r-partial"])) == Decimal("0.00081")


def test_app_works_on_the_migrated_database(legacy_db, tmp_path):
    migrate_schema.migrate(str(legacy_db), log=lambda *_: None)
    url = f"sqlite:///{legacy_db}"
    user = UserRepository(url).get_or_create_user("pat@example.com")
    repository = ReceiptRepository(user.id, url)

    assert repository.find_by_image_hash(HASH_OK).id == "r-ok"
    assert repository.find_by_image_hash(HASH_FAILED) is None  # failed row is gone
    totals = repository.get_usage_totals()
    assert totals["by_outcome"] == {"success": 1, "partial": 1}   # backfilled runs
    assert totals["input_tokens"] == 4000

    image = tmp_path / "new.jpg"
    image.write_bytes(b"new receipt")
    from domain.models.receipt import Receipt
    _, outcome = repository.save_receipt(str(image), "TEA", Receipt(date="2026-05-01", total=2,
                                                                     items=[{"description": "Tea", "price": 2}]))
    assert outcome == "created"


def test_running_twice_changes_nothing_the_second_time(legacy_db):
    migrate_schema.migrate(str(legacy_db), log=lambda *_: None)
    backups_after_first = sorted(legacy_db.parent.glob("receipts.backup-*"))
    snapshot = rows(legacy_db, "SELECT * FROM receipts ORDER BY id")

    assert migrate_schema.migrate(str(legacy_db), log=lambda *_: None) is None

    assert sorted(legacy_db.parent.glob("receipts.backup-*")) == backups_after_first
    assert rows(legacy_db, "SELECT * FROM receipts ORDER BY id") == snapshot


def test_database_created_by_the_app_is_already_current(tmp_path):
    url = f"sqlite:///{tmp_path / 'fresh.db'}"
    create_tables(url)

    assert migrate_schema.migrate(url, log=lambda *_: None) is None


def test_previous_model_layout_with_both_hash_columns(tmp_path):
    """The layout create_tables made before this change: global unique receipt_hash + image_hash."""
    path = tmp_path / "receipts.db"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE users (id VARCHAR(36) PRIMARY KEY, email VARCHAR(255) NOT NULL UNIQUE,
                            created_at DATETIME, updated_at DATETIME, is_active BOOLEAN);
        CREATE INDEX idx_users_email ON users (email);
        CREATE TABLE receipts (id VARCHAR(36) PRIMARY KEY, user_id VARCHAR(36) NOT NULL REFERENCES users (id),
                               image_path VARCHAR(500) NOT NULL, image_hash VARCHAR(64), receipt_hash VARCHAR(64) UNIQUE,
                               status VARCHAR(20) NOT NULL, receipt_data_hash VARCHAR(64), created_at DATETIME,
                               input_tokens INTEGER, output_tokens INTEGER, estimated_cost NUMERIC(10, 6));
        CREATE INDEX idx_receipts_receipt_hash ON receipts (receipt_hash);
        CREATE TABLE line_items (id VARCHAR(36) PRIMARY KEY, receipt_id VARCHAR(36) NOT NULL REFERENCES receipts (id),
                                 line_number INTEGER NOT NULL, description VARCHAR(255) NOT NULL,
                                 unit_price NUMERIC(10, 2) NOT NULL, total_price NUMERIC(10, 2) NOT NULL);
    """)
    conn.execute("INSERT INTO users (id, email) VALUES (?, ?)", (USER, "pat@example.com"))
    conn.execute("INSERT INTO receipts (id, user_id, image_path, image_hash, receipt_hash, status, receipt_data_hash, "
                 "created_at) VALUES ('old', ?, 'a.jpg', NULL, ?, 'success', 'd1', '2026-01-01 00:00:00')", (USER, HASH_OK))
    conn.execute("INSERT INTO receipts (id, user_id, image_path, image_hash, receipt_hash, status, receipt_data_hash, "
                 "created_at) VALUES ('new', ?, 'a2.jpg', ?, NULL, 'success', 'd2', '2026-02-01 00:00:00')", (USER, HASH_OK))
    conn.commit()
    conn.close()
    messages = []

    migrate_schema.migrate(str(path), log=messages.append)

    # image_hash falls back to receipt_hash; of two rows for one image the newest is kept
    assert rows(path, "SELECT id, image_hash, receipt_data_hash FROM receipts") == [("new", HASH_OK, "d2")]
    assert any("1 row(s) rejected by constraints" in m for m in messages)


def test_dry_run_changes_nothing(legacy_db):
    before = rows(legacy_db, "SELECT sql FROM sqlite_master ORDER BY name")

    assert migrate_schema.migrate(str(legacy_db), dry_run=True, log=lambda *_: None) is None

    assert rows(legacy_db, "SELECT sql FROM sqlite_master ORDER BY name") == before
    assert list(legacy_db.parent.glob("receipts.backup-*")) == []


def test_postgres_urls_are_refused():
    with pytest.raises(SystemExit, match="Only SQLite"):
        migrate_schema.migrate("postgresql://localhost/receipts", log=lambda *_: None)


# -- processing_runs -------------------------------------------------------------------------

RUN_COLUMNS = ("SELECT id, outcome, parse_input_tokens, parse_output_tokens, vision_input_tokens, "
               "vision_output_tokens, estimated_cost, receipt_id FROM processing_runs ORDER BY id")


def test_legacy_database_gets_one_backfilled_run_per_saved_receipt(legacy_db):
    migrate_schema.migrate(str(legacy_db), log=lambda *_: None)

    # The receipts' (recomputed) tokens and cost; the Vision split is unknown, so 0
    assert rows(legacy_db, RUN_COLUMNS) == [
        ("r-ok", "success", 1000, 200, 0, 0, 0.00027, "r-ok"),
        ("r-partial", "partial", 3000, 600, 0, 0, 0.00081, "r-partial"),
    ]
    assert rows(legacy_db, "SELECT DISTINCT user_id FROM processing_runs") == [(USER,)]
    assert rows(legacy_db, "SELECT image_hash FROM processing_runs ORDER BY id") == [(HASH_OK,), (HASH_PARTIAL,)]


def test_backfilled_runs_count_in_usage_totals(legacy_db):
    migrate_schema.migrate(str(legacy_db), log=lambda *_: None)
    url = f"sqlite:///{legacy_db}"
    user = UserRepository(url).get_or_create_user("pat@example.com")

    totals = ReceiptRepository(user.id, url).get_usage_totals()

    assert totals["runs"] == 2
    assert totals["by_outcome"] == {"success": 1, "partial": 1}
    assert (totals["parse_input_tokens"], totals["vision_input_tokens"]) == (4000, 0)


def _app_database(tmp_path):
    """A database the app created, with a saved receipt, its run and a failed run."""
    url = f"sqlite:///{tmp_path / 'receipts.db'}"
    create_tables(url)
    user = UserRepository(url).get_or_create_user("pat@example.com")
    repository = ReceiptRepository(user.id, url)
    image = tmp_path / "a.jpg"
    image.write_bytes(b"receipt a")
    from domain.models.receipt import Receipt
    dto, _ = repository.save_receipt(str(image), "TEA", Receipt(date="2026-05-01", total=2,
                                                                 items=[{"description": "Tea", "price": 2}]),
                                     input_tokens=125, output_tokens=25)
    repository.record_run(image_hash="h-saved", outcome="success", parse_input_tokens=100, parse_output_tokens=20,
                          vision_input_tokens=25, vision_output_tokens=5, estimated_cost=0.0001,
                          receipt_id=dto.id)
    repository.record_run(image_hash="h-failed", outcome="failure", parse_input_tokens=90, parse_output_tokens=10,
                          estimated_cost=0.00002, error="No receipt data extracted")
    return tmp_path / "receipts.db", url, user, dto


def test_current_database_with_runs_is_left_alone(tmp_path):
    path, url, _, _ = _app_database(tmp_path)
    before = rows(path, RUN_COLUMNS)

    assert migrate_schema.migrate(url, log=lambda *_: None) is None

    assert rows(path, RUN_COLUMNS) == before
    assert list(tmp_path.glob("receipts.backup-*")) == []


def test_runs_are_kept_through_a_full_rebuild(tmp_path):
    path, url, _, dto = _app_database(tmp_path)
    conn = sqlite3.connect(path)
    conn.execute("CREATE INDEX idx_stale ON receipts (status)")  # an old index forces a rebuild
    conn.commit()
    conn.close()
    before = rows(path, RUN_COLUMNS)

    assert migrate_schema.migrate(url, log=lambda *_: None) is not None

    conn = sqlite3.connect(path)
    assert migrate_schema.is_current(conn)
    conn.close()
    assert rows(path, RUN_COLUMNS) == before                     # no extra backfilled run either
    assert ("failure", None) in rows(path, "SELECT outcome, receipt_id FROM processing_runs")


def test_runs_pointing_at_a_dropped_receipt_lose_the_link_not_the_cost(tmp_path):
    path, url, _, dto = _app_database(tmp_path)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys=OFF")
    conn.execute("UPDATE receipts SET status = 'failed'")           # legacy status: dropped on rebuild
    conn.execute("CREATE INDEX idx_stale ON receipts (status)")
    conn.commit()
    conn.close()

    migrate_schema.migrate(url, log=lambda *_: None)

    assert rows(path, "SELECT COUNT(*) FROM receipts") == [(0,)]
    assert rows(path, "SELECT outcome, receipt_id, parse_input_tokens FROM processing_runs ORDER BY outcome") == [
        ("failure", None, 90), ("success", None, 100)]


def test_receipts_without_runs_on_a_current_schema_are_backfilled(tmp_path):
    """main.py's create_tables can add an empty processing_runs before the migration runs."""
    url = f"sqlite:///{tmp_path / 'receipts.db'}"
    create_tables(url)
    user = UserRepository(url).get_or_create_user("pat@example.com")
    image = tmp_path / "a.jpg"
    image.write_bytes(b"receipt a")
    from domain.models.receipt import Receipt
    dto, _ = ReceiptRepository(user.id, url).save_receipt(
        str(image), "TEA", Receipt(date="2026-05-01", total=2, items=[{"description": "Tea", "price": 2}]),
        input_tokens=125, output_tokens=25, estimated_cost=0.00003)
    path = tmp_path / "receipts.db"

    backup = migrate_schema.migrate(url, log=lambda *_: None)

    assert backup is not None and backup.exists()
    assert rows(path, "SELECT outcome, parse_input_tokens, parse_output_tokens, vision_input_tokens, receipt_id "
                      "FROM processing_runs") == [("success", 125, 25, 0, dto.id)]
    # second run: nothing left to backfill
    assert migrate_schema.migrate(url, log=lambda *_: None) is None
    assert rows(path, "SELECT COUNT(*) FROM processing_runs") == [(1,)]


def test_second_run_on_a_legacy_database_adds_no_runs(legacy_db):
    migrate_schema.migrate(str(legacy_db), log=lambda *_: None)
    snapshot = rows(legacy_db, RUN_COLUMNS)

    assert migrate_schema.migrate(str(legacy_db), log=lambda *_: None) is None

    assert rows(legacy_db, RUN_COLUMNS) == snapshot


def test_dry_run_reports_runs_to_backfill(legacy_db):
    messages = []

    migrate_schema.migrate(str(legacy_db), dry_run=True, log=messages.append)

    assert any("2 processing run(s) to backfill" in m for m in messages)
