"""Bring a SQLite receipts database to the current schema (models.py), keeping its data.

    python migrations/migrate_schema.py                  # DATABASE_URL from config
    python migrations/migrate_schema.py path/to/receipts.db
    python migrations/migrate_schema.py path/to/receipts.db --dry-run

Works from any earlier layout of users / receipts / line_items (it copies the columns
both versions share). In one transaction, after backing the file up:

- rebuilds users, receipts, line_items and processing_runs exactly as models.py defines them
- receipts.image_hash comes from image_hash, or the old receipt_hash column
- keeps only success / partial receipts (failed / pending rows from older versions
  would only block reprocessing those images) and one row per (user, image): the newest
- recomputes estimated_cost from the stored tokens (older versions overpriced 1000x)
- drops line items whose receipt is gone, tables models.py doesn't define (e.g. an
  old receipt_items), and every old index and trigger
- keeps processing_runs rows (a run whose receipt was dropped keeps its cost, loses the link)
- backfills one processing run per saved receipt that has none, from the receipt's
  stored tokens and cost, so receipts saved before runs were recorded still count in
  usage totals (the Vision split is unknown: all tokens count as parse tokens)
- checks foreign keys and integrity before committing; any problem rolls back

A database whose schema already matches models.py only gets the backfill, when some
saved receipt has no run (main.py's create_tables can add an empty processing_runs
table before this script runs). Otherwise it is left alone, with no backup either.
Postgres is not handled: use a proper migration tool there.
"""

import argparse
import shutil
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from sqlalchemy.dialects import sqlite as sqlite_dialect
from sqlalchemy.schema import CreateIndex, CreateTable

from infrastructure.database.models import Base
from tracking.usage import ModelPricing

SAVED_STATUSES = ("success", "partial")


# -- schema description ----------------------------------------------------------------

def target_ddl() -> Dict[str, List[str]]:
    """CREATE statements for the models: {'tables': [...], 'indexes': [...]} in FK order."""
    dialect = sqlite_dialect.dialect()
    tables, indexes = [], []
    for table in Base.metadata.sorted_tables:
        tables.append(str(CreateTable(table).compile(dialect=dialect)).strip())
        for index in sorted(table.indexes, key=lambda i: i.name):
            indexes.append(str(CreateIndex(index).compile(dialect=dialect)).strip())
    return {"tables": tables, "indexes": indexes}


def describe(conn: sqlite3.Connection) -> Dict[str, object]:
    """Tables -> columns, plus named index and trigger names (auto-indexes excluded)."""
    tables = {
        name: [row[1] for row in conn.execute(f'PRAGMA table_info("{name}")')]
        for (name,) in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
    }
    indexes = sorted(name for (name,) in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='index' AND sql IS NOT NULL"))
    triggers = sorted(name for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'"))
    return {"tables": tables, "indexes": indexes, "triggers": triggers}


def target_description() -> Dict[str, object]:
    memory = sqlite3.connect(":memory:")
    try:
        ddl = target_ddl()
        for statement in ddl["tables"] + ddl["indexes"]:
            memory.execute(statement)
        return describe(memory)
    finally:
        memory.close()


def is_current(conn: sqlite3.Connection) -> bool:
    return describe(conn) == target_description()


# -- migration ------------------------------------------------------------------------------

def sqlite_path(target: str) -> Path:
    if target.startswith("sqlite:///"):
        return Path(target[len("sqlite:///"):])
    if "://" in target:
        raise SystemExit(f"Only SQLite databases are supported, got {target.split('://')[0]}")
    return Path(target)


def backup(path: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d")
    destination = path.with_name(f"{path.stem}.backup-{stamp}{path.suffix}")
    if destination.exists():
        destination = path.with_name(f"{path.stem}.backup-{stamp}-{datetime.now().strftime('%H%M%S')}{path.suffix}")
    source = sqlite3.connect(str(path))
    target = sqlite3.connect(str(destination))
    try:
        source.backup(target)  # consistent copy even if the file is in use
    finally:
        target.close()
        source.close()
    return destination


def _counts(conn: sqlite3.Connection, tables) -> Dict[str, int]:
    return {t: conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] for t in tables}


def _copy(conn, table: str, old_columns: List[str], new_columns: List[str],
          overrides: Optional[Dict[str, str]] = None, where: str = "", order: str = "") -> Dict[str, int]:
    """INSERT OR IGNORE the shared columns (plus overridden expressions) from _old_<table>.

    Returns {'old', 'eligible', 'copied'}: rows filtered out by `where` are old - eligible;
    eligible - copied were rejected by a constraint (duplicate image, NOT NULL, ...).
    """
    overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
    columns = [c for c in new_columns if c in old_columns or c in overrides]
    select = ", ".join(overrides.get(c, f'"{c}"') for c in columns)
    names = ", ".join(f'"{c}"' for c in columns)
    old_count = conn.execute(f'SELECT COUNT(*) FROM "_old_{table}"').fetchone()[0]
    eligible = conn.execute(f'SELECT COUNT(*) FROM "_old_{table}" {where}').fetchone()[0]
    copied = conn.execute(
        f'INSERT OR IGNORE INTO "{table}" ({names}) SELECT {select} FROM "_old_{table}" {where} {order}'
    ).rowcount
    return {"old": old_count, "eligible": eligible, "copied": copied}


def _runs_to_backfill(conn, tables) -> int:
    """Saved receipts that have no processing run pointing at them."""
    if "receipts" not in tables or "status" not in tables["receipts"]:
        return 0
    statuses = ", ".join(f"'{s}'" for s in SAVED_STATUSES)
    sql = f'SELECT COUNT(*) FROM "receipts" r WHERE r."status" IN ({statuses})'
    if "processing_runs" in tables:
        sql += ' AND NOT EXISTS (SELECT 1 FROM "processing_runs" p WHERE p."receipt_id" = r."id")'
    return conn.execute(sql).fetchone()[0]


def _backfill_runs(conn) -> int:
    """One run per saved receipt without one (run id = receipt id). Returns rows added."""
    statuses = ", ".join(f"'{s}'" for s in SAVED_STATUSES)
    return conn.execute(f"""
        INSERT INTO "processing_runs" ("id", "user_id", "image_hash", "created_at", "outcome",
            "parse_input_tokens", "parse_output_tokens", "vision_input_tokens", "vision_output_tokens",
            "estimated_cost", "error", "receipt_id")
        SELECT r."id", r."user_id", r."image_hash", r."created_at", r."status",
               COALESCE(r."input_tokens", 0), COALESCE(r."output_tokens", 0), 0, 0,
               COALESCE(r."estimated_cost", 0), r."processing_error", r."id"
        FROM "receipts" r
        WHERE r."status" IN ({statuses})
          AND NOT EXISTS (SELECT 1 FROM "processing_runs" p WHERE p."receipt_id" = r."id")
    """).rowcount


def _backfill_only(conn, path: Path, dry_run: bool, log) -> Optional[Path]:
    """Schema is current: add the missing runs, if any, after a backup."""
    missing = _runs_to_backfill(conn, describe(conn)["tables"])
    if not missing:
        log(f"{path}: already matches the current schema, nothing to do")
        return None
    log(f"{path}: schema is current; {missing} processing run(s) to backfill")
    if dry_run:
        log("dry run: no changes made")
        return None
    backup_path = backup(path)
    log(f"backup: {backup_path}")
    conn.execute("BEGIN")
    try:
        added = _backfill_runs(conn)
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        log(f"backfill failed and was rolled back; {path} is unchanged (backup: {backup_path})")
        raise
    log(f"processing_runs: {added} run(s) backfilled from saved receipts")
    return backup_path


def migrate(target: str, dry_run: bool = False, log=print) -> Optional[Path]:
    """Migrate the SQLite file at `target` (path or sqlite:/// URL). Returns the backup path."""
    path = sqlite_path(target)
    if not path.exists():
        raise SystemExit(f"No database at {path}")

    conn = sqlite3.connect(str(path), isolation_level=None)
    try:
        if is_current(conn):
            return _backfill_only(conn, path, dry_run, log)

        before = describe(conn)
        log(f"{path}: tables {', '.join(f'{t} ({len(c)} cols)' for t, c in before['tables'].items())}; "
            f"{len(before['indexes'])} indexes, {len(before['triggers'])} triggers")
        before_counts = _counts(conn, before["tables"])
        log(f"rows before: {before_counts}")
        log(f"{_runs_to_backfill(conn, before['tables'])} processing run(s) to backfill")
        if dry_run:
            log("dry run: no changes made")
            return None

        backup_path = backup(path)
        log(f"backup: {backup_path}")

        ddl = target_ddl()
        target_tables = target_description()["tables"]
        pricing = ModelPricing.GPT_4O_MINI.value

        conn.execute("PRAGMA foreign_keys=OFF")  # only takes effect outside a transaction
        conn.execute("BEGIN")
        try:
            for name in before["triggers"]:
                conn.execute(f'DROP TRIGGER "{name}"')
            for name in before["indexes"]:
                conn.execute(f'DROP INDEX "{name}"')
            old_tables = before["tables"]
            for name in old_tables:
                conn.execute(f'ALTER TABLE "{name}" RENAME TO "_old_{name}"')
            for statement in ddl["tables"]:
                conn.execute(statement)

            report = {}
            if "users" in old_tables:
                report["users"] = _copy(conn, "users", old_tables["users"], target_tables["users"])

            if "receipts" in old_tables:
                old = old_tables["receipts"]
                hash_sources = [f'"{c}"' for c in ("image_hash", "receipt_hash") if c in old]
                cost = (f'ROUND((COALESCE("input_tokens", 0) * {pricing["input_cost_per_1m"]} + '
                        f'COALESCE("output_tokens", 0) * {pricing["output_cost_per_1m"]}) / 1000000.0, 6)')
                order_by = 'ORDER BY "created_at" DESC' if "created_at" in old else ""
                statuses = ", ".join(f"'{s}'" for s in SAVED_STATUSES)
                report["receipts"] = _copy(
                    conn, "receipts", old, target_tables["receipts"],
                    overrides={
                        "image_hash": (f"COALESCE({', '.join(hash_sources)})" if len(hash_sources) > 1
                                       else (hash_sources[0] if hash_sources else None)),
                        "estimated_cost": cost if {"input_tokens", "output_tokens"} <= set(old) else None,
                    },
                    where=f'WHERE "status" IN ({statuses}) AND "user_id" IN (SELECT "id" FROM "users")',
                    order=order_by,  # newest first, so INSERT OR IGNORE keeps the newest per (user, image)
                )

            if "line_items" in old_tables:
                report["line_items"] = _copy(conn, "line_items", old_tables["line_items"], target_tables["line_items"],
                      where='WHERE "receipt_id" IN (SELECT "id" FROM "receipts")')

            if "processing_runs" in old_tables:
                report["processing_runs"] = _copy(
                    conn, "processing_runs", old_tables["processing_runs"], target_tables["processing_runs"],
                    overrides={"receipt_id": 'CASE WHEN "receipt_id" IN (SELECT "id" FROM "receipts") '
                                             'THEN "receipt_id" END'},
                    where='WHERE "user_id" IN (SELECT "id" FROM "users")')
            backfilled = _backfill_runs(conn)

            for name in old_tables:
                conn.execute(f'DROP TABLE "_old_{name}"')
            for statement in ddl["indexes"]:
                conn.execute(statement)

            problems = conn.execute("PRAGMA foreign_key_check").fetchall()
            if problems:
                raise RuntimeError(f"foreign key check failed: {problems[:5]}")
            if not is_current(conn):
                raise RuntimeError("schema after migration does not match models.py")
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            log(f"migration failed and was rolled back; {path} is unchanged (backup: {backup_path})")
            raise
        finally:
            conn.execute("PRAGMA foreign_keys=ON")

        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        if integrity != "ok":
            raise RuntimeError(f"integrity check failed after commit: {integrity} (backup: {backup_path})")
        conn.execute("VACUUM")

        after_counts = _counts(conn, target_tables)
        log(f"rows after: {after_counts}")
        if backfilled:
            log(f"processing_runs: {backfilled} run(s) backfilled from saved receipts")
        for table, r in report.items():
            if r["old"] != r["eligible"]:
                log(f"{table}: {r['old'] - r['eligible']} row(s) not carried over "
                    f"(receipts: not success/partial or no user; line_items: receipt gone)")
            if r["eligible"] != r["copied"]:
                log(f"{table}: {r['eligible'] - r['copied']} row(s) rejected by constraints "
                    f"(receipts: older copies of the same image)")
        dropped = {t: n for t, n in before_counts.items() if t not in target_tables and n}
        if dropped:
            log(f"dropped tables not in models.py, with rows: {dropped}")
        return backup_path
    finally:
        conn.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("database", nargs="?", help="SQLite file or sqlite:/// URL (default: DATABASE_URL)")
    parser.add_argument("--dry-run", action="store_true", help="describe the database and stop")
    args = parser.parse_args(argv)

    if args.database is None:
        from config import DATABASE_URL
        args.database = DATABASE_URL
    migrate(args.database, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
