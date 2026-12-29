"""Unified repository layer for receipt persistence operations"""

import json
import logging
import os
from datetime import datetime, date, timezone
from decimal import Decimal
from typing import Optional, Dict, Any, List, Union, Tuple
from uuid import UUID

from sqlalchemy.exc import IntegrityError, OperationalError, SQLAlchemyError

from config import DATABASE_URL
from core.hashing import calculate_image_hash, calculate_receipt_data_hash
from core.logging import get_storage_logger
from core.exceptions import (
    StorageError, DatabaseConnectionError, DataIntegrityError,
    IdempotencyError
)
from domain.models.receipt import Receipt as ReceiptModel, ReceiptItem as ReceiptItemModel

from .models import (
    Receipt, ReceiptItem, ProcessingRun,
    parse_receipt_date, extract_merchant_name, get_uuid_column,
    UUID_COL_TYPE
)
from .session import get_session, get_read_session
from shared.models.receipt_dto import ReceiptDTO

logger = get_storage_logger(__name__)


def _as_decimal(value: Any) -> Optional[Decimal]:
    """Decimal for a money value from parsed data, or None if it isn't a number."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return Decimal(str(value))
    except Exception:
        return None


def handle_uuid_for_db(uuid_value: UUID) -> Union[str, UUID]:
    """Convert UUID to appropriate format for database"""
    if isinstance(uuid_value, UUID):
        if DATABASE_URL.startswith("sqlite"):
            return str(uuid_value)
        return uuid_value
    return uuid_value


# Rows that count as saved. Older versions also stored "failed" / "pending" rows; those
# never block reprocessing and are replaced when the image is processed again.
SAVED_STATUSES = ("success", "partial")


class ReceiptRepository:
    """Repository for receipt database operations"""

    def __init__(self, user_id: UUID, database_url: Optional[str] = None):
        self.user_id = user_id
        self._user_id_for_db = handle_uuid_for_db(user_id)
        self.database_url = database_url

    def find_by_image_hash(self, image_hash: str) -> Optional[ReceiptDTO]:
        """This user's receipt for an image hash, if one was already saved."""
        from .mappers import receipt_to_dto

        with get_read_session(self.database_url) as session:
            receipt = session.query(Receipt).filter(
                Receipt.user_id == self._user_id_for_db,
                Receipt.image_hash == image_hash,
                Receipt.status.in_(SAVED_STATUSES),
            ).first()
            return receipt_to_dto(receipt) if receipt else None

    def save_receipt(
        self,
        image_path: str,
        ocr_text: str,
        receipt: Optional[ReceiptModel] = None,
        *,
        status: str = "success",
        raw_data: Optional[Dict[str, Any]] = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        estimated_cost: Decimal = Decimal("0"),
        ocr_confidence: Optional[float] = None,
        image_hash: Optional[str] = None,
        retry_count: int = 0,
        processing_error: Optional[str] = None,
    ) -> Tuple[ReceiptDTO, str]:
        """Save one processed receipt, idempotently.

        `receipt` is the validated receipt (status "success"); for a partial result
        pass `receipt=None`, status "partial" and the unvalidated `raw_data`.
        Returns (dto, "created") or, when this user already has a receipt for the
        same image or the same receipt content, (existing dto, "duplicate").
        """
        from .mappers import receipt_to_dto

        if not image_path or not isinstance(image_path, str):
            raise StorageError("Invalid image path provided")
        if receipt is not None and not isinstance(receipt, ReceiptModel):
            raise StorageError("receipt must be a domain Receipt")

        try:
            image_hash = image_hash or calculate_image_hash(image_path)
        except Exception as e:
            raise StorageError(f"Failed to calculate image hash for {image_path}: {e}")

        receipt_dict = receipt.to_plain_dict() if receipt is not None else None
        data_hash = calculate_receipt_data_hash(receipt_dict) if receipt_dict else None

        with get_session(self.database_url) as session:
            try:
                query = session.query(Receipt).filter(Receipt.user_id == self._user_id_for_db)
                same_image = query.filter(Receipt.image_hash == image_hash).first()
                existing = same_image if same_image is not None and same_image.status in SAVED_STATUSES else None
                if existing is None and data_hash:
                    existing = query.filter(
                        Receipt.receipt_data_hash == data_hash,
                        Receipt.status.in_(SAVED_STATUSES),
                    ).first()
            except SQLAlchemyError as e:
                raise IdempotencyError(f"Failed to check for existing receipt: {e}")

            if existing is not None:
                logger.info(f"Returning existing receipt due to idempotency: {existing.id}")
                return receipt_to_dto(existing), "duplicate"

            if same_image is not None:
                # A failed / pending row from an older version: this result replaces it
                session.delete(same_image)
                session.flush()

            content = receipt_dict if receipt_dict is not None else (raw_data or {})
            now = datetime.now(timezone.utc)
            row = {
                'user_id': self._user_id_for_db,
                'image_path': image_path,
                'image_hash': image_hash,
                'receipt_data_hash': data_hash,
                'status': status,
                'processing_status': status,
                'raw_ocr_text': ocr_text or "",
                'ocr_confidence': Decimal(str(round(ocr_confidence, 2))) if ocr_confidence is not None else None,
                'parsed_data': json.dumps(content, default=str) if content else None,
                'processing_started_at': now,
                'processing_completed_at': now,
                'processing_error': processing_error,
                'retry_count': retry_count,
                'input_tokens': input_tokens,
                'output_tokens': output_tokens,
                'estimated_cost': estimated_cost,
                'merchant_name': extract_merchant_name(ocr_text, content),
                'receipt_date': parse_receipt_date(content.get('date')),
                'total_amount': _as_decimal(content.get('total')),
            }

            try:
                orm_receipt = Receipt(**row)
                session.add(orm_receipt)
                session.flush()  # assigns the id; the context manager commits
            except IntegrityError as e:
                raise DataIntegrityError(f"Data integrity error creating receipt: {e}")
            except OperationalError as e:
                raise DatabaseConnectionError(f"Database error creating receipt: {e}")
            except SQLAlchemyError as e:
                raise StorageError(f"Database error creating receipt: {e}")

            if receipt is not None and receipt.items:
                self._save_receipt_items(session, orm_receipt.id, receipt.items)

            logger.info(f"Saved {status} receipt {orm_receipt.id} for user {self.user_id}")
            return receipt_to_dto(orm_receipt), "created"

    def _save_receipt_items(self, session, receipt_id: UUID, items: List[ReceiptItemModel]):
        """Save receipt line items for a receipt."""
        from .mappers import domain_item_to_orm

        for line_number, item in enumerate(items, start=1):
            if not item.description:
                raise DataIntegrityError("Receipt item description is required")

            orm_item = domain_item_to_orm(item, line_number=line_number)
            orm_item.receipt_id = receipt_id
            try:
                session.add(orm_item)
            except SQLAlchemyError as e:
                raise DatabaseConnectionError(f"Database error creating receipt item: {str(e)}")

    def record_run(
        self,
        *,
        image_hash: Optional[str],
        outcome: str,
        parse_input_tokens: int = 0,
        parse_output_tokens: int = 0,
        vision_input_tokens: int = 0,
        vision_output_tokens: int = 0,
        estimated_cost: Union[Decimal, float] = Decimal("0"),
        error: Optional[str] = None,
        receipt_id: Optional[str] = None,
    ) -> str:
        """Record one processed image and what it cost (processing_runs). Returns the run id."""
        with get_session(self.database_url) as session:
            run = ProcessingRun(
                user_id=self._user_id_for_db,
                image_hash=image_hash,
                outcome=outcome,
                parse_input_tokens=int(parse_input_tokens or 0),
                parse_output_tokens=int(parse_output_tokens or 0),
                vision_input_tokens=int(vision_input_tokens or 0),
                vision_output_tokens=int(vision_output_tokens or 0),
                estimated_cost=Decimal(str(round(float(estimated_cost or 0), 6))),
                error=error,
                receipt_id=handle_uuid_for_db(receipt_id) if receipt_id else None,
            )
            session.add(run)
            session.flush()
            return str(run.id)

    def get_usage_totals(self) -> Dict[str, Any]:
        """What this user's processing has cost: every recorded run, failures included.

        `input_tokens` / `output_tokens` are parse + Vision; the parse_* and vision_* keys
        split them.
        """
        from sqlalchemy import func

        with get_read_session(self.database_url) as session:
            rows = session.query(
                ProcessingRun.outcome,
                func.count(ProcessingRun.id),
                func.coalesce(func.sum(ProcessingRun.parse_input_tokens), 0),
                func.coalesce(func.sum(ProcessingRun.parse_output_tokens), 0),
                func.coalesce(func.sum(ProcessingRun.vision_input_tokens), 0),
                func.coalesce(func.sum(ProcessingRun.vision_output_tokens), 0),
                func.coalesce(func.sum(ProcessingRun.estimated_cost), 0),
            ).filter(ProcessingRun.user_id == self._user_id_for_db).group_by(ProcessingRun.outcome).all()

        totals: Dict[str, Any] = {
            "runs": 0, "by_outcome": {},
            "parse_input_tokens": 0, "parse_output_tokens": 0,
            "vision_input_tokens": 0, "vision_output_tokens": 0,
            "input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
            "estimated_cost": Decimal("0"),
        }
        for outcome, count, p_in, p_out, v_in, v_out, cost in rows:
            totals["by_outcome"][outcome] = count
            totals["runs"] += count
            totals["parse_input_tokens"] += int(p_in)
            totals["parse_output_tokens"] += int(p_out)
            totals["vision_input_tokens"] += int(v_in)
            totals["vision_output_tokens"] += int(v_out)
            totals["estimated_cost"] += _as_decimal(cost) or Decimal("0")
        totals["input_tokens"] = totals["parse_input_tokens"] + totals["vision_input_tokens"]
        totals["output_tokens"] = totals["parse_output_tokens"] + totals["vision_output_tokens"]
        totals["total_tokens"] = totals["input_tokens"] + totals["output_tokens"]
        return totals

    def fetch_user_receipts(self, limit: int = 50, offset: int = 0,
                           order_by: str = 'created_at', order_dir: str = 'desc') -> List[ReceiptDTO]:
        """Fetch receipts for current user"""
        with get_read_session(self.database_url) as session:
            query = session.query(Receipt).filter(Receipt.user_id == self._user_id_for_db)

            # Apply ordering
            order_column = getattr(Receipt, order_by, Receipt.created_at)
            if order_dir.lower() == 'desc':
                query = query.order_by(order_column.desc())
            else:
                query = query.order_by(order_column.asc())

            receipts = query.offset(offset).limit(limit).all()
            from .mappers import receipt_to_dto
            return [receipt_to_dto(r) for r in receipts]
