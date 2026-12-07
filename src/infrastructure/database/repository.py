"""Unified repository layer for receipt persistence operations"""

import json
import logging
import os
from datetime import datetime, date
from decimal import Decimal
from typing import Optional, Dict, Any, List, Union, Tuple
from uuid import UUID

from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError, OperationalError, SQLAlchemyError

from config import DATABASE_URL
from core.hashing import calculate_image_hash, calculate_receipt_data_hash
from core.logging import get_storage_logger
from core.exceptions import (
    StorageError, DatabaseConnectionError, DataIntegrityError,
    IdempotencyError
)
from api_response import APIResponse
from domain.models.receipt import Receipt as ReceiptModel, ReceiptItem as ReceiptItemModel

from .models import (
    Receipt, ReceiptItem,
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


class DatabaseConnection:
    """Centralized database connection management

    DEPRECATED: Use session.get_session() context manager directly.
    This class is kept for backward compatibility.
    """

    def __init__(self, database_url: Optional[str] = None):
        """Initialize - url parameter ignored, uses global session"""
        self.database_url = database_url or DATABASE_URL

    def get_session(self) -> Session:
        """DEPRECATED: Use session.get_session() context manager"""
        raise DeprecationWarning("Use session.get_session() context manager instead")

    def create_tables(self):
        """Create all database tables"""
        from .session import create_tables_for_url
        create_tables_for_url(self.database_url)

    def close(self):
        """Close database connections"""
        from .session import close_all_sessions
        close_all_sessions()

    @property
    def database_path(self) -> Optional[str]:
        """Get database file path for SQLite"""
        if self.database_url.startswith("sqlite"):
            from config import DATABASE_PATH
            return str(DATABASE_PATH)
        return None

    @property
    def session_scope(self):
        """DEPRECATED: Use session.get_session() context manager"""
        return get_session

    @property
    def transaction_scope(self):
        """DEPRECATED: Use session.get_session() context manager"""
        return get_session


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
                Receipt.receipt_hash == image_hash,
            ).first()
            return receipt_to_dto(receipt) if receipt else None

    def find_existing_receipt_by_image_hash(self, image_path: str) -> Optional[ReceiptDTO]:
        """Check if receipt already exists by image hash"""
        with get_read_session(self.database_url) as session:
            receipt_hash = calculate_image_hash(image_path)
            receipt = session.query(Receipt).filter(
                Receipt.user_id == self._user_id_for_db,
                Receipt.receipt_hash == receipt_hash
            ).first()

            if receipt:
                logger.info(f"Found duplicate receipt by image hash: {receipt.id}")
                from .mappers import receipt_to_dto
                return receipt_to_dto(receipt)
            return None

    def check_duplicate_receipt_data(self, receipt_data: Dict[str, Any]) -> Optional[ReceiptDTO]:
        """Check if receipt data already exists by data hash"""
        with get_read_session(self.database_url) as session:
            receipt_data_hash = calculate_receipt_data_hash(receipt_data)
            receipt = session.query(Receipt).filter(
                Receipt.user_id == self._user_id_for_db,
                Receipt.receipt_data_hash == receipt_data_hash
            ).first()

            if receipt:
                logger.info(f"Found duplicate receipt by data hash: {receipt.id}")
                from .mappers import receipt_to_dto
                return receipt_to_dto(receipt)
            return None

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
                existing = query.filter(Receipt.receipt_hash == image_hash).first()
                if existing is None and data_hash:
                    existing = query.filter(Receipt.receipt_data_hash == data_hash).first()
            except SQLAlchemyError as e:
                raise IdempotencyError(f"Failed to check for existing receipt: {e}")

            if existing is not None:
                logger.info(f"Returning existing receipt due to idempotency: {existing.id}")
                return receipt_to_dto(existing), "duplicate"

            content = receipt_dict if receipt_dict is not None else (raw_data or {})
            now = datetime.utcnow()
            row = {
                'user_id': self._user_id_for_db,
                'image_path': image_path,
                'image_hash': image_hash,
                'receipt_hash': image_hash,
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

    def create_pending_receipt(self, image_path: str, ocr_text: str, ocr_confidence: Optional[float] = None) -> ReceiptDTO:
        """Create a new receipt record in pending status"""
        with get_session(self.database_url) as session:
            receipt_hash = calculate_image_hash(image_path)

            receipt_data = {
                'user_id': self._user_id_for_db,
                'image_path': image_path,
                'receipt_hash': receipt_hash,
                'status': 'pending',
                'raw_ocr_text': ocr_text,
                'ocr_confidence': Decimal(str(ocr_confidence)) if ocr_confidence is not None else None,
                'processing_started_at': datetime.utcnow(),
            }

            receipt = Receipt(**receipt_data)
            session.add(receipt)
            session.flush()  # ID assigned here, commit by context manager

            logger.info(f"Created pending receipt {receipt.id} for user {self.user_id}")

            # Flush and refresh to ensure all fields are populated
            session.flush()
            session.refresh(receipt)

            from .mappers import receipt_to_dto
            return receipt_to_dto(receipt)

    def update_failure(self, receipt_id: UUID, error_message: str):
        """Update receipt status to failed with error message"""
        receipt_id_for_db = handle_uuid_for_db(receipt_id)
        with get_session(self.database_url) as session:
            receipt = session.query(Receipt).filter(Receipt.id == receipt_id_for_db).first()
            if receipt:
                receipt.status = 'failed'
                receipt.processing_error = error_message
                receipt.processing_completed_at = datetime.utcnow()
                logger.info(f"Updated receipt {receipt_id} to failed status")

    def update_receipt_success(self, receipt_id: UUID, parsed_response: APIResponse,
                               input_tokens: int = 0, output_tokens: int = 0,
                               estimated_cost: Decimal = Decimal('0.000000')) -> ReceiptDTO:
        """Update receipt with successful parsing results"""
        receipt_id_for_db = handle_uuid_for_db(receipt_id)
        with get_session(self.database_url) as session:
            receipt = session.query(Receipt).filter(
                Receipt.id == receipt_id_for_db,
                Receipt.user_id == self._user_id_for_db
            ).first()

            if not receipt:
                raise StorageError(f"Receipt {receipt_id} not found")

            # Update receipt data
            receipt.status = 'success'
            receipt.processing_completed_at = datetime.utcnow()
            receipt.input_tokens = input_tokens
            receipt.output_tokens = output_tokens
            receipt.estimated_cost = estimated_cost

            # Calculate and store data hash for idempotency
            if parsed_response.success:
                # Normalize input safely
                data = parsed_response.data
                if hasattr(data, 'model_dump'):
                    data_dict = data.model_dump(mode="json")
                elif isinstance(data, dict):
                    data_dict = data
                else:
                    data_dict = {}

                # ALWAYS compute hash
                receipt.receipt_data_hash = calculate_receipt_data_hash(data_dict)

                # Update receipt fields from parsed data
                if data:
                    if hasattr(data, 'date'):
                        receipt.receipt_date = parse_receipt_date(data.date)
                    if hasattr(data, 'total'):
                        receipt.total_amount = data.total
                    receipt.merchant_name = extract_merchant_name(receipt.raw_ocr_text, data_dict)

                # Ensure changes are flushed and refreshed
                session.flush()
                session.refresh(receipt)

                from .mappers import receipt_to_dto
                return receipt_to_dto(receipt)

            # If not success, still return DTO
            from .mappers import receipt_to_dto
            return receipt_to_dto(receipt)

    def get_usage_totals(self) -> Dict[str, Any]:
        """This user's receipts by status, with summed token usage and estimated cost."""
        from sqlalchemy import func

        with get_read_session(self.database_url) as session:
            rows = session.query(
                Receipt.status,
                func.count(Receipt.id),
                func.coalesce(func.sum(Receipt.input_tokens), 0),
                func.coalesce(func.sum(Receipt.output_tokens), 0),
                func.coalesce(func.sum(Receipt.estimated_cost), 0),
            ).filter(Receipt.user_id == self._user_id_for_db).group_by(Receipt.status).all()

        totals: Dict[str, Any] = {
            "receipts": 0, "by_status": {},
            "input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
            "estimated_cost": Decimal("0"),
        }
        for status, count, input_tokens, output_tokens, cost in rows:
            totals["by_status"][status] = count
            totals["receipts"] += count
            totals["input_tokens"] += int(input_tokens)
            totals["output_tokens"] += int(output_tokens)
            totals["estimated_cost"] += _as_decimal(cost) or Decimal("0")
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
