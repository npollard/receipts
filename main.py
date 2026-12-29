"""Main entry point for receipt processing application"""

# Load .env first: importing anything from `config` computes its settings (DATABASE_URL, ...)
# from the environment at import time, so .env must already be applied.
from dotenv import load_dotenv

load_dotenv()

# =============================================================================
# CRITICAL: Enforce thread limits BEFORE any imports that might load
# torch, numpy, or easyocr. This prevents hidden parallelism.
# Requires the package to be installed (`pip install -e .`) so `src/` is importable.
# =============================================================================
from config.runtime_config import create_config_from_env, enforce_thread_limits

_runtime_config = create_config_from_env()
enforce_thread_limits(_runtime_config)
# =============================================================================

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

from config import DATABASE_URL, DEFAULT_USER_EMAIL
from core.logging import setup_logging
from pipeline.processor import validate_and_get_image_files
from services.batch_service import BatchProcessingService
from services.token_service import TokenUsageService

setup_logging(level="INFO")
logger = logging.getLogger(__name__)
logger.debug(_runtime_config.get_summary())


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Process receipt images using AI')
    parser.add_argument('--usage-summary-only', action='store_true',
                        help="Show the user's saved token usage and cost, without processing images")
    parser.add_argument('--user-email', type=str, default=None,
                        help=f'Whose receipts these are (default: {DEFAULT_USER_EMAIL})')
    parser.add_argument('--no-db', action='store_true',
                        help='Process without saving anything or checking for duplicates')
    parser.add_argument('--imgs-dir', type=Path, default=Path('imgs'),
                        help='Directory of receipt images (default: imgs)')
    return parser.parse_args(argv)


def resolve_user_id(email: Optional[str], database_url: str):
    """Create the tables if needed and return the user's id (created on first use)."""
    from infrastructure.database import UserRepository, create_tables

    create_tables(database_url)
    user = UserRepository(database_url).get_or_create_user(email or DEFAULT_USER_EMAIL)
    logger.debug(f"Processing as {user.email} ({user.id})")
    return user.id


def print_saved_usage(user_id, database_url: str) -> None:
    from infrastructure.database import ReceiptRepository

    totals = ReceiptRepository(user_id, database_url).get_usage_totals()
    print(TokenUsageService().format_usage_summary(totals, heading="SAVED USAGE (all runs)"))


def main(argv=None, database_url: str = DATABASE_URL, runtime_config=None) -> int:
    args = parse_args(argv)

    if args.usage_summary_only:
        if args.no_db:
            print("--usage-summary-only reads saved receipts; it cannot be combined with --no-db")
            return 2
        print_saved_usage(resolve_user_id(args.user_email, database_url), database_url)
        return 0

    user_id = None if args.no_db else resolve_user_id(args.user_email, database_url)

    image_files = validate_and_get_image_files(args.imgs_dir)
    if not image_files:
        print(f"No images found in {args.imgs_dir}")
        return 0

    batch_service = BatchProcessingService(
        runtime_config or _runtime_config,
        database_url=database_url,
        user_id=user_id,
    )
    _, failed, _, observability = batch_service.process_batch(image_files)
    batch_service.print_batch_summary_clean(observability)

    if user_id is not None:
        print_saved_usage(user_id, database_url)

    return 1 if failed and failed == observability.total_images else 0


if __name__ == "__main__":
    sys.exit(main())
