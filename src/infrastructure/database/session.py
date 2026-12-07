"""Unified database session management

Provides centralized session handling to prevent leaks and ensure
consistent transaction management across all database operations.
"""

import logging
import threading
from contextlib import contextmanager
from typing import Dict, Generator, Optional

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.exc import DisconnectionError, IntegrityError, OperationalError, SQLAlchemyError

from config import DATABASE_URL
from core.exceptions import DatabaseConnectionError, DataIntegrityError, StorageError

logger = logging.getLogger(__name__)


_engines: Dict[str, Engine] = {}
_session_factories: Dict[str, sessionmaker] = {}
_lock = threading.RLock()  # re-entrant: get_session_factory holds it while calling get_engine


def get_engine(database_url: Optional[str] = None) -> Engine:
    """Return the engine for a database URL, creating it once per URL per process.

    Args:
        database_url: Database URL. If None, uses global DATABASE_URL.
    """
    url = database_url or DATABASE_URL
    engine = _engines.get(url)
    if engine is None:
        with _lock:
            engine = _engines.get(url)
            if engine is None:
                engine = create_engine(url)
                _engines[url] = engine
    return engine


def get_session_factory(database_url: Optional[str] = None) -> sessionmaker:
    """Return the cached session factory bound to the URL's engine."""
    url = database_url or DATABASE_URL
    factory = _session_factories.get(url)
    if factory is None:
        with _lock:
            factory = _session_factories.get(url)
            if factory is None:
                factory = sessionmaker(
                    autocommit=False,
                    autoflush=False,
                    expire_on_commit=False,
                    bind=get_engine(url),
                )
                _session_factories[url] = factory
    return factory


@contextmanager
def get_session(database_url: Optional[str] = None) -> Generator[Session, None, None]:
    """Get a database session with automatic transaction management.

    Args:
        database_url: Database URL. If None, uses global DATABASE_URL.

    Usage:
        with get_session() as session:
            result = session.query(Model).first()
            # Automatically committed on success
            # Automatically rolled back on exception
            # Always closed
    """
    SessionLocal = get_session_factory(database_url)
    session = SessionLocal()
    try:
        yield session
        session.commit()
        logger.debug("Session committed successfully")
    except (OperationalError, DisconnectionError) as e:
        # Connection problems and locked SQLite files: worth retrying
        session.rollback()
        logger.error(f"Database transaction rolled back: {e}")
        raise DatabaseConnectionError(f"Database transaction failed: {str(e)}")
    except IntegrityError as e:
        session.rollback()
        logger.error(f"Database transaction rolled back: {e}")
        raise DataIntegrityError(f"Database integrity error: {str(e)}")
    except SQLAlchemyError as e:
        session.rollback()
        logger.error(f"Database transaction rolled back: {e}")
        raise StorageError(f"Database transaction failed: {str(e)}")
    except Exception as e:
        session.rollback()
        logger.error(f"Transaction failed and rolled back: {e}")
        raise
    finally:
        session.close()
        logger.debug("Session closed")


@contextmanager
def get_read_session(database_url: Optional[str] = None) -> Generator[Session, None, None]:
    """Get a read-only session (no commit on exit).

    Args:
        database_url: Database URL. If None, uses global DATABASE_URL.

    Usage:
        with get_read_session() as session:
            result = session.query(Model).first()
            # No commit, always closed
    """
    SessionLocal = get_session_factory(database_url)
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
        logger.debug("Read session closed")


def create_tables(database_url: Optional[str] = None):
    """Create all database tables for the specified database URL.

    Args:
        database_url: Database URL. If None, uses global DATABASE_URL.
    """
    from .models import Base
    Base.metadata.create_all(bind=get_engine(database_url))
    logger.info(f"Database tables created for {database_url or DATABASE_URL}")


# Alias for backward compatibility
create_tables_for_url = create_tables


def close_all_sessions():
    """Dispose of every cached engine (closing pooled connections) and forget them."""
    with _lock:
        engines = list(_engines.values())
        _engines.clear()
        _session_factories.clear()
    for engine in engines:
        engine.dispose()
    logger.debug(f"Disposed {len(engines)} database engine(s)")
