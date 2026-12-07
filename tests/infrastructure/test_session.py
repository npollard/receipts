"""Engine caching in infrastructure.database.session."""

from infrastructure.database import session as db_session
from infrastructure.database.models import User


def test_same_url_reuses_one_engine(tmp_path):
    url = f"sqlite:///{tmp_path / 'a.db'}"

    assert db_session.get_engine(url) is db_session.get_engine(url)


def test_different_urls_get_different_engines(tmp_path):
    first = db_session.get_engine(f"sqlite:///{tmp_path / 'a.db'}")
    second = db_session.get_engine(f"sqlite:///{tmp_path / 'b.db'}")

    assert first is not second


def test_sessions_share_the_cached_engine_and_commit(tmp_path):
    url = f"sqlite:///{tmp_path / 'a.db'}"
    db_session.create_tables(url)

    with db_session.get_session(url) as session:
        session.add(User(email="one@example.com"))
        assert session.get_bind() is db_session.get_engine(url)

    with db_session.get_read_session(url) as session:
        assert session.query(User).filter(User.email == "one@example.com").count() == 1


def test_close_all_sessions_disposes_and_forgets_engines(tmp_path):
    url = f"sqlite:///{tmp_path / 'a.db'}"
    engine = db_session.get_engine(url)

    db_session.close_all_sessions()

    assert db_session.get_engine(url) is not engine


def test_programming_errors_are_not_reported_as_connection_errors(tmp_path):
    import pytest
    from sqlalchemy import text
    from core.exceptions import DatabaseConnectionError, StorageError

    url = f"sqlite:///{tmp_path / 'a.db'}"
    with pytest.raises(StorageError) as excinfo:
        with db_session.get_session(url) as session:
            session.execute(text("SELECT :p"), {"p": [1, 2]})

    assert not isinstance(excinfo.value, DatabaseConnectionError)


def test_first_use_of_a_url_can_be_a_session(tmp_path):
    """Regression: get_session_factory held a non-reentrant lock while creating the engine."""
    from sqlalchemy import text

    url = f"sqlite:///{tmp_path / 'fresh.db'}"
    with db_session.get_session(url) as session:
        assert session.execute(text("SELECT 1")).scalar() == 1
