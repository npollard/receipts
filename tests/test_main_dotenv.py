"""main.py loads .env before config computes its settings, so a DATABASE_URL in .env is honored.

Runs a copy of main.py from a temp dir with its own .env (load_dotenv() looks for .env next to
the calling file), in a subprocess, so the real .env and this process's settings are untouched.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_database_url_from_dotenv_is_honored(tmp_path):
    shutil.copy(REPO_ROOT / "main.py", tmp_path / "main.py")
    db_url = f"sqlite:///{tmp_path / 'from_dotenv.db'}"
    (tmp_path / ".env").write_text(f"DATABASE_URL={db_url}\n")

    env = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "PYTEST_CURRENT_TEST")}
    result = subprocess.run(
        [sys.executable, "-c",
         "import runpy; m = runpy.run_path('main.py', run_name='not_main'); "
         "import config; print(m['DATABASE_URL']); print(config.DATABASE_URL)"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.split()[-2:] == [db_url, db_url]
