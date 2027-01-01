import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from app.clinic import Clinic  # noqa: E402
from app.store import Store  # noqa: E402

CLINIC_PATH = REPO_ROOT / "clinic_data.json"


@pytest.fixture
def clinic() -> Clinic:
    return Clinic(CLINIC_PATH)


@pytest.fixture
def store(tmp_path) -> Store:
    return Store(tmp_path / "test.db")
