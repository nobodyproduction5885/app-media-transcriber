from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from media_transcriber.app import create_app
from media_transcriber.config import Settings
from media_transcriber.database import Database
from media_transcriber.repository import Repository


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    data = tmp_path / "workspace"
    return Settings(
        data_dir=data,
        database_path=data / "app.sqlite3",
        media_dir=data / "media",
        cache_dir=data / "cache",
        exports_dir=data / "exports",
        max_workers=1,
    )


@pytest.fixture()
def database(tmp_path: Path):
    db = Database(tmp_path / "test.sqlite3")
    try:
        yield db
    finally:
        db.close_all_connections()


@pytest.fixture()
def repository(database: Database) -> Repository:
    return Repository(database)


@pytest.fixture()
def client(settings: Settings):
    app = create_app(settings, seed_demo=True)
    with TestClient(app) as test_client:
        yield test_client
    assert app.state.database.open_connection_count == 0
