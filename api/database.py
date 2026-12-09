"""Settings and database sessions for the API."""

from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from db.store import make_engine
from pipeline.config import Config, load_config, resolve_path


@lru_cache
def settings() -> Config:
    config = load_config()
    if config.database is None:
        raise RuntimeError("the API needs a database section in config/config.yaml")
    return config


@lru_cache
def engine() -> Engine:
    return make_engine(settings().database.url)


def snapshot_dir() -> Path:
    return resolve_path(settings().events.snapshots).resolve()


def live_dir() -> Path:
    return resolve_path(settings().events.live).resolve()


def get_session() -> Iterator[Session]:
    with sessionmaker(engine())() as session:
        yield session
