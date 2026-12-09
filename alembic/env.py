"""Runs migrations against the database named in config/config.yaml (or SVMS_DATABASE_URL)."""

import os
from logging.config import fileConfig

from alembic import context

from db.models import Base
from db.store import make_engine
from pipeline.config import load_config

if context.config.config_file_name:
    fileConfig(context.config.config_file_name)


def database_url() -> str:
    url = os.environ.get("SVMS_DATABASE_URL")
    if url:
        return url
    config = load_config()
    if config.database is None:
        raise SystemExit("no database section in config/config.yaml")
    return config.database.url


def run() -> None:
    if context.is_offline_mode():
        context.configure(url=database_url(), target_metadata=Base.metadata, literal_binds=True)
        with context.begin_transaction():
            context.run_migrations()
        return
    engine = make_engine(database_url())
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=Base.metadata)
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


run()
