"""Initial tables: cameras, vehicle_events, visits, watchlist, users.

Revision ID: 0001
Revises:
Create Date: 2026-12-07
"""

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

ID = sa.BigInteger().with_variant(sa.Integer(), "sqlite")


def upgrade() -> None:
    op.create_table(
        "cameras",
        sa.Column("id", sa.String(50), primary_key=True),
        sa.Column("created_at", sa.DateTime(), server_default=sa.func.now(), nullable=False),
    )
    op.create_table(
        "vehicle_events",
        sa.Column("id", ID, primary_key=True),
        sa.Column("event_uid", sa.Uuid(), nullable=False, unique=True),
        sa.Column("plate", sa.String(12)),
        sa.Column("original_plate", sa.String(12)),
        sa.Column("confidence", sa.Float()),
        sa.Column("vehicle_type", sa.String(20)),
        sa.Column("direction", sa.String(5), nullable=False),
        sa.Column("event_time", sa.DateTime(), nullable=False),
        sa.Column("camera_id", sa.String(50), sa.ForeignKey("cameras.id"), nullable=False),
        sa.Column("track_id", sa.Integer()),
        sa.Column("plate_img", sa.String(255)),
        sa.Column("vehicle_img", sa.String(255)),
        sa.Column("needs_review", sa.Boolean(), nullable=False),
        sa.Column("watchlist_hit", sa.Boolean(), nullable=False),
        sa.Column("watchlist_reason", sa.Text()),
        sa.Column("corrected_by", sa.String(50)),
        sa.Column("corrected_at", sa.DateTime()),
    )
    for column in ("plate", "event_time", "camera_id", "needs_review", "watchlist_hit"):
        op.create_index(f"ix_vehicle_events_{column}", "vehicle_events", [column])
    op.create_table(
        "visits",
        sa.Column("id", ID, primary_key=True),
        sa.Column("plate", sa.String(12), nullable=False),
        sa.Column("camera_id", sa.String(50), sa.ForeignKey("cameras.id"), nullable=False),
        sa.Column("entry_event_id", ID, sa.ForeignKey("vehicle_events.id", ondelete="CASCADE"),
                  nullable=False, unique=True),
        sa.Column("exit_event_id", ID, sa.ForeignKey("vehicle_events.id", ondelete="SET NULL")),
        sa.Column("entry_time", sa.DateTime(), nullable=False),
        sa.Column("exit_time", sa.DateTime()),
        sa.Column("dwell_seconds", sa.Float()),
        sa.Column("fuzzy_match", sa.Boolean(), nullable=False),
    )
    op.create_index("ix_visits_plate", "visits", ["plate"])
    op.create_index("ix_visits_entry_time", "visits", ["entry_time"])
    op.create_table(
        "watchlist",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("plate", sa.String(12), nullable=False, unique=True),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("added_at", sa.DateTime(), server_default=sa.func.now(), nullable=False),
        sa.Column("added_by", sa.String(50)),
    )
    op.create_table(
        "users",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("username", sa.String(50), nullable=False, unique=True),
        sa.Column("password_hash", sa.String(255), nullable=False),
        sa.Column("role", sa.String(10), nullable=False),
    )


def downgrade() -> None:
    for table in ("users", "watchlist", "visits", "vehicle_events", "cameras"):
        op.drop_table(table)
