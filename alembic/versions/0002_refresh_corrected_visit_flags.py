"""Clear stale fuzzy flags after a plate correction made both readings agree."""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    visits = sa.table(
        "visits",
        sa.column("plate", sa.String()),
        sa.column("entry_event_id", sa.BigInteger()),
        sa.column("exit_event_id", sa.BigInteger()),
        sa.column("fuzzy_match", sa.Boolean()),
    )
    events = sa.table(
        "vehicle_events",
        sa.column("id", sa.BigInteger()),
        sa.column("plate", sa.String()),
        sa.column("corrected_at", sa.DateTime()),
    )
    entry, exit_event = events.alias("entry"), events.alias("exit_event")
    corrected_pair = sa.select(1).select_from(entry, exit_event).where(
        entry.c.id == visits.c.entry_event_id,
        exit_event.c.id == visits.c.exit_event_id,
        entry.c.plate == visits.c.plate,
        exit_event.c.plate == visits.c.plate,
        sa.or_(entry.c.corrected_at.is_not(None), exit_event.c.corrected_at.is_not(None)),
    ).exists()
    op.execute(visits.update().where(visits.c.fuzzy_match, corrected_pair).values(fuzzy_match=False))


def downgrade() -> None:
    # The corrected flag remains accurate under the previous schema.
    pass
