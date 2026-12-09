"""API tests on a throwaway SQLite database. Run: pytest tests/test_api.py"""

import json
import uuid
from datetime import datetime, timedelta

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")

from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine, inspect  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

import api.database  # noqa: E402
from db.models import Base, VehicleEvent, Visit  # noqa: E402
from db.retention import delete_old  # noqa: E402
from db.store import open_visits, store_events  # noqa: E402
from pipeline import config as config_module  # noqa: E402

TODAY = datetime.now().replace(hour=9, minute=0, second=0, microsecond=0)


def event(direction, plate, minutes, confidence=0.95, camera="gate1", **extra) -> dict:
    return {
        "event_id": str(uuid.uuid4()),
        "plate": plate,
        "confidence": confidence,
        "vehicle_type": "car",
        "direction": direction,
        "timestamp": (TODAY + timedelta(minutes=minutes)).isoformat(),
        "camera_id": camera,
        "track_id": 1,
        "plate_snapshot": None,
        "vehicle_snapshot": None,
        **extra,
    }


@pytest.fixture
def app(tmp_path, monkeypatch):
    for name, value in (("JWT_SECRET", "test-secret-that-is-at-least-32-bytes"), ("ADMIN_PASSWORD", "admin-pw"), ("VIEWER_PASSWORD", "viewer-pw")):
        monkeypatch.setenv(name, value)
    config = config_module.load_config()
    config.database.url = f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
    config.events.snapshots = str(tmp_path / "snapshots")
    config.events.live = str(tmp_path / "live")
    monkeypatch.setattr(api.database, "load_config", lambda: config)
    api.database.settings.cache_clear()
    api.database.engine.cache_clear()
    Base.metadata.create_all(api.database.engine())

    from api.main import app

    with TestClient(app) as client:
        client.config, client.tmp = config, tmp_path
        yield client
    api.database.engine().dispose()
    api.database.settings.cache_clear()
    api.database.engine.cache_clear()


def add_events(client, events) -> None:
    with Session(api.database.engine()) as session, session.begin():
        store_events(session, events, client.config.database.review_below, 1)


def login(client, user) -> dict:
    response = client.post("/auth/token", data={"username": user, "password": f"{user}-pw"})
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def test_login_and_roles(app):
    assert app.post("/auth/token", data={"username": "admin", "password": "wrong"}).status_code == 401
    assert app.get("/events").status_code == 401
    assert app.get("/events", headers={"Authorization": "Bearer not-a-token"}).status_code == 401
    viewer = login(app, "viewer")
    assert app.get("/me", headers=viewer).json() == {"username": "viewer", "role": "viewer"}
    assert app.get("/events", headers=viewer).status_code == 200
    assert app.patch("/events/1", json={"plate": "KA01AB1234"}, headers=viewer).status_code == 403
    assert app.post("/watchlist", json={"plate": "KA01AB1234", "reason": "x"}, headers=viewer).status_code == 403


def test_event_filters_and_pagination(app):
    add_events(app, [
        event("ENTRY", "MH02AB1234", 0),
        event("ENTRY", "KA02MN1826", 5, confidence=0.6),
        event("ENTRY", None, 10, confidence=None),
        event("EXIT", "MH02AB1234", 30, camera="gate2"),
    ])
    viewer = login(app, "viewer")

    def get(**params):
        response = app.get("/events", params=params, headers=viewer)
        assert response.status_code == 200, response.text
        return response.json()

    assert get()["total"] == 4
    assert [e["plate"] for e in get()["items"]][0] == "MH02AB1234"  # newest first
    assert get(plate="mh02")["total"] == 2  # partial and case-insensitive
    assert get(direction="EXIT")["total"] == 1
    assert get(camera="gate2")["total"] == 1
    review = get(needs_review=True)
    assert review["total"] == 2  # the unread plate and the 0.6 read (review_below is 0.8)
    window = get(start=(TODAY + timedelta(minutes=4)).isoformat(), end=(TODAY + timedelta(minutes=11)).isoformat())
    assert window["total"] == 2
    page = get(limit=3, offset=3)
    assert page["total"] == 4 and len(page["items"]) == 1
    first = get()["items"][0]
    assert app.get(f"/events/{first['id']}", headers=viewer).json()["id"] == first["id"]
    assert app.get("/events/9999", headers=viewer).status_code == 404


def test_admin_corrects_a_plate_and_the_visit_follows(app):
    add_events(app, [event("ENTRY", "KA02MN1828", 0, confidence=0.7)])
    admin = login(app, "admin")
    row = app.get("/events", params={"needs_review": True}, headers=admin).json()["items"][0]
    assert app.patch(f"/events/{row['id']}", json={"plate": "ka 02 mn 1826"}, headers=admin).status_code == 200
    fixed = app.get(f"/events/{row['id']}", headers=admin).json()
    assert (fixed["plate"], fixed["original_plate"], fixed["needs_review"], fixed["corrected_by"]) == \
        ("KA02MN1826", "KA02MN1828", False, "admin")
    assert app.get("/visits", headers=admin).json()["items"][0]["plate"] == "KA02MN1826"
    assert app.patch(f"/events/{row['id']}", json={"plate": "!!"}, headers=admin).status_code == 422


def test_visits_exact_and_fuzzy_matching(app):
    entry_a = event("ENTRY", "KA02MN1828", 0)
    add_events(app, [
        entry_a,
        event("ENTRY", "KA02MM9091", 2),
        event("EXIT", "KA02MM9091", 20),
        event("EXIT", "KA02MN1826", 30),  # misread at the exit: one character off, the DB matches it fuzzily
    ])
    viewer = login(app, "viewer")
    visits = {v["plate"]: v for v in app.get("/visits", headers=viewer).json()["items"]}
    assert (visits["KA02MM9091"]["dwell_seconds"], visits["KA02MM9091"]["fuzzy_match"]) == (1080.0, False)
    assert (visits["KA02MN1828"]["dwell_seconds"], visits["KA02MN1828"]["fuzzy_match"]) == (1800.0, True)
    assert app.get("/visits", params={"open": True}, headers=viewer).json()["total"] == 0

    add_events(app, [event("ENTRY", "DL01AB0001", 40)])
    with Session(api.database.engine()) as session:
        assert [v.plate for v in open_visits(session, "gate1")] == ["DL01AB0001"]


def test_pipeline_match_is_used_when_given(app):
    entry = event("ENTRY", "KA02MN1828", 0)
    add_events(app, [entry, event("EXIT", "KA02MN1826", 10, entry_event_id=entry["event_id"], fuzzy_match=True)])
    visit = app.get("/visits", headers=login(app, "viewer")).json()["items"][0]
    assert (visit["dwell_seconds"], visit["fuzzy_match"]) == (600.0, True)


def test_corrected_entry_refreshes_fuzzy_match(app):
    add_events(app, [event("ENTRY", "KA02MN1828", 0), event("EXIT", "KA02MN1826", 10)])
    admin = login(app, "admin")
    original = app.get("/visits", headers=admin).json()["items"][0]
    assert original["fuzzy_match"]

    response = app.patch(f"/events/{original['entry_event_id']}", json={"plate": "KA02MN1826"}, headers=admin)
    assert response.status_code == 200
    fixed = app.get("/visits", headers=admin).json()["items"][0]
    assert (fixed["plate"], fixed["exit_event_id"], fixed["dwell_seconds"], fixed["fuzzy_match"]) == (
        "KA02MN1826", original["exit_event_id"], 600.0, False,
    )


@pytest.mark.parametrize("direction", ["ENTRY", "EXIT"])
def test_corrected_unread_event_can_complete_visit(app, direction):
    plate = "KA02MN1826"
    add_events(app, [
        event("ENTRY", None if direction == "ENTRY" else plate, 0),
        event("EXIT", None if direction == "EXIT" else plate, 10),
        event("ENTRY", plate, 20),
    ])
    admin = login(app, "admin")
    unread = app.get("/events", params={"needs_review": True}, headers=admin).json()["items"][0]
    assert unread["direction"] == direction
    assert app.patch(f"/events/{unread['id']}", json={"plate": plate}, headers=admin).status_code == 200
    newest, oldest = app.get("/visits", headers=admin).json()["items"]
    assert newest["exit_event_id"] is None
    assert oldest["exit_event_id"] is not None
    assert (oldest["dwell_seconds"], oldest["fuzzy_match"]) == (600.0, False)


def test_corrected_exit_moves_to_the_exact_visit(app):
    add_events(app, [
        event("ENTRY", "KA02MN1828", 0),
        event("ENTRY", "KA02MN1826", 5),
        event("EXIT", "KA02MN1828", 10),
    ])
    admin = login(app, "admin")
    exit_row = app.get("/events", params={"direction": "EXIT"}, headers=admin).json()["items"][0]
    assert app.patch(f"/events/{exit_row['id']}", json={"plate": "KA02MN1826"}, headers=admin).status_code == 200
    exact, released = app.get("/visits", headers=admin).json()["items"]
    assert (exact["exit_event_id"], exact["dwell_seconds"], exact["fuzzy_match"]) == (exit_row["id"], 300.0, False)
    assert (released["exit_event_id"], released["exit_time"], released["dwell_seconds"]) == (None, None, None)


def test_import_prefers_closest_fuzzy_match(app):
    events = [event("ENTRY", "KA02MN1828", 0), event("ENTRY", "KA02MN1328", 5), event("EXIT", "KA02MN1826", 10)]
    with Session(api.database.engine()) as session, session.begin():
        store_events(session, events, app.config.database.review_below, fuzzy_max_distance=2)
    visits = app.get("/visits", headers=login(app, "viewer")).json()["items"]
    assert visits[0]["exit_event_id"] is None
    assert (visits[1]["dwell_seconds"], visits[1]["fuzzy_match"]) == (600.0, True)


def test_importing_the_same_events_twice_adds_nothing(app):
    events = [event("ENTRY", "MH02AB1234", 0), {**event("EXIT", "MH02AB1234", 5), "event_id": None}]
    add_events(app, events)
    add_events(app, events)
    assert app.get("/events", headers=login(app, "viewer")).json()["total"] == 2


def test_watchlist_crud_and_hits(app):
    admin = login(app, "admin")
    created = app.post("/watchlist", json={"plate": "mh02ab1234", "reason": "unpaid parking"}, headers=admin)
    assert created.status_code == 201 and created.json()["plate"] == "MH02AB1234"
    entry_id = created.json()["id"]
    assert app.post("/watchlist", json={"plate": "MH02AB1234", "reason": "again"}, headers=admin).status_code == 409
    assert app.put(f"/watchlist/{entry_id}", json={"plate": "MH02AB1234", "reason": "stolen"}, headers=admin).status_code == 200
    assert app.get(f"/watchlist/{entry_id}", headers=admin).json()["reason"] == "stolen"

    add_events(app, [event("ENTRY", "MH02AB1234", 0), event("ENTRY", "KA01AB0001", 1)])
    hits = app.get("/events", params={"watchlist_hit": True}, headers=admin).json()
    assert hits["total"] == 1 and hits["items"][0]["watchlist_reason"] == "stolen"

    assert app.delete(f"/watchlist/{entry_id}", headers=admin).status_code == 204
    assert app.get("/watchlist", headers=admin).json() == []


def test_daily_stats(app):
    add_events(app, [
        event("ENTRY", "MH02AB1234", 0),
        event("ENTRY", "KA01AB0001", 10, vehicle_type="truck"),
        event("EXIT", "MH02AB1234", 70),
        event("ENTRY", None, 75, confidence=None),
    ])
    stats = app.get("/stats/daily", params={"date": TODAY.date().isoformat()}, headers=login(app, "viewer")).json()
    assert (stats["entries"], stats["exits"]) == (3, 1)
    assert stats["entries_per_hour"][9] == 2 and stats["entries_per_hour"][10] == 1 and stats["exits_per_hour"][10] == 1
    assert stats["peak_hour"] in (9, 10)
    assert stats["by_vehicle_type"] == {"car": 2, "truck": 1}
    assert stats["average_dwell_seconds"] == 4200.0
    assert (stats["unique_plates"], stats["needs_review"]) == (2, 1)
    empty = app.get("/stats/daily", params={"date": "2001-01-01"}, headers=login(app, "viewer")).json()
    assert empty["entries"] == 0 and empty["peak_hour"] is None


def test_snapshots_and_live_frame_are_served_safely(app):
    folder = app.tmp / "snapshots" / "gate1"
    folder.mkdir(parents=True)
    (folder / "a.jpg").write_bytes(b"\xff\xd8jpeg")
    (app.tmp / "secret.txt").write_text("no")
    viewer = login(app, "viewer")
    assert app.get("/snapshots/gate1/a.jpg", headers=viewer).content == b"\xff\xd8jpeg"
    assert app.get("/snapshots/gate1/a.jpg").status_code == 401
    assert app.get("/snapshots/../secret.txt", headers=viewer).status_code == 404
    assert app.get("/snapshots/..%2Fsecret.txt", headers=viewer).status_code == 404
    assert app.get("/live/frame/gate1", headers=viewer).status_code == 404
    (app.tmp / "live").mkdir()
    (app.tmp / "live" / "gate1.jpg").write_bytes(b"\xff\xd8frame")
    assert app.get("/live/frame/gate1", headers=viewer).content == b"\xff\xd8frame"


def test_live_stream_sends_new_events(app):
    add_events(app, [event("ENTRY", "MH02AB1234", 0)])
    token = login(app, "viewer")["Authorization"].split()[1]
    assert app.get("/live").status_code == 401
    with app.stream("GET", "/live", params={"after_id": 0, "token": token}) as response:
        assert response.headers["content-type"].startswith("text/event-stream")
        for line in response.iter_lines():
            if line.startswith("data: "):
                assert json.loads(line[6:])["plate"] == "MH02AB1234"
                break


def test_retention_deletes_old_events_and_their_snapshots(app):
    folder = app.tmp / "snapshots" / "gate1"
    folder.mkdir(parents=True)
    for name in ("old.jpg", "new.jpg"):
        (folder / name).write_bytes(b"x")
    add_events(app, [
        event("ENTRY", "MH02AB1234", -60 * 24 * 40, plate_snapshot="gate1/old.jpg"),
        event("EXIT", "MH02AB1234", 0, plate_snapshot="gate1/new.jpg"),
    ])
    with Session(api.database.engine()) as session:
        assert delete_old(session, 30, app.tmp / "snapshots") == 1
        assert session.query(VehicleEvent).count() == 1 and session.query(Visit).count() == 0
    assert not (folder / "old.jpg").exists() and (folder / "new.jpg").exists()


def test_migration_matches_the_models(tmp_path, monkeypatch):
    from alembic import command
    from alembic.autogenerate import compare_metadata
    from alembic.config import Config
    from alembic.migration import MigrationContext

    url = f"sqlite:///{(tmp_path / 'migrated.db').as_posix()}"
    monkeypatch.setenv("SVMS_DATABASE_URL", url)
    command.upgrade(Config(str(config_module.PROJECT_ROOT / "alembic.ini")), "head")
    engine = create_engine(url)
    with engine.connect() as connection:
        differences = compare_metadata(MigrationContext.configure(connection), Base.metadata)
        assert {"cameras", "vehicle_events", "visits", "watchlist", "users"} <= set(inspect(connection).get_table_names())
    engine.dispose()
    assert differences == []
