"""Per-stage speed of the whole pipeline on a clip, without drawing or saving video.

    python -m training.benchmark_speed --camera archive_gate --frames 600
    python -m training.benchmark_speed --camera gate1 --frames 150 --device cpu

Stages: video decode, vehicle detection, tracking, plate detection, OCR, voting, gate events, and the
database write (done in a background thread, so it is reported separately and is not in the loop time).
The first --warmup frames are run but not timed.
"""

import argparse
import json
import time
from itertools import islice
from pathlib import Path

import torch

import tracking.plate_tracker as plate_tracker_module
from pipeline.camera import Camera, Models
from pipeline.config import DEFAULT_CONFIG, load_config
from pipeline.video_source import VideoSource, is_live

STAGES = ("decode", "vehicles", "tracking", "plates", "ocr", "voting", "events")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--camera", required=True)
    parser.add_argument("--source", help="instead of the camera's source")
    parser.add_argument("--frames", type=int, default=600)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--device", help="cpu or cuda:0")
    parser.add_argument("--db", action="store_true", help="also time the database write (needs the database)")
    parser.add_argument("--out", type=Path, help="append the result as one JSON line")
    args = parser.parse_args()
    if args.frames <= 0 or args.warmup < 0:
        parser.error("--frames must be positive and --warmup must be non-negative")

    config = load_config(args.config)
    if args.camera not in config.cameras:
        parser.error(f"unknown camera '{args.camera}', expected one of: {', '.join(config.cameras)}")
    config.events.snapshots = "outputs/benchmark/snapshots"  # keep benchmark snapshots out of data/
    if args.device:
        config.detector.device = args.device
    models = Models(config)

    vote_seconds = [0.0]
    original_vote = plate_tracker_module.vote

    def timed_vote(*a, **k):
        started = time.perf_counter()
        try:
            return original_vote(*a, **k)
        finally:
            vote_seconds[0] += time.perf_counter() - started

    plate_tracker_module.vote = timed_vote

    totals = dict.fromkeys(STAGES, 0.0)
    vehicles_per_frame = timed = 0
    events = []
    camera_config = config.cameras[args.camera]
    source = camera_config.source if args.source is None else args.source
    max_frames = camera_config.max_frames if args.source is None else None
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    with VideoSource(source) as video:
        camera = Camera(args.camera, config, models, video.fps)
        frames = islice(video, max_frames)
        loop_started = None
        for index in range(args.warmup + args.frames):
            started = time.perf_counter()
            try:
                frame = next(frames)
            except StopIteration:
                break
            decoded = time.perf_counter()
            if index == args.warmup:  # start counting: reset the camera's own stage timers
                camera.times.seconds = dict.fromkeys(camera.times.seconds, 0.0)
                vote_seconds[0] = 0.0
                loop_started = started
            result = camera.process(frame)
            events += result.events
            if index >= args.warmup:
                timed += 1
                totals["decode"] += decoded - started
                vehicles_per_frame += len(result.vehicles)
        if not timed:
            parser.error("the source ended before any timed frames; reduce --warmup or use a longer clip")
        if str(models.device).startswith("cuda"):
            torch.cuda.synchronize(models.device)
        loop_seconds = time.perf_counter() - loop_started
        events += camera.close()

    stage = camera.times.seconds
    totals.update(vehicles=stage["vehicles"], tracking=stage["tracking"], plates=stage["plates"],
                  ocr=stage["reading"] - vote_seconds[0], voting=vote_seconds[0], events=stage["events"])
    result = {
        "camera": args.camera,
        "source": "live camera" if is_live(source) else Path(source).name,
        "device": str(models.device),
        "hardware": torch.cuda.get_device_name(models.device) if str(models.device).startswith("cuda") else "CPU",
        "vehicle_model": config.detector.active,
        "tracker": config.tracker.type,
        "warmup_frames": args.warmup,
        "frames": timed,
        "vehicles_per_frame": round(vehicles_per_frame / timed, 1),
        "ms_per_frame": {k: round(1000 * v / timed, 2) for k, v in totals.items()},
        "loop_fps": round(timed / loop_seconds, 1),
        "events": len(events),
    }
    if args.db:
        result["db_write_ms_per_event"] = time_db_write(config, events)
    print(json.dumps(result, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a", encoding="utf-8") as file:
            file.write(json.dumps(result) + "\n")


def time_db_write(config, events: list[dict]) -> dict | None:
    """Time storing these events in a throwaway SQLite file and, if reachable, in PostgreSQL inside a
    transaction that is rolled back (nothing is kept)."""
    import tempfile

    from sqlalchemy.orm import Session

    from db.models import Base
    from db.store import make_engine, store_events

    if not events:
        return None
    timings = {}
    with tempfile.TemporaryDirectory() as folder:
        targets = {"sqlite": f"sqlite:///{Path(folder, 'bench.db').as_posix()}"}
        if config.database:
            targets["postgres"] = config.database.url
        for name, url in targets.items():
            engine = make_engine(url)
            try:
                if name == "sqlite":
                    Base.metadata.create_all(engine)
                with Session(engine) as session:
                    session.connection()
                    started = time.perf_counter()
                    review_below = config.database.review_below if config.database else 0.8
                    store_events(session, events, review_below, config.events.fuzzy_max_distance)
                    session.flush()
                    timings[name] = round(1000 * (time.perf_counter() - started) / len(events), 2)
                    session.rollback()
            except Exception as error:  # the database may not be running
                timings[name] = f"not measured ({type(error).__name__})"
            finally:
                engine.dispose()
    return timings


if __name__ == "__main__":
    main()
