"""Detects and tracks vehicles, reads their plates and logs gate events for one camera.

Examples:
    python -m pipeline.run --show
    python -m pipeline.run --camera archive_gate --save outputs/gate.mp4
    python -m pipeline.run --source 0 --show        (webcam)
"""

import argparse
import logging
import time
from collections import Counter
from itertools import islice
from pathlib import Path

import cv2

from pipeline.camera import Camera, Models
from pipeline.config import DEFAULT_CONFIG, Config, load_config, resolve_path
from pipeline.event_log import JsonlWriter
from pipeline.drawing import draw_gate, draw_plates, draw_tracks
from pipeline.video_source import VideoSource
from tracking.id_switches import IdSwitchLog
from tracking.plate_tracker import PlateTrack

LIVE_EVERY_SECONDS = 0.5  # how often the dashboard's live frame is refreshed
WINDOW = "Smart Vehicle Monitoring (press q to quit)"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect and track vehicles in a camera or video.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--camera", default="gate1", help="camera name from the config file")
    parser.add_argument("--source", help="use this file, webcam index or URL instead of the camera's source")
    parser.add_argument("--model", help="use this model from the config file instead of detector.active")
    parser.add_argument("--tracker", choices=["bytetrack", "botsort"], help="use instead of tracker.type")
    parser.add_argument("--device", help="cpu or cuda:0")
    parser.add_argument("--show", action="store_true", help="show the video in a window")
    parser.add_argument("--save", type=Path, help="write the annotated video to this .mp4 file")
    parser.add_argument("--save-plates", type=Path, help="save each plate's best crop to this folder")
    parser.add_argument("--id-switches", action="store_true", help="list likely ID switches at the end")
    parser.add_argument("--max-frames", type=int, help="stop after this many frames")
    parser.add_argument("--no-db", action="store_true", help="write events to the JSONL log, not the database")
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be positive")
    return args


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config(args.config)

    for name, value, known in (("camera", args.camera, config.cameras), ("model", args.model, config.detector.models)):
        if value is not None and value not in known:
            raise SystemExit(f"unknown {name} '{value}', expected one of: {', '.join(known)}")
    if args.model:
        config.detector.active = args.model
    if args.tracker:
        config.tracker.type = args.tracker
    if args.device:
        config.detector.device = args.device
    camera_config = config.cameras[args.camera]
    source = camera_config.source if args.source is None else args.source
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    max_frames = args.max_frames
    if args.source is None and camera_config.max_frames is not None:
        max_frames = min(max_frames, camera_config.max_frames) if max_frames is not None else camera_config.max_frames

    models = Models(config)
    print(f"model {config.detector.active} on {models.device}, {config.tracker.type}")
    if not models.plates:
        print("plate detection is off (no plate_detector in the config)")
    if not camera_config.gate:
        print(f"no entry/exit events: camera '{args.camera}' has no gate in the config")

    events_out = event_writer(config, args.no_db)
    live_path = resolve_path(config.events.live) / f"{args.camera}.jpg"
    live_path.parent.mkdir(parents=True, exist_ok=True)
    last_live = 0.0

    frames = 0
    vehicles: dict[int, str] = {}  # track ID -> vehicle type
    seen_plates: dict[int, PlateTrack] = {}
    events: list[dict] = []
    switch_log = IdSwitchLog() if args.id_switches else None
    writer = None
    started = time.perf_counter()
    try:
        with VideoSource(source) as video:
            camera = Camera(args.camera, config, models, video.fps, events_out.open_visits(args.camera))
            for frame in islice(video, max_frames):
                result = camera.process(frame)
                frames += 1
                vehicles.update((t.id, t.vehicle_type) for t in result.vehicles)
                seen_plates.update((p.id, p) for p in result.plates)
                events += result.events
                events_out.put(result.events)
                for event in result.events:
                    print_event(event)
                if switch_log:
                    switch_log.update(frame.index, result.vehicles)

                draw = args.show or args.save or time.perf_counter() - last_live >= LIVE_EVERY_SECONDS
                if draw:
                    if camera_config.gate:
                        draw_gate(frame.image, camera_config.gate)
                    draw_tracks(frame.image, result.vehicles)
                    draw_plates(frame.image, result.plates)
                if draw and time.perf_counter() - last_live >= LIVE_EVERY_SECONDS:
                    last_live = time.perf_counter()
                    save_live_frame(live_path, frame.image)
                if args.save:
                    if writer is None:
                        args.save.parent.mkdir(parents=True, exist_ok=True)
                        height, width = frame.image.shape[:2]
                        writer = cv2.VideoWriter(
                            str(args.save), cv2.VideoWriter_fourcc(*"mp4v"), video.fps, (width, height)
                        )
                        if not writer.isOpened():
                            raise SystemExit(f"could not write {args.save} (use a .mp4 file name)")
                    writer.write(frame.image)
                if args.show:
                    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
                    cv2.imshow(WINDOW, frame.image)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
            closing = camera.close()
            events += closing
            events_out.put(closing)
            for event in closing:
                print_event(event)
    except KeyboardInterrupt:
        pass
    finally:
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        events_out.close()

    if not frames:
        raise SystemExit("no frames were read")
    elapsed = time.perf_counter() - started
    print(f"frames        {frames}")
    print(f"whole loop    {frames / elapsed:.1f} FPS (reading, drawing and saving included)")
    for name, seconds in camera.times.seconds.items():
        print(f"{name:<13} {1000 * seconds / frames:.1f} ms/frame")
    by_type = ", ".join(f"{kind} {count}" for kind, count in Counter(vehicles.values()).most_common())
    print(f"vehicle IDs   {len(vehicles)} ({by_type or 'none'})")
    if models.plates:
        print_plates(seen_plates, config.plate_reader.min_confidence if config.plate_reader else 1.0, args.save_plates)
    if camera_config.gate:
        print(f"events        {len(events)}, {describe(events_out, config)}")
    if switch_log:
        switches = switch_log.find()
        print(f"ID switches   {len(switches)} likely")
        for s in switches:
            print(f"  frame {s.frame:<6}#{s.old_id} {s.old_type} -> #{s.new_id} {s.new_type}, {s.gap} frames apart")


def event_writer(config: Config, no_db: bool):
    """Events go to the database in a background thread; to the JSONL log without one."""
    log = resolve_path(config.events.log)
    if config.database is None or no_db:
        return JsonlWriter(log)
    try:
        from db.writer import DatabaseWriter
    except ImportError as error:
        print(f"database packages missing ({error.name}): events go to {config.events.log}")
        return JsonlWriter(log)
    db = config.database
    return DatabaseWriter(db.url, log, db.review_below, config.events.fuzzy_max_distance)


def describe(writer, config: Config) -> str:
    if hasattr(writer, "saved"):
        text = f"{writer.saved} saved to the database"
        return text + (f", {writer.fell_back} to {config.events.log} (database down)" if writer.fell_back else "")
    return f"logged to {config.events.log}"


def save_live_frame(path: Path, image) -> None:
    """Write then rename, so the API never serves a half-written file."""
    temporary = path.with_suffix(".tmp.jpg")
    small = cv2.resize(image, (960, round(image.shape[0] * 960 / image.shape[1]))) if image.shape[1] > 960 else image
    cv2.imwrite(str(temporary), small, [cv2.IMWRITE_JPEG_QUALITY, 80])
    try:
        temporary.replace(path)
    except PermissionError:  # Windows: the API or a virus scanner has the old frame open; try next time
        pass


def print_event(event: dict) -> None:
    dwell = f", stayed {event['dwell_seconds']} s" if event["dwell_seconds"] is not None else ""
    dwell += " (fuzzy plate match)" if event.get("fuzzy_match") else ""
    plate = event["plate"] or "unread plate"
    print(f"EVENT {event['timestamp']}  {event['direction']:<5} {plate:<11} {event['vehicle_type'] or ''}{dwell}")


def print_plates(plates: dict[int, PlateTrack], min_confidence: float, save_to: Path | None) -> None:
    kept = {i: p for i, p in plates.items() if p.valid and p.best_confidence >= min_confidence}
    on_vehicles = {p.vehicle_id for p in plates.values() if p.vehicle_id}
    read = {p.vehicle_id for p in kept.values() if p.vehicle_id}
    print(f"plate IDs     {len(plates)}, {sum(p.vehicle_id is None for p in plates.values())} without a detected vehicle")
    print(f"vehicles      {len(on_vehicles)} with a plate found, {len(read)} with a plate read")
    print(f"junk plates   {len(plates) - len(kept)} dropped (no valid format, or confidence never {min_confidence:.0%})")
    if save_to:
        save_to.mkdir(parents=True, exist_ok=True)
    for p in plates.values():
        if not p.result:
            continue
        status = "kept" if p.id in kept else "dropped"
        vehicle = f"vehicle #{p.vehicle_id}" if p.vehicle_id else "no vehicle"
        print(f"  {p.result.text:<12}{p.result.confidence:4.0%}  {len(p.readings)} reads  {vehicle:<12} {status}")
        if save_to and p.crop is not None:
            cv2.imwrite(str(save_to / f"P{p.id}_{p.result.text}_{p.result.confidence:.2f}_{status}.jpg"), p.crop)


if __name__ == "__main__":
    main()
