# Smart Vehicle Monitoring System

Detects vehicles at the gates of a commercial building, reads their number plates and logs each entry and exit.

**Status:** Phase 7 complete. The vehicle and plate pipeline, database, API, dashboard, and evaluation notebooks are available.

This repository contains the source code, configuration templates, tests, and evaluation notebooks. Keep credentials in `.env` and store recordings, training data, model weights, and generated reports locally. The setup and training sections below explain how to obtain the assets and produce the checkpoints.

## Quick demo

Start Docker Desktop and set up the Python environment and model weights below. Place your gate recording at `data/videos/archive_gate.mp4` or set `ARCHIVE_GATE_SOURCE` in `.env` to its path. The roadside camera uses `data/videos/roadside_test.mp4` or `ROADSIDE_TEST_SOURCE`. When using different footage, adjust the configured gate line and mask, and remove or update `max_frames` for the new recording. The archive demo's frame limit skips its end card.

```powershell
scripts\demo.bat
```

It creates `.env` with random passwords (first run only), starts PostgreSQL, the API and the dashboard in Docker,
imports `data/events.jsonl`, opens the dashboard and runs the pipeline on the `archive_gate` camera.

| What | Where |
| --- | --- |
| Dashboard | http://localhost:8501 (log in as `admin` or `viewer`; passwords in `.env`) |
| API docs | http://localhost:8000/docs |
| Stop | `docker compose down` (add `-v` to delete the database) |

## Setup (Windows, Python 3.12)

```powershell
uv venv --python 3.12 .venv
.venv\Scripts\activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # NVIDIA GPU
# No GPU: use https://download.pytorch.org/whl/cpu instead
uv pip install -r requirements.txt
python scripts/download_assets.py      # Bangalore sample videos, base detector weights and fonts
```

The full plate pipeline uses `models/plate_yolo26n.pt` and `models/trocr_plates/`. If the trained artifacts are missing, use the training steps below to produce them. The asset downloader supplies the base detectors and sample videos.

## Run

```powershell
python -m pipeline.run --show                                # sample video, YOLO26
python -m pipeline.run --show --model yolo11s-uvh26          # adds auto-rickshaws
python -m pipeline.run --save outputs/demo.mp4               # write an annotated video
python -m pipeline.run --show --source 0                     # webcam
python -m pipeline.run --id-switches                         # list likely tracking errors
python -m pipeline.run --camera archive_gate --show          # gate demo: ENTRY/EXIT events
python -m pipeline.run --show --device cpu --model yolo26n-coco
pytest
```

Cameras, models and thresholds are set in `config/config.yaml`.

## Use your own gate footage

No code changes are needed.

**To run on it:** copy the video to `data/videos/` and add it to `config/config.yaml`, then run `python -m pipeline.run --camera my_gate --show`.

```yaml
cameras:
  my_gate:
    source: data/videos/my_gate.mp4     # or an RTSP URL
    plate_region: [0.2, 0.3, 0.8, 1]    # optional: only look for plates in your lane
    gate:                               # optional: log ENTRY/EXIT events
      line: [[0, 0.6], [1, 0.6]]        # ends of the virtual line, as fractions of the frame
      inside: [0.5, 0.95]               # a point on the building side
```

**To measure accuracy on it:**

1. Save one frame every 1-2 seconds and draw a box around each plate in Roboflow or CVAT.
2. Export in YOLO format to `data/raw/my_gate/`, so that it contains `images/` and `labels/`.
3. To test plate reading too, add `data/raw/my_gate/plates.csv` with the columns `image,x_min,y_min,x_max,y_max,plate_text`. It replaces the label files, so list every plate.
4. Run `python -m training.prepare_data`, then `python -m training.train_plate_detector --evaluate`.

## Train the plate detector

Download the datasets below into `data/raw/`, one folder each, named as in `config/training.yaml`. Then:

```powershell
python -m training.prepare_data
python -m training.train_plate_detector        # results: outputs/plate_detector_results.md
```

| Dataset | Used for | Licence |
| --- | --- | --- |
| [NPDS](https://data.mendeley.com/datasets/sxrnr7hwtk/1) | Plate detection | CC BY 4.0 |
| [Indian vehicle license plate dataset](https://www.kaggle.com/datasets/saisirishan/indian-vehicle-dataset) | Plate detection and reading | CC BY-NC-ND 4.0 |
| [Indian Truck License Plates sample](https://www.kaggle.com/datasets/witvixsystem/indian-truck-license-plates-sample) | Detection test, plate reading | CC BY-NC 4.0 |

NPDS's published splits put copies of the same photo in train and test. `prepare_data` ignores them and keeps each photo's copies together.

### Plate detector results

Plates found by the full pipeline on photos it was not trained on, as `pipeline.run` does it:

| Test set | Vehicle close-ups only | Plus the full frame | With the size and shape filters |
| --- | --- | --- | --- |
| Indian vehicles (282 photos) | 88.8%* | 98.9% | 92.6% |
| Trucks at yard gates, 43% at night (470 photos) | 41.1% | 78.1% | 77.2% |

*Measured on 286 photos, before 4 leaked ones were removed.

The filters drop plates under 60 pixels wide, which are too small to read. Of the plates that pass the filters, 98.9% and 77.9% are found.

Known failures: small plates on decorated trucks at night, and bus adverts or windscreens mistaken for plates when vehicles are far away.

NPDS is not used for testing. It repeats the same cars under different file names, so its scores would be too high.

## Train the plate reader

TrOCR is fine-tuned on the plate crops that `prepare_data` creates, about 1 hour on an RTX 3050.

```powershell
python -m training.train_trocr
python -m training.train_trocr --pretrained     # the original TrOCR, for comparison
python -m training.evaluate_ocr                 # results: outputs/ocr_results.md
```

EasyOCR and PaddleOCR replace the project's OpenCV, so they need their own environment:

```powershell
uv venv --python 3.12 .venv-ocr-baselines
uv pip install --python .venv-ocr-baselines torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv-ocr-baselines easyocr paddlepaddle paddleocr
.venv-ocr-baselines\Scripts\python -m training.ocr_baselines
```

Results on 360 real plate crops whose plate numbers are not in the training data:

| Reader | Whole plate right | CER |
| --- | --- | --- |
| **TrOCR, fine-tuned** | **90.6%** | **2.2%** |
| PaddleOCR | 73.6% | 7.6% |
| TrOCR, original | 31.4% | 38.8% |
| EasyOCR | 18.6% | 27.3% |

Known failures: white-on-red plates, strong blur, and look-alike characters (0/6, 1/7). There are no real BH-series plates in the data, so BH reading is only tested on generated ones.

## Entry and exit events

Each camera can have a gate: a line plus a point on the building side, or an inside polygon (`config/config.yaml`).
A vehicle that crosses it towards the inside is an ENTRY, the other way an EXIT. The crossing point is the bottom of the vehicle box, where it meets the ground.
A small dead zone around the line stops a vehicle that stops on it from logging repeated crossings.

Each plate is read every few frames. The readings are corrected for look-alike characters where the Indian plate format requires it (O/0, I/1, B/8, S/5, Z/2, G/6), then combined by a confidence-weighted vote per character.
Plates whose result is not a valid format, or that were never read with 50% confidence, are dropped as junk.

Close-up reads count for more: each reading is weighted by its confidence times its crop width relative to the plate's largest crop.

An EXIT is paired with the open ENTRY of the same plate on the same camera, which gives `dwell_seconds`.
If no ENTRY has exactly that plate, the closest one within `events.fuzzy_max_distance` characters (default 1) is used,
and the visit is marked `fuzzy_match`, as one of the two reads is probably wrong.

`cameras.<name>.mask` blacks out parts of the frame before detection, e.g. a text overlay that looks like a plate.

## Database, API and dashboard

```
 GPU pipeline (host) --batched, background thread--> PostgreSQL <-- FastAPI <-- Streamlit dashboard
        |  database down?                               (Docker)    (Docker)       (Docker)
        +--> data/events.jsonl  --python -m db.import_jsonl-->
```

- Tables: `cameras`, `vehicle_events`, `visits`, `watchlist`, `users` (`db/models.py`, migrations in `alembic/`).
  An event `needs_review` when its plate is unread or below `database.review_below` confidence (0.8).
- The pipeline writes events from a background thread in batches, so the frame rate does not drop.
  If PostgreSQL is unreachable, the batch goes to `data/events.jsonl`; `python -m db.import_jsonl` imports it later and skips events already stored.
  `--no-db` writes only the JSONL log.
- Roles: `admin` corrects plates and edits the watchlist; `viewer` can only look. Logins use JWT (8 hours).
  A correction updates the associated visit. Correcting an unread event can complete a visit, and a formerly fuzzy pair becomes exact when both plate readings agree.
- Privacy: events and snapshots older than `database.retention_days` (30) are deleted by the API once a day,
  or by hand with `python -m db.retention`. Ports listen on this computer only (127.0.0.1).
- Events whose plate is on the watchlist get `watchlist_hit` and the reason, and the dashboard highlights them.

| Endpoint | |
| --- | --- |
| `POST /auth/token` | log in (form: username, password) |
| `GET /events` | filters: `plate` (part), `start`, `end`, `direction`, `camera`, `needs_review`, `watchlist_hit`, `limit`, `offset` |
| `GET /events/{id}`, `PATCH /events/{id}` | one event; admin corrects the plate (the OCR text is kept in `original_plate`) |
| `GET /visits` | entry/exit pairs with dwell time; `open=true` for vehicles still inside |
| `GET /stats/daily?date=` | vehicles per hour, peak hour, entries and exits, vehicle types, average stay |
| `GET/POST/PUT/DELETE /watchlist` | watchlist (writes: admin) |
| `GET /live` | Server-Sent Events, one per new vehicle event (`?token=` for browsers) |
| `GET /live/frame/{camera}`, `GET /snapshots/{path}` | latest annotated frame, event snapshots |

Without the demo script:

```powershell
docker compose up -d --build                     # db + api + dashboard
python -m db.import_jsonl                        # optional: old JSONL events
python -m pipeline.run --camera archive_gate     # writes to the database on localhost:5432
pytest tests/test_api.py                         # API tests on SQLite, no Docker needed
```

After changing `db/models.py`: `alembic revision --autogenerate -m "what changed"`, then `alembic upgrade head`.

## Evaluation and validation

Open the notebooks from the project root using the project's Python environment. Install `ipykernel` into that environment if your notebook editor needs it.

| Notebook | Includes |
| --- | --- |
| [Model evaluation](notebooks/model_evaluation.ipynb) | Held-out detector results, OCR accuracy and character error rate by layout, split checks, and representative failures |
| [System validation](notebooks/system_validation.ipynb) | Per-stage GPU timings, database write timings, a read-only database audit, and steps to verify a gate replay |

The model notebook reads saved reports and predictions. Follow the training and evaluation commands above if those files are missing. To collect fresh pipeline timings:

```powershell
python -m training.benchmark_speed --camera archive_gate --frames 600 --db --out outputs/benchmark/phase7_speed.jsonl
python -m training.benchmark_speed --camera gate1 --frames 600 --out outputs/benchmark/phase7_speed.jsonl
```

The benchmark appends one result per run. Database timing uses a separate transaction that rolls back and excludes connection setup and commit.

On the RTX 3050 Laptop GPU, 600 timed frames with YOLO26s and ByteTrack ran at **10.5 FPS** on `archive_gate` and **12.0 FPS** on `gate1`, with display and video encoding disabled. Plate detection took 66.1 and 53.1 ms per frame, respectively. The gate run emitted two events and took 14.8 ms per event to store in local PostgreSQL.

## Layout

| Folder | Purpose |
| --- | --- |
| `pipeline/` | Configuration, video input, main loop |
| `detection/` | Vehicle and plate detectors |
| `tracking/` | One ID per vehicle |
| `training/` | Dataset preparation and training |
| `ocr/` | Plate reading and plate formats |
| `db/` | Tables, event storage, JSONL import, retention |
| `api/` | FastAPI app and login |
| `dashboard/` | Streamlit dashboard |
| `alembic/` | Database migrations |
| `notebooks/` | Model evaluation and system validation |
| `scripts/`, `tests/` | Asset download, automated tests |

## Credits

- Sample videos: [Banashankari traffic circle 01](https://commons.wikimedia.org/wiki/File:Banashankari_traffic_circle,_Banashankari,_Bangalore_(2024)_01.ogg) and [02](https://commons.wikimedia.org/wiki/File:Banashankari_traffic_circle,_Banashankari,_Bangalore_(2024)_02.ogg) by Gpkp, CC BY-SA 4.0.
- `yolo11s-uvh26` weights: [UVH-26](https://huggingface.co/iisc-aim/UVH-26), AIM @ IISc, Apache 2.0. Cite [arXiv:2511.02563](https://arxiv.org/abs/2511.02563).
- YOLO26: [Ultralytics](https://github.com/ultralytics/ultralytics), AGPL-3.0.
