"""Fine-tunes YOLO26 to find number plates, then scores it on every test set.

Usage:
    python -m training.train_plate_detector                 train and evaluate
    python -m training.train_plate_detector --resume        continue an interrupted run
    python -m training.train_plate_detector --evaluate      only evaluate the saved model
"""

import argparse
import shutil

import yaml
from ultralytics import YOLO

from pipeline.config import PROJECT_ROOT, resolve_path
from training.prepare_data import DETECTION_DIR

RUN_DIR = PROJECT_ROOT / "runs" / "plate_detector"
WEIGHTS = PROJECT_ROOT / "models" / "plate_yolo26n.pt"
REPORT = PROJECT_ROOT / "outputs" / "plate_detector_results.md"


def train(settings: dict, workers: int, resume: bool) -> None:
    last = RUN_DIR / "weights" / "last.pt"
    if resume:
        YOLO(last).train(resume=True)
    else:
        YOLO(resolve_path(settings["base_weights"])).train(
            data=str(DETECTION_DIR / "data.yaml"),
            epochs=settings["epochs"],
            imgsz=settings["image_size"],
            batch=settings["batch"],
            patience=12,
            workers=workers,
            project=str(RUN_DIR.parent),
            name=RUN_DIR.name,
            exist_ok=True,
            degrees=5,
            perspective=0.0005,
            plots=True,
        )
    shutil.copy(RUN_DIR / "weights" / "best.pt", WEIGHTS)


def evaluate(settings: dict) -> None:
    data = yaml.safe_load((DETECTION_DIR / "data.yaml").read_text())
    model = YOLO(WEIGHTS)
    lines = [
        "| Test set | Images | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall |",
        "|---|---|---|---|---|---|",
    ]
    for image_list in sorted(DETECTION_DIR.glob("test_*.txt")):
        config = DETECTION_DIR / f"{image_list.stem}.yaml"
        config.write_text(yaml.safe_dump({**data, "test": image_list.name}))
        # nms=False is how the live pipeline runs the model.
        box = model.val(data=str(config), split="test", imgsz=settings["image_size"], nms=False, workers=0, plots=False).box
        count = len(image_list.read_text().splitlines())
        name = image_list.stem.removeprefix("test_")
        lines.append(f"| {name} | {count} | {box.map50:.3f} | {box.map:.3f} | {box.mp:.3f} | {box.mr:.3f} |")
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the number-plate detector.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--evaluate", action="store_true", help="skip training")
    parser.add_argument("--workers", type=int, default=2, help="data-loading processes; lower it if RAM is short")
    args = parser.parse_args()

    settings = yaml.safe_load((PROJECT_ROOT / "config" / "training.yaml").read_text(encoding="utf-8"))["plate_detector"]
    if not args.evaluate:
        train(settings, args.workers, args.resume)
    evaluate(settings)


if __name__ == "__main__":  # required: Windows data-loading workers re-import this file
    main()
