import pytest
from pydantic import ValidationError

from pipeline.config import load_config


def write(tmp_path, source="video.mp4", active="m", vehicle="car"):
    path = tmp_path / "config.yaml"
    path.write_text(
        f"""
cameras: {{gate: {{source: "{source}"}}}}
detector:
  active: {active}
  models: {{m: {{weights: m.pt, class_map: {{car: {vehicle}}}}}}}
"""
    )
    return path


def test_project_config_is_valid():
    assert load_config().cameras


def test_environment_variables_are_expanded(tmp_path, monkeypatch):
    monkeypatch.setenv("GATE_PASSWORD", "p#: x")
    config = load_config(write(tmp_path, source="rtsp://u:${GATE_PASSWORD}@cam"))
    assert config.cameras["gate"].source == "rtsp://u:p#: x@cam"


def test_missing_environment_variable_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="NOT_SET_ANYWHERE"):
        load_config(write(tmp_path, source="${NOT_SET_ANYWHERE}"))


@pytest.mark.parametrize("change", [{"active": "other"}, {"vehicle": "spaceship"}])
def test_invalid_detector_settings_are_rejected(tmp_path, change):
    with pytest.raises(ValidationError):
        load_config(write(tmp_path, **change))
