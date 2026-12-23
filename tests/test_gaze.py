import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from gaze_logger import append_gaze_data, init_csv
from gaze_tracker_utils import classify_gaze, compute_actual_eye_gaze


def fake_landmarks(iris_x=0.5, iris_y=0.5):
    landmarks = [(0.0, 0.0)] * 478
    landmarks[33] = (0.4, 0.5)    # coin extérieur
    landmarks[133] = (0.6, 0.5)   # coin intérieur
    landmarks[468] = (iris_x, iris_y)
    return landmarks


def test_gaze_center():
    center, gaze = compute_actual_eye_gaze(fake_landmarks(0.5))
    assert abs(center[0] - 0.5) < 1e-9
    assert abs(gaze[0]) < 1e-9
    assert classify_gaze(gaze[0]) == "Center"


def test_gaze_left_and_right():
    _, gaze_left = compute_actual_eye_gaze(fake_landmarks(0.44))
    _, gaze_right = compute_actual_eye_gaze(fake_landmarks(0.56))
    assert classify_gaze(gaze_left[0]) == "Left"
    assert classify_gaze(gaze_right[0]) == "Right"


def test_csv_logger(tmp_path):
    path = str(tmp_path / "gaze.csv")
    init_csv(path)
    assert append_gaze_data(path, 0, -0.05, -0.03, "Center") is False
    assert append_gaze_data(path, 12, -0.01, -0.02, "Center") is True
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    assert [r["Frame"] for r in rows] == ["0", "12"]
    assert rows[1]["Fixation"] == "True"
