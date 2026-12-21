"""The browser and Python versions must measure faces the same way.

tests/fixtures/face_metrics_parity.json holds inputs and the Python results
(see scripts/make_parity_fixtures.py). This file checks Python still matches
them; tests/js/face_metrics.test.js checks the JavaScript port against the
same numbers, and test_dashboard_js.py runs that from pytest when Node is
installed.
"""
import json
import math
import os

import cv2
import numpy as np
import pytest

from src.preprocessing.landmark_extractor import (
    compute_ear, compute_mar, eye_mouth_ratios, frame_brightness,
    head_pose_from_matrix, rotation_to_euler, tracking_confidence, wrap_angle)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, 'tests', 'fixtures', 'face_metrics_parity.json')) as f:
    FIXTURES = json.load(f)

TOL = 1e-9


def test_ratios_match_fixture():
    for case in FIXTURES['ratios']:
        pts = np.array(case['points'])
        assert compute_ear(pts) == pytest.approx(case['expected'], abs=TOL)
        assert compute_mar(pts) == pytest.approx(case['expected'], abs=TOL)


def test_rotations_match_fixture():
    for case in FIXTURES['rotations']:
        assert rotation_to_euler(np.array(case['matrix'])) == pytest.approx(case['expected'], abs=TOL)


def test_transforms_match_fixture():
    for case in FIXTURES['transforms']:
        assert head_pose_from_matrix(case['data']) == pytest.approx(case['expected'], abs=TOL)


def test_confidence_matches_fixture():
    for case in FIXTURES['confidence']:
        assert tracking_confidence(*case['args']) == case['expected']


def test_brightness_matches_fixture():
    for case in FIXTURES['brightness']:
        rgba = np.array(case['rgba'], dtype=np.uint8).reshape(-1, 1, 4)
        bgr = np.ascontiguousarray(rgba[:, :, [2, 1, 0]])
        assert frame_brightness(bgr) == pytest.approx(case['expected'], abs=TOL)


def test_faces_match_fixture():
    for case in FIXTURES['faces']:
        faces = [np.array(f) for f in case['faces']]
        widths = [f[:, 0].max() - f[:, 0].min() for f in faces]
        best = int(np.argmax(widths))
        expected = case['expected']
        ear_l, ear_r, mar = eye_mouth_ratios(faces[best], case['width'], case['height'])
        assert (ear_l, ear_r, mar) == pytest.approx(
            (expected['ear_left'], expected['ear_right'], expected['mar']), abs=TOL), case['name']
        pose = head_pose_from_matrix(case['matrices'][best])
        assert pose == pytest.approx((expected['pitch'], expected['yaw'], expected['roll']), abs=TOL)


def test_rotation_to_euler_matches_opencv():
    """The plain-math formula gives what cv2.decomposeProjectionMatrix gave before."""
    rng = np.random.default_rng(0)
    for i in range(500):
        rvec = rng.normal(size=3) * rng.uniform(0, 1.5)
        if i % 2:
            rvec = rvec + np.array([math.pi, 0, 0])
        rot, _ = cv2.Rodrigues(rvec)
        pose = np.hstack((rot, rng.normal(size=(3, 1)) * 100))
        euler = cv2.decomposeProjectionMatrix(pose)[6].flatten()
        expected = [wrap_angle(float(a)) for a in euler]
        assert rotation_to_euler(rot) == pytest.approx(expected, abs=1e-6)


def test_matrix_pose_signs_follow_opencv_convention():
    """A head turned and tilted by known angles reads back with the same signs."""
    def mediapipe_transform(pitch, yaw, roll):
        p, y, r = np.radians([pitch, yaw, roll])
        rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
        ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
        rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
        cv_rot = rz @ ry @ rx
        m = np.eye(4)
        m[:3, :3] = np.diag([1.0, -1.0, -1.0]) @ cv_rot  # back to MediaPipe's camera
        return m.T.flatten().tolist()

    assert head_pose_from_matrix(mediapipe_transform(0, 0, 0)) == pytest.approx((0, 0, 0), abs=1e-9)
    assert head_pose_from_matrix(mediapipe_transform(10, -25, 5)) == pytest.approx((10, -25, 5), abs=1e-9)
