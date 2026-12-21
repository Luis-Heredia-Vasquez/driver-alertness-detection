"""Tests for head pose angle folding, brightness and the tracking confidence score."""
import numpy as np
import pytest

cv2 = pytest.importorskip('cv2')

from src.preprocessing.landmark_extractor import (  # noqa: E402
    frame_brightness, tracking_confidence, wrap_angle)


class TestWrapAngle:
    @pytest.mark.parametrize('angle, expected', [
        (0.0, 0.0), (45.0, 45.0), (-45.0, -45.0),
        (170.0, -10.0), (-170.0, 10.0), (180.0, 0.0), (90.0, 90.0),
    ])
    def test_folds_into_plus_minus_90(self, angle, expected):
        assert wrap_angle(angle) == pytest.approx(expected)

    def test_flipped_frontal_face_reads_near_zero(self):
        # decomposeProjectionMatrix can report a frontal face as pitch -159, roll 175
        assert abs(wrap_angle(-159.4)) < 25
        assert abs(wrap_angle(174.9)) < 10


class TestFrameBrightness:
    def test_black_and_white(self):
        assert frame_brightness(np.zeros((10, 10, 3), np.uint8)) == 0.0
        assert frame_brightness(np.full((10, 10, 3), 255, np.uint8)) == pytest.approx(255.0)

    def test_grayscale_and_empty(self):
        assert frame_brightness(np.full((10, 10), 100, np.uint8)) == pytest.approx(100.0)
        assert frame_brightness(np.zeros((0, 0, 3), np.uint8)) == 0.0


class TestTrackingConfidence:
    def test_no_face_is_zero(self):
        assert tracking_confidence(False, 0.3, 0, 0, 120) == 0.0

    def test_close_frontal_well_lit_face_is_full(self):
        assert tracking_confidence(True, 0.3, 5, -5, 120) == 1.0

    def test_each_problem_lowers_confidence(self):
        good = tracking_confidence(True, 0.3, 0, 0, 120)
        assert tracking_confidence(True, 0.1, 0, 0, 120) < good       # far away
        assert tracking_confidence(True, 0.3, 35, 0, 120) < good      # turned
        assert tracking_confidence(True, 0.3, 0, 30, 120) < good      # looking down
        assert tracking_confidence(True, 0.3, 0, 0, 40) < good        # dim

    def test_extremes_are_zero(self):
        assert tracking_confidence(True, 0.3, 60, 0, 120) == 0.0
        assert tracking_confidence(True, 0.3, 0, 0, 10) == 0.0

    def test_stays_in_range(self):
        for width in (0.0, 0.1, 0.5, 1.0):
            for yaw in (-90, 0, 90):
                c = tracking_confidence(True, width, yaw, 0, 100)
                assert 0.0 <= c <= 1.0
