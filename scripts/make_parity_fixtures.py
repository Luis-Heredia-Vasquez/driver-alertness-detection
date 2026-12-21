"""Build tests/fixtures/face_metrics_parity.json.

The browser app (static/js/face_metrics.js) and the Python pipeline
(src/preprocessing/landmark_extractor.py) must compute EAR, MAR, head pose,
brightness and tracking confidence the same way. This script feeds a set of
inputs through the Python functions and stores inputs plus results. Then:

    tests/test_face_metrics_parity.py   checks Python still gives those results
    tests/js/face_metrics.test.js       checks JavaScript gives the same results

Usage:
    python scripts/make_parity_fixtures.py
"""
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.preprocessing.landmark_extractor import (  # noqa: E402
    LEFT_EYE_INDICES, RIGHT_EYE_INDICES, MOUTH_INDICES,
    compute_ear, eye_mouth_ratios, frame_brightness, head_pose_from_matrix,
    rotation_to_euler, tracking_confidence)

FIXTURES = os.path.join(ROOT, 'tests', 'fixtures')
SAMPLE = os.path.join(FIXTURES, 'face_landmarks_sample.json')
OUT = os.path.join(FIXTURES, 'face_metrics_parity.json')
LOW_LIGHT_BRIGHTNESS = 40.0


def rgba_brightness(rgba: np.ndarray) -> float:
    """frame_brightness() on an RGBA image, the format a browser canvas gives."""
    bgr = np.ascontiguousarray(rgba[:, :, [2, 1, 0]])
    return frame_brightness(bgr)


def python_face_metrics(faces, matrices, width, height, brightness):
    """What /predict would report, but with pose from the transformation matrix."""
    widths = [float(f[:, 0].max() - f[:, 0].min()) for f in faces]
    best = int(np.argmax(widths))
    lm = faces[best]
    ear_l, ear_r, mar = eye_mouth_ratios(lm, width, height)
    pitch, yaw, roll = head_pose_from_matrix(matrices[best])
    return {
        'ear_left': ear_l, 'ear_right': ear_r, 'mar': mar,
        'pitch': pitch, 'yaw': yaw, 'roll': roll,
        'num_faces': len(faces),
        'confidence': tracking_confidence(True, widths[best], yaw, pitch, brightness),
        'brightness': round(brightness, 1),
        'low_light': bool(brightness < LOW_LIGHT_BRIGHTNESS),
        'landmarks_left_eye': lm[LEFT_EYE_INDICES][:, :2].tolist(),
        'landmarks_right_eye': lm[RIGHT_EYE_INDICES][:, :2].tolist(),
    }


def close_eyes(lm, amount):
    """Pull the upper and lower eyelid points toward the eye's middle line."""
    out = lm.copy()
    for idx in (LEFT_EYE_INDICES, RIGHT_EYE_INDICES):
        mid_y = (lm[idx[0], 1] + lm[idx[3], 1]) / 2
        for i in (idx[1], idx[2], idx[4], idx[5]):
            out[i, 1] = mid_y + (lm[i, 1] - mid_y) * (1 - amount)
    return out


def open_mouth(lm, amount):
    out = lm.copy()
    for i in (MOUTH_INDICES[1], MOUTH_INDICES[2]):
        out[i, 1] -= amount
    for i in (MOUTH_INDICES[4], MOUTH_INDICES[5]):
        out[i, 1] += amount
    return out


def shrink(lm, factor, dx=0.0):
    out = lm.copy()
    center = lm[:, :2].mean(axis=0)
    out[:, :2] = (lm[:, :2] - center) * factor + center + np.array([dx, 0.0])
    return out


def transform(rvec, t=(0.0, 0.0, -45.0)):
    """MediaPipe style 4x4 transform (column-major list) for a rotation vector."""
    rot, _ = cv2.Rodrigues(np.asarray(rvec, dtype=float))
    m = np.eye(4)
    m[:3, :3] = rot
    m[:3, 3] = t
    return [round(float(v), 6) for v in m.T.flatten()]


def main():
    rng = np.random.default_rng(143)
    with open(SAMPLE) as f:
        sample = json.load(f)
    base = np.array(sample['landmarks'], dtype=float)
    base_matrix = sample['matrix']

    ratios = []
    for _ in range(20):
        pts = rng.uniform(0, 640, size=(6, 2)).round(3)
        ratios.append({'points': pts.tolist(), 'expected': compute_ear(pts)})
    flat = [[10, 5], [12, 3], [14, 3], [10, 5], [14, 7], [12, 7]]  # p1 == p4
    ratios.append({'points': flat, 'expected': compute_ear(np.array(flat))})

    rotations = []
    for i in range(30):
        rvec = rng.normal(size=3) * rng.uniform(0.0, 1.2)
        if i % 3 == 0:
            rvec = rvec + np.array([np.pi, 0.0, 0.0])  # the flipped solvePnP case
        rot, _ = cv2.Rodrigues(rvec)
        rotations.append({'matrix': rot.round(9).tolist(),
                          'expected': list(rotation_to_euler(rot.round(9)))})

    transforms = [{'data': base_matrix, 'expected': list(head_pose_from_matrix(base_matrix))}]
    for _ in range(15):
        data = transform(rng.normal(size=3) * 0.5)
        transforms.append({'data': data, 'expected': list(head_pose_from_matrix(data))})

    confidence = []
    for _ in range(40):
        args = [bool(rng.random() > 0.1), round(float(rng.uniform(0, 0.4)), 4),
                round(float(rng.uniform(-60, 60)), 3), round(float(rng.uniform(-50, 50)), 3),
                round(float(rng.uniform(0, 120)), 2)]
        confidence.append({'args': args, 'expected': tracking_confidence(*args)})

    brightness = []
    for shape, kind in [((6, 8), 'random'), ((12, 16), 'random'), ((4, 4), 'black'),
                        ((4, 4), 'white'), ((10, 10), 'dark')]:
        if kind == 'random':
            img = rng.integers(0, 256, size=(*shape, 3), dtype=np.uint8)
        elif kind == 'black':
            img = np.zeros((*shape, 3), dtype=np.uint8)
        elif kind == 'white':
            img = np.full((*shape, 3), 255, dtype=np.uint8)
        else:
            img = rng.integers(0, 60, size=(*shape, 3), dtype=np.uint8)
        rgba = np.concatenate([img, np.full((*shape, 1), 255, dtype=np.uint8)], axis=2)
        brightness.append({'rgba': rgba.flatten().tolist(), 'expected': rgba_brightness(rgba)})

    def r6(lm):
        return np.round(lm, 6)

    cases = [
        ('sample face', [r6(base)], [base_matrix], sample['width'], sample['height'], 120.0),
        ('eyes half closed, 640x480', [r6(close_eyes(base, 0.5))], [base_matrix], 640, 480, 95.0),
        ('eyes closed, 1280x720', [r6(close_eyes(base, 0.9))], [base_matrix], 1280, 720, 80.0),
        ('yawning', [r6(open_mouth(base, 0.03))], [base_matrix], 640, 480, 110.0),
        ('far away and dark', [r6(shrink(base, 0.3))], [transform([0.1, 0.2, 0.0])], 640, 480, 30.0),
        ('two faces, larger one second', [r6(shrink(base, 0.4, dx=0.2)), r6(base)],
         [transform([0.0, 0.6, 0.0]), base_matrix], 640, 480, 100.0),
        ('turned head', [r6(base)], [transform([0.0, 0.7, 0.1])], 320, 240, 100.0),
    ]
    faces = []
    for name, lms, matrices, width, height, bright in cases:
        faces.append({
            'name': name, 'width': width, 'height': height, 'brightness': bright,
            'faces': [lm.tolist() for lm in lms], 'matrices': matrices,
            'expected': python_face_metrics(lms, matrices, width, height, bright),
        })

    out = {
        'description': 'Inputs and Python results for the JS/Python parity tests. '
                       'Regenerate with: python scripts/make_parity_fixtures.py',
        'ratios': ratios, 'rotations': rotations, 'transforms': transforms,
        'confidence': confidence, 'brightness': brightness, 'faces': faces,
    }
    with open(OUT, 'w') as f:
        json.dump(out, f, separators=(',', ':'))
    print(f'wrote {OUT}')


if __name__ == '__main__':
    main()
