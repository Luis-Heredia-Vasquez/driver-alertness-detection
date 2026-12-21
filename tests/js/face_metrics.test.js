// Run with: node --test tests/js/*.test.js (or make test-js)
// The JavaScript port must give the same numbers as the Python pipeline for
// the inputs in tests/fixtures/face_metrics_parity.json.
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs');
const fm = require('../../static/js/face_metrics.js');

const fixtures = JSON.parse(fs.readFileSync(
    path.join(__dirname, '..', 'fixtures', 'face_metrics_parity.json'), 'utf8'));
const TOL = 1e-9;

function near(actual, expected, label) {
    assert.ok(Math.abs(actual - expected) <= TOL, `${label}: ${actual} != ${expected}`);
}

test('EAR and MAR match Python', () => {
    for (const c of fixtures.ratios) {
        near(fm.computeEar(c.points), c.expected, 'ear');
        near(fm.computeMar(c.points), c.expected, 'mar');
    }
});

test('rotation matrix to Euler angles matches Python', () => {
    for (const c of fixtures.rotations) {
        fm.rotationToEuler(c.matrix).forEach((v, i) => near(v, c.expected[i], 'angle'));
    }
});

test('head pose from the Face Landmarker matrix matches Python', () => {
    for (const c of fixtures.transforms) {
        fm.headPoseFromMatrix(c.data).forEach((v, i) => near(v, c.expected[i], 'pose'));
    }
});

test('tracking confidence matches Python', () => {
    for (const c of fixtures.confidence) {
        assert.equal(fm.trackingConfidence(...c.args), c.expected, JSON.stringify(c.args));
    }
});

test('brightness matches OpenCV grayscale', () => {
    for (const c of fixtures.brightness) {
        near(fm.frameBrightness(Uint8ClampedArray.from(c.rgba)), c.expected, 'brightness');
    }
});

test('whole-face metrics match Python', () => {
    const toPoints = face => face.map(([x, y, z]) => ({ x, y, z }));
    for (const c of fixtures.faces) {
        const result = {
            faceLandmarks: c.faces.map(toPoints),
            facialTransformationMatrixes: c.matrices.map(data => ({ rows: 4, columns: 4, data })),
        };
        const m = fm.faceMetrics(result, c.width, c.height, c.brightness);
        const e = c.expected;
        assert.equal(m.face_detected, true);
        for (const key of ['ear_left', 'ear_right', 'mar', 'pitch', 'yaw', 'roll']) {
            near(m[key], e[key], `${c.name} ${key}`);
        }
        for (const key of ['num_faces', 'confidence', 'brightness', 'low_light']) {
            assert.equal(m[key], e[key], `${c.name} ${key}`);
        }
        assert.deepEqual(m.landmarks_left_eye, e.landmarks_left_eye);
        assert.deepEqual(m.landmarks_right_eye, e.landmarks_right_eye);
    }
});

test('no face gives the empty schema', () => {
    const m = fm.faceMetrics({ faceLandmarks: [] }, 640, 480, 20);
    assert.equal(m.face_detected, false);
    assert.equal(m.num_faces, 0);
    assert.equal(m.confidence, 0);
    assert.equal(m.low_light, true);
    assert.equal(m.landmarks_available, true);
});
