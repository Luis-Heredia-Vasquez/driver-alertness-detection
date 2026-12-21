// Run with: node --test tests/js/*.test.js (or make test-js)
const test = require('node:test');
const assert = require('node:assert/strict');
const { AlertMonitor } = require('../../static/js/alert_logic.js');

const FRAME_MS = 100;

// Small driver around AlertMonitor that advances a fake clock by one frame per sample
function makeMonitor(config) {
    const monitor = new AlertMonitor(config);
    let now = 0;
    const feed = (sample, frames = 1) => {
        let result;
        for (let i = 0; i < frames; i++) {
            result = monitor.update({ face_detected: true, confidence: 0.9, mar: 0.05, yaw: 0, pitch: 0, ...sample }, now);
            now += FRAME_MS;
        }
        return result;
    };
    const open = { ear_left: 0.22, ear_right: 0.26 };
    const closed = { ear_left: 0.08, ear_right: 0.09 };
    const calibrate = () => feed(open, 31);
    return { monitor, feed, open, closed, calibrate };
}

test('calibrates on the user\'s own open-eye EAR', () => {
    const { monitor, feed, open } = makeMonitor();
    assert.equal(feed(open, 5).status, 'calibrating');
    assert.equal(feed(open, 26).status, 'normal');
    assert.ok(monitor.calibrated);
    assert.ok(Math.abs(monitor.earThreshold - 0.24 * 0.7) < 1e-9);
});

test('waits for enough samples before finishing calibration', () => {
    const { monitor } = makeMonitor();
    monitor.update({ face_detected: true, ear_left: 0.25, ear_right: 0.25 }, 0);
    const r = monitor.update({ face_detected: true, ear_left: 0.25, ear_right: 0.25 }, 5000);
    assert.equal(r.status, 'calibrating');
});

test('clamps the threshold for unusually small or large eyes', () => {
    const small = makeMonitor();
    small.feed({ ear_left: 0.1, ear_right: 0.1 }, 31);
    assert.equal(small.monitor.earThreshold, 0.12);

    const large = makeMonitor();
    large.feed({ ear_left: 0.45, ear_right: 0.45 }, 31);
    assert.equal(large.monitor.earThreshold, 0.22);
});

test('glasses-level EAR values stay normal after calibration', () => {
    const { feed, calibrate } = makeMonitor();
    calibrate();
    assert.equal(feed({ ear_left: 0.187, ear_right: 0.272 }, 30).status, 'normal');
});

test('a normal blink does not raise an alert', () => {
    const { feed, open, closed, calibrate } = makeMonitor();
    calibrate();
    feed(closed, 2);
    assert.equal(feed(open).status, 'normal');
});

test('eyes closed escalates from alert to microsleep', () => {
    const { feed, closed, calibrate } = makeMonitor();
    calibrate();
    assert.equal(feed(closed, 7).status, 'alert');
    assert.equal(feed(closed, 10).status, 'microsleep');
});

test('frequent closures over 30 s mean drowsy', () => {
    const { feed, open, closed, calibrate } = makeMonitor();
    calibrate();
    let r;
    for (let i = 0; i < 20; i++) {
        feed(closed, 3);          // 0.3 s closures, each too short to alert
        r = feed(open, 7);
    }
    assert.equal(r.status, 'drowsy');
    assert.ok(r.perclos >= 0.2);
});

test('a long yawn means drowsy', () => {
    const { feed, open, calibrate } = makeMonitor();
    calibrate();
    assert.equal(feed({ ...open, mar: 0.7 }, 10).status, 'normal');
    assert.equal(feed({ ...open, mar: 0.7 }, 10).status, 'drowsy');
});

test('losing the face for 2 s warns the driver', () => {
    const { feed, calibrate } = makeMonitor();
    calibrate();
    assert.equal(feed({ face_detected: false }, 5).status, 'searching');
    assert.equal(feed({ face_detected: false }, 20).status, 'distracted');
});

test('no face before calibration does not alarm', () => {
    const { feed } = makeMonitor();
    assert.equal(feed({ face_detected: false }, 50).status, 'searching');
});

test('looking away from the calibrated head pose is detected', () => {
    const { feed, open, calibrate } = makeMonitor();
    calibrate();
    assert.equal(feed({ ...open, yaw: 40 }, 10).status, 'normal');
    assert.equal(feed({ ...open, yaw: 40 }, 15).status, 'distracted');
    assert.equal(feed(open).status, 'normal');
});

test('low-confidence frames do not count as closed eyes', () => {
    const { feed, closed, calibrate } = makeMonitor();
    calibrate();
    const r = feed({ ...closed, confidence: 0.1 }, 30);
    assert.equal(r.status, 'normal');
    assert.ok(r.notices.some(n => n.includes('Low tracking confidence')));
});

test('reports low light and extra faces as notices', () => {
    const { feed, open } = makeMonitor();
    const r = feed({ ...open, low_light: true, num_faces: 2 });
    assert.equal(r.notices.length, 2);
});

test('resetTimers clears an eyes-closed streak (e.g. after the tab was hidden)', () => {
    const { monitor, feed, open, closed, calibrate } = makeMonitor();
    calibrate();
    feed(closed, 6);
    monitor.resetTimers();
    assert.equal(feed(closed, 3).status, 'normal');
    assert.equal(feed(open).status, 'normal');
});

test('recalibrate starts over', () => {
    const { monitor, feed, open, calibrate } = makeMonitor();
    calibrate();
    monitor.recalibrate();
    assert.equal(feed(open).status, 'calibrating');
});

test('isAlarm marks the statuses that sound an alarm', () => {
    assert.ok(AlertMonitor.isAlarm('microsleep'));
    assert.ok(AlertMonitor.isAlarm('distracted'));
    assert.ok(!AlertMonitor.isAlarm('drowsy'));
});
