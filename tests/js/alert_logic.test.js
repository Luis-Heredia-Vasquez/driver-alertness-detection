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

test('counts blinks and reports a blink rate after 20 s', () => {
    const { feed, open, closed, calibrate } = makeMonitor();
    calibrate();
    let r;
    for (let i = 0; i < 4; i++) {
        feed(closed, 1);              // 100 ms blink
        r = feed(open, 39);           // one blink every 4 s
    }
    assert.equal(r.stats.blinkRate, null, 'not enough data yet');
    for (let i = 0; i < 6; i++) {
        feed(closed, 1);
        r = feed(open, 39);
    }
    assert.ok(Math.abs(r.stats.blinkRate - 15) < 1.5, `rate ${r.stats.blinkRate}`);
    assert.equal(r.stats.slowBlinkRatio, 0);
    assert.equal(r.status, 'normal');
});

test('slow blinks are counted separately', () => {
    const { feed, open, closed, calibrate } = makeMonitor();
    calibrate();
    let r;
    for (let i = 0; i < 8; i++) {
        feed(closed, 4);              // 400 ms: slow, but short of the 500 ms alert
        r = feed(open, 26);
    }
    assert.equal(r.stats.slowBlinkRatio, 1);
});

test('a long closure and a microsleep are recorded once each', () => {
    const { monitor, feed, open, closed, calibrate } = makeMonitor();
    calibrate();
    feed(closed, 20);
    feed(open);
    const types = monitor.events.map(e => e.type);
    assert.deepEqual(types, ['long_closure', 'microsleep']);
});

test('a quick head drop is a nod; two nods in a minute are an alert', () => {
    const { feed, open, calibrate } = makeMonitor();
    calibrate();
    feed({ ...open, pitch: 30 }, 6);              // head drops for 0.6 s
    let r = feed(open);
    assert.equal(r.status, 'drowsy');
    assert.equal(r.message, 'DROWSY - Head nod');
    assert.deepEqual(r.events.map(e => e.type), ['nod']);
    feed(open, 50);
    feed({ ...open, pitch: 30 }, 6);
    r = feed(open);
    assert.equal(r.status, 'alert');
    assert.equal(r.stats.nods, 2);
});

test('looking down for 2 s is a distraction, not a nod', () => {
    const { monitor, feed, open, calibrate } = makeMonitor();
    calibrate();
    assert.equal(feed({ ...open, pitch: 22 }, 10).status, 'normal');
    const r = feed({ ...open, pitch: 22 }, 15);
    assert.equal(r.status, 'distracted');
    assert.equal(r.message, 'LOOKING DOWN - Eyes on the road');
    feed(open);
    assert.equal(monitor.events.filter(e => e.type === 'nod').length, 0);
});

test('looking up is not treated as looking down', () => {
    const { feed, open, calibrate } = makeMonitor();
    calibrate();
    assert.equal(feed({ ...open, pitch: -22 }, 30).status, 'normal');
});

test('each long yawn is counted once', () => {
    const { feed, open, calibrate } = makeMonitor();
    calibrate();
    feed({ ...open, mar: 0.7 }, 30);
    const r = feed(open);
    assert.equal(r.stats.yawns, 1);
});

test('fatigue score combines signals and is smoothed over time', () => {
    const { feed, open, closed, calibrate } = makeMonitor();
    calibrate();
    let r = feed(open, 10);
    assert.equal(Math.round(r.stats.fatigue), 0);
    assert.equal(r.stats.fatigueLevel, 'low');
    for (let i = 0; i < 6; i++) {             // yawns, nods and long closures pile up
        feed({ ...open, mar: 0.7 }, 16);
        feed({ ...open, pitch: 30 }, 5);
        feed(open, 2);
        feed(closed, 8);
        for (let k = 0; k < 10; k++) {        // slow, frequent blinks
            feed(closed, 4);
            r = feed(open, 6);
        }
    }
    assert.ok(r.stats.fatigue >= 60, `fatigue ${r.stats.fatigue}`);
    assert.equal(r.stats.fatigueLevel, 'high');
    assert.equal(r.status, 'drowsy');
});

test('a high fatigue score alone makes the status drowsy', () => {
    const { feed, open, calibrate } = makeMonitor({ fatigueDrowsy: 10 });
    calibrate();
    feed({ ...open, pitch: 30 }, 5);
    feed(open, 50);
    feed({ ...open, pitch: 30 }, 5);
    const r = feed(open, 200);                // nod warnings are over, score stays up
    assert.equal(r.stats.nods, 2);
    assert.equal(r.status, 'drowsy');
    assert.ok(r.message.startsWith('DROWSY - Fatigue score'), r.message);
});

test('fatigueScore weights add up to 100', () => {
    const { fatigueScore } = require('../../static/js/alert_logic.js');
    const max = fatigueScore({ perclos: 1, blinkRate: 60, slowBlinkRatio: 1, yawns: 5, nods: 5, longClosures: 5, microsleeps: 5 });
    assert.ok(Math.abs(max - 100) < 1e-9);
    const none = fatigueScore({ perclos: 0, blinkRate: null, slowBlinkRatio: null, yawns: 0, nods: 0, longClosures: 0, microsleeps: 0 });
    assert.equal(none, 0);
});

test('suggests a break when fatigue is high or after a microsleep', () => {
    const { suggestAction } = require('../../static/js/alert_logic.js');
    const base = { microsleeps: 0, fatigueLevel: 'low' };
    assert.equal(suggestAction(null), null);
    assert.equal(suggestAction(base), null);
    assert.match(suggestAction({ ...base, fatigueLevel: 'moderate' }), /Plan a break/);
    assert.match(suggestAction({ ...base, fatigueLevel: 'high' }), /Stop somewhere safe/);
    assert.match(suggestAction({ ...base, microsleeps: 1 }), /Stop somewhere safe/);
});

test('a microsleep leads to a stop suggestion in the result', () => {
    const { feed, open, closed, calibrate } = makeMonitor();
    calibrate();
    feed(closed, 20);
    const r = feed(open);
    assert.match(r.suggestion, /Stop somewhere safe/);
});
