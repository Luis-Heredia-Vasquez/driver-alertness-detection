// Run with: node --test tests/js/*.test.js (or make test-js)
const test = require('node:test');
const assert = require('node:assert/strict');
const { SessionRecorder, formatDuration } = require('../../static/js/session_report.js');

const stats = (fatigue, perclos = 0.1, blinkRate = 15) => ({ fatigue, perclos, blinkRate, fatigueLevel: 'low' });

function sampleSession() {
    const r = new SessionRecorder(0);
    r.record({ status: 'normal', message: 'ok', stats: stats(10), events: [{ type: 'blink', t: 1000, duration: 120, slow: false }] }, 1000);
    r.record({ status: 'drowsy', message: 'DROWSY - Head nod', stats: stats(30), events: [{ type: 'nod', t: 6000 }] }, 6000);
    r.record({ status: 'drowsy', message: 'DROWSY - Head nod', stats: stats(35), events: [] }, 7000);
    r.record({ status: 'microsleep', message: 'MICROSLEEP', stats: stats(70, 0.3, 25), events: [{ type: 'microsleep', t: 11000 }, { type: 'blink', t: 11000, duration: 350, slow: true }] }, 11000);
    r.record({ status: 'normal', message: 'ok', stats: stats(50, 0.2, null), events: [{ type: 'yawn', t: 16000 }] }, 16000);
    return r;
}

test('counts each warning once when it starts', () => {
    const s = sampleSession().summary();
    assert.equal(s.warnings, 2);
    assert.deepEqual(s.byStatus, { drowsy: 1, microsleep: 1 });
});

test('summarises events and samples', () => {
    const s = sampleSession().summary();
    assert.equal(s.durationMs, 16000);
    assert.equal(s.blinks, 2);
    assert.equal(s.slowBlinks, 1);
    assert.equal(s.nods, 1);
    assert.equal(s.yawns, 1);
    assert.equal(s.microsleeps, 1);
    assert.equal(s.maxFatigue, 70);
    assert.ok(Math.abs(s.avgBlinkRate - 55 / 3) < 1e-9);   // the null rate is skipped
    assert.ok(Math.abs(s.avgPerclos - 0.175) < 1e-9);
});

test('samples at most every 5 s', () => {
    assert.equal(sampleSession().samples.length, 4);   // 1 s, 6 s, 11 s, 16 s
});

test('an empty session has no averages', () => {
    const s = new SessionRecorder(0).summary();
    assert.equal(s.avgPerclos, null);
    assert.equal(s.maxFatigue, null);
});

test('CSV has a header and rows in time order', () => {
    const lines = sampleSession().toCSV().trim().split('\n');
    assert.equal(lines[0], 'time_s,kind,detail,perclos,fatigue,blinks_per_min');
    const times = lines.slice(1).map(l => parseFloat(l.split(',')[0]));
    assert.deepEqual(times, [...times].sort((a, b) => a - b));
    assert.ok(lines.some(l => l.includes('blink,350 ms (slow)')));
    assert.ok(lines.some(l => l.startsWith('11.0,warning,microsleep: MICROSLEEP')));
});

test('timeline SVG draws the fatigue line and one bar per warning', () => {
    const svg = sampleSession().timelineSVG();
    assert.ok(svg.startsWith('<svg'));
    assert.equal((svg.match(/<polyline/g) || []).length, 1);
    assert.equal((svg.match(/<title>/g) || []).length, 2);
});

test('formatDuration', () => {
    assert.equal(formatDuration(65000), '1:05');
    assert.equal(formatDuration(0), '0:00');
});

test('the driver can mark the latest warning as wrong', () => {
    const r = sampleSession();
    const marked = r.markLastWarningWrong(12000);
    assert.equal(marked.status, 'microsleep');
    assert.equal(r.markLastWarningWrong(12000).status, 'drowsy');   // next one back
    assert.equal(r.markLastWarningWrong(12000), null);
    assert.equal(r.summary().markedWrong, 2);
    assert.ok(r.toCSV().includes('(marked wrong by driver)'));
});

test('only recent warnings can be marked wrong', () => {
    const r = sampleSession();
    assert.equal(r.markLastWarningWrong(11000 + 61000), null);
});

test('summary text lists the numbers and says no video was recorded', () => {
    const text = sampleSession().summaryText(new Date(0));
    assert.match(text, /Warnings: 2/);
    assert.match(text, /Microsleeps: 1/);
    assert.match(text, /No video was recorded/);
});
