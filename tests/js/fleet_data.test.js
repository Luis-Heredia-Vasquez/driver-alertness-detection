// Run with: node --test tests/js/*.test.js (or make test-js)
process.env.TZ = 'UTC';
const test = require('node:test');
const assert = require('node:assert/strict');
const f = require('../../static/js/fleet_data.js');

const NOW = Date.UTC(2026, 11, 21, 3, 30);   // 3:30 am

test('the demo fleet is the same every time for the same seed and time', () => {
    const a = f.makeDemoFleet({ now: NOW });
    const b = f.makeDemoFleet({ now: NOW });
    assert.deepEqual(a, b);
    assert.equal(a.length, 12);
});

test('no shift or event is in the future', () => {
    for (const d of f.makeDemoFleet({ now: NOW })) {
        for (const s of d.shifts) assert.ok(s.start < NOW && s.end <= NOW);
        for (const e of d.events) assert.ok(e.t <= NOW + 5 * 60000);
    }
});

test('the circadian factor peaks in the early morning', () => {
    assert.ok(f.circadianFactor(4) > 2.4);
    assert.ok(f.circadianFactor(4) > f.circadianFactor(15));
    assert.ok(f.circadianFactor(15) > f.circadianFactor(10));
    assert.ok(Math.abs(f.circadianFactor(10) - 1) < 0.01);
});

test('driving time leaves out the break', () => {
    const s = { start: 0, end: 10, breakStart: 4, breakEnd: 6 };
    assert.equal(f.drivingMs(s), 8);
    assert.equal(f.drivingMs(s, 3, 7), 2);
});

test('events per driving hour are higher at night than in the morning', () => {
    const { byHour } = f.fleetSummary(f.makeDemoFleet({ now: NOW, days: 28 }), NOW);
    const avg = hours => hours.reduce((s, h) => s + byHour[h].rate, 0) / hours.length;
    assert.ok(avg([2, 3, 4, 5]) > 1.5 * avg([9, 10, 11]));
});

test('ranking is sorted by score', () => {
    const { ranking } = f.fleetSummary(f.makeDemoFleet({ now: NOW }), NOW);
    for (let i = 1; i < ranking.length; i++) assert.ok(ranking[i - 1].score >= ranking[i].score);
});

test('a driver past 4.5 h without a break or with a microsleep needs a break', () => {
    const shift = { start: NOW - 5 * 3600000, end: NOW, breakStart: NOW + 1, breakEnd: NOW + 2 };
    const fleet = [
        { id: 'A', shiftType: 'night', shifts: [shift], events: [] },
        { id: 'B', shiftType: 'night', shifts: [{ ...shift, start: NOW - 3600000 }], events: [{ t: NOW - 60000, type: 'microsleep' }] },
        { id: 'C', shiftType: 'night', shifts: [{ ...shift, start: NOW - 3600000 }], events: [{ t: NOW - 60000, type: 'yawn' }] },
        { id: 'D', shiftType: 'day', shifts: [{ ...shift, end: NOW - 3600000 }], events: [] },
    ];
    const { needsBreak } = f.fleetSummary(fleet, NOW);
    assert.deepEqual(needsBreak.map(d => d.id).sort(), ['A', 'B']);
    assert.match(needsBreak.find(d => d.id === 'A').reasons[0], /5\.0 h without a break/);
});
