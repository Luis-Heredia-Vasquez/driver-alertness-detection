/**
 * Generated demo data and the numbers behind the fleet dashboard (fleet.html).
 *
 * Every driver and event here is made up. The generator follows patterns from
 * fatigue research so the dashboard has something realistic to show: more
 * events in the early morning (about 2 to 6 am), a smaller dip after lunch,
 * and more events the longer someone drives without a break.
 *
 * Only events are modelled (type and time), never video, because that is all
 * a fleet version of the app would need to send.
 */

const EVENT_TYPES = ['microsleep', 'long_closure', 'nod', 'yawn', 'distracted'];
const EVENT_WEIGHTS = { microsleep: 5, long_closure: 2, nod: 2, yawn: 1, distracted: 1 };
const EVENT_MIX = { microsleep: 0.04, long_closure: 0.16, nod: 0.12, yawn: 0.43, distracted: 0.25 };
const SHIFTS = {
    day: { start: 6, hours: 8 },
    evening: { start: 14, hours: 8 },
    night: { start: 22, hours: 8 },
    long: { start: 5, hours: 11 },
};
const MAX_HOURS_WITHOUT_BREAK = 4.5;   // the EU driving-time rule uses 4.5 h
// A driver can dispute an alert, but disputes never remove events or lower
// the score. Unusually many disputes are flagged so a person can look at them.
const DISPUTE_REVIEW_MIN = 5;          // disputes needed before a rate means anything
const DISPUTE_REVIEW_FACTOR = 3;       // flagged above 3 times the fleet's median rate...
const DISPUTE_REVIEW_FLOOR = 0.15;     // ...and above 15% of their alerts
const HOUR_MS = 3600000;

// Small seeded random generator so the demo is the same on every load
function mulberry32(seed) {
    let a = seed >>> 0;
    return () => {
        a = (a + 0x6D2B79F5) >>> 0;
        let t = a;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

/** Relative event rate by hour of day: 1 in the daytime, about 2.5 around 4 am. */
function circadianFactor(hour) {
    const bump = (center, width, height) => {
        const d = Math.min(Math.abs(hour - center), 24 - Math.abs(hour - center));
        return height * Math.exp(-(d * d) / (2 * width * width));
    };
    return 1 + bump(4, 1.5, 1.5) + bump(15, 1.2, 0.4);
}

function pickType(r) {
    let acc = 0;
    for (const type of EVENT_TYPES) {
        acc += EVENT_MIX[type];
        if (r < acc) return type;
    }
    return 'distracted';
}

/**
 * Build a demo fleet: drivers, their shifts (with breaks) and events, for the
 * `days` days up to `now`. Shifts that are still running stop at `now`.
 */
function makeDemoFleet({ seed = 143, now = Date.now(), days = 7, drivers = 12 } = {}) {
    const rand = mulberry32(seed);
    const types = ['day', 'day', 'day', 'evening', 'evening', 'night', 'night', 'long', 'day', 'night', 'evening', 'long'];
    const midnight = new Date(now);
    midnight.setHours(0, 0, 0, 0);
    const fleet = [];
    for (let d = 0; d < drivers; d++) {
        const shiftType = types[d % types.length];
        const shift = SHIFTS[shiftType];
        const personal = 0.7 + rand() * 0.8;      // some people tire faster than others
        // Most drivers dispute a few alerts; Driver 04 disputes far more, to show the review flag
        const disputeProb = d === 3 ? 0.35 : 0.02 + rand() * 0.06;
        const driver = { id: `Driver ${String(d + 1).padStart(2, '0')}`, shiftType, shifts: [], events: [] };
        for (let day = days; day >= 0; day--) {
            if (rand() < 0.15) continue;           // day off
            const start = midnight.getTime() - day * 24 * HOUR_MS
                + (shift.start + (rand() - 0.5)) * HOUR_MS;
            if (start >= now) continue;
            const breakAfter = 3 + rand() * 3;     // hours of driving before the break
            const breakMs = (0.25 + rand() * 0.5) * HOUR_MS;
            const end = Math.min(now, start + shift.hours * HOUR_MS + breakMs);
            const breakStart = start + breakAfter * HOUR_MS;
            const s = { start, end, breakStart, breakEnd: breakStart + breakMs };
            driver.shifts.push(s);
            // Walk the shift in 5-minute steps and draw events
            for (let t = start; t < end; t += 5 * 60000) {
                if (t >= s.breakStart && t < s.breakEnd) continue;
                const sinceBreak = (t < s.breakStart ? t - start : t - s.breakEnd) / HOUR_MS;
                const hour = new Date(t).getHours() + new Date(t).getMinutes() / 60;
                const rate = 0.9 * personal * circadianFactor(hour) * (1 + 0.15 * sinceBreak);   // per hour
                if (rand() < rate / 12) {
                    const type = pickType(rand());
                    const disputed = type !== 'microsleep' && rand() < disputeProb;
                    driver.events.push({ t: t + rand() * 5 * 60000, type, disputed });
                }
            }
        }
        fleet.push(driver);
    }
    return fleet;
}

/** Driving time in ms between a and b, leaving out the break. */
function drivingMs(shift, a = shift.start, b = shift.end) {
    const overlap = (x1, x2, y1, y2) => Math.max(0, Math.min(x2, y2) - Math.max(x1, y1));
    return overlap(a, b, shift.start, shift.end) - overlap(a, b, shift.breakStart, shift.breakEnd);
}

function weighted(events) {
    return events.reduce((sum, e) => sum + EVENT_WEIGHTS[e.type], 0);
}

/**
 * Everything the dashboard shows:
 * - ranking: drivers by weighted fatigue events per driving hour
 * - byHour: events per driving hour for each hour of the day (so night hours
 *   are not hidden by having fewer drivers on the road)
 * - needsBreak: drivers on shift now who have driven 4.5 h without a break or
 *   had a microsleep or several events in the last hour
 */
function fleetSummary(fleet, now) {
    const ranking = fleet.map(d => {
        const hours = d.shifts.reduce((sum, s) => sum + drivingMs(s), 0) / HOUR_MS;
        // Disputed events still count: the score uses every event
        const score = hours > 0 ? weighted(d.events) / hours : 0;
        const disputable = d.events.filter(e => e.type !== 'microsleep').length;
        const disputed = d.events.filter(e => e.disputed).length;
        return {
            id: d.id,
            shiftType: d.shiftType,
            hours,
            events: d.events.length,
            microsleeps: d.events.filter(e => e.type === 'microsleep').length,
            perHour: hours > 0 ? d.events.length / hours : 0,
            score,
            disputed,
            disputeRate: disputable > 0 ? disputed / disputable : 0,
            reviewDisputes: false,
        };
    }).sort((a, b) => b.score - a.score);

    const rates = ranking.map(r => r.disputeRate).sort((a, b) => a - b);
    const medianRate = rates.length ? rates[Math.floor(rates.length / 2)] : 0;
    for (const r of ranking) {
        r.reviewDisputes = r.disputed >= DISPUTE_REVIEW_MIN
            && r.disputeRate > Math.max(DISPUTE_REVIEW_FACTOR * medianRate, DISPUTE_REVIEW_FLOOR);
    }

    const exposure = new Array(24).fill(0);   // driving hours that fall in each hour of the day
    const counts = Array.from({ length: 24 }, () => Object.fromEntries(EVENT_TYPES.map(t => [t, 0])));
    for (const d of fleet) {
        for (const s of d.shifts) {
            for (let t = s.start; t < s.end; t += 5 * 60000) {
                const inBreak = t >= s.breakStart && t < s.breakEnd;
                if (!inBreak) exposure[new Date(t).getHours()] += Math.min(5 * 60000, s.end - t) / HOUR_MS;
            }
        }
        for (const e of d.events) counts[new Date(e.t).getHours()][e.type]++;
    }
    const byHour = counts.map((c, hour) => ({
        hour,
        exposure: exposure[hour],
        counts: c,
        rate: exposure[hour] > 0 ? EVENT_TYPES.reduce((sum, t) => sum + c[t], 0) / exposure[hour] : 0,
    }));

    const needsBreak = [];
    for (const d of fleet) {
        const s = d.shifts.find(x => x.start <= now && x.end >= now);
        if (!s) continue;
        const resume = s.breakEnd <= now ? s.breakEnd : s.start;
        const sinceBreak = (now - resume) / HOUR_MS;
        const lastHour = d.events.filter(e => e.t > now - HOUR_MS && e.t <= now);
        const reasons = [];
        if (lastHour.some(e => e.type === 'microsleep')) reasons.push('microsleep in the last hour');
        if (weighted(lastHour) >= 6) reasons.push(`${lastHour.length} fatigue events in the last hour`);
        if (sinceBreak >= MAX_HOURS_WITHOUT_BREAK) reasons.push(`${sinceBreak.toFixed(1)} h without a break`);
        if (reasons.length) needsBreak.push({ id: d.id, sinceBreak, reasons });
    }
    needsBreak.sort((a, b) => b.reasons.length - a.reasons.length || b.sinceBreak - a.sinceBreak);

    return { ranking, byHour, needsBreak, medianDisputeRate: medianRate };
}

if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
        makeDemoFleet, fleetSummary, circadianFactor, drivingMs, mulberry32,
        EVENT_TYPES, EVENT_WEIGHTS, MAX_HOURS_WITHOUT_BREAK,
    };
}
