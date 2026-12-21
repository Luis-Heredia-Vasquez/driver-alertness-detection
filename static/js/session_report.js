/**
 * Records a monitoring session and builds the end-of-session report:
 * a summary, a timeline chart (SVG) and a CSV export. No DOM code, so it
 * can be tested with Node (tests/js/session_report.test.js).
 */

const SAMPLE_EVERY_MS = 5000;
const REPORT_STATUSES = new Set(['drowsy', 'alert', 'microsleep', 'distracted']);
// Microsleeps are too serious to be dismissed by the driver
const DISPUTABLE = new Set(['drowsy', 'alert', 'distracted']);
const STATUS_COLORS = {
    drowsy: '#f59e0b',
    alert: '#ef4444',
    microsleep: '#b91c1c',
    distracted: '#a855f7',
};

class SessionRecorder {
    constructor(startMs) {
        this.start = startMs;
        this.end = startMs;
        this.alerts = [];      // {t, status, message} each time a warning starts
        this.events = [];      // blinks, yawns, nods, closures from AlertMonitor
        this.samples = [];     // {t, perclos, fatigue, blinkRate} every 5 s
        this.lastStatus = null;
        this.lastSample = -Infinity;
    }

    /** Feed one AlertMonitor result. */
    record(decision, now) {
        this.end = now;
        if (decision.status !== this.lastStatus && REPORT_STATUSES.has(decision.status)) {
            this.alerts.push({ t: now, status: decision.status, message: decision.message });
        }
        this.lastStatus = decision.status;
        for (const e of decision.events || []) this.events.push({ ...e, t: e.t ?? now });
        if (decision.stats && now - this.lastSample >= SAMPLE_EVERY_MS) {
            this.lastSample = now;
            this.samples.push({
                t: now,
                perclos: decision.stats.perclos,
                fatigue: decision.stats.fatigue,
                blinkRate: decision.stats.blinkRate,
            });
        }
    }

    /** The warning the driver could dispute right now, or null. */
    disputable(now, windowMs = 60000) {
        for (let i = this.alerts.length - 1; i >= 0; i--) {
            const a = this.alerts[i];
            if (now - a.t > windowMs) break;
            if (DISPUTABLE.has(a.status) && !a.disputed) return a;
        }
        return null;
    }

    /**
     * The driver says the latest warning (within windowMs) was wrong. This only
     * adds a "disputed" flag: the warning stays in the report, its events stay
     * in the fatigue score, and microsleeps cannot be disputed at all, so the
     * button cannot be used to hide fatigue.
     */
    markLastWarningWrong(now, windowMs = 60000) {
        const a = this.disputable(now, windowMs);
        if (a) {
            a.disputed = true;
            a.disputedAt = now;
        }
        return a;
    }

    summary() {
        const count = type => this.events.filter(e => e.type === type).length;
        const mean = values => (values.length ? values.reduce((a, b) => a + b, 0) / values.length : null);
        const byStatus = {};
        for (const a of this.alerts) byStatus[a.status] = (byStatus[a.status] || 0) + 1;
        const blinks = this.events.filter(e => e.type === 'blink');
        const rates = this.samples.map(s => s.blinkRate).filter(r => r !== null && r !== undefined);
        const fatigue = this.samples.map(s => s.fatigue);
        return {
            durationMs: this.end - this.start,
            warnings: this.alerts.length,
            disputed: this.alerts.filter(a => a.disputed).length,
            byStatus,
            avgPerclos: mean(this.samples.map(s => s.perclos)),
            avgFatigue: mean(fatigue),
            maxFatigue: fatigue.length ? Math.max(...fatigue) : null,
            avgBlinkRate: mean(rates),
            blinks: blinks.length,
            slowBlinks: blinks.filter(b => b.slow).length,
            yawns: count('yawn'),
            nods: count('nod'),
            longClosures: count('long_closure'),
            microsleeps: count('microsleep'),
        };
    }

    /** One row per sample, warning and event, sorted by time. */
    toCSV() {
        const rows = [];
        const sec = t => ((t - this.start) / 1000).toFixed(1);
        for (const s of this.samples) {
            rows.push([s.t, sec(s.t), 'sample', '', s.perclos.toFixed(3), s.fatigue.toFixed(1),
                s.blinkRate === null ? '' : s.blinkRate.toFixed(1)]);
        }
        for (const a of this.alerts) {
            const detail = `${a.status}: ${a.message}${a.disputed ? ' (disputed by driver)' : ''}`;
            rows.push([a.t, sec(a.t), 'warning', detail, '', '', '']);
        }
        for (const e of this.events) {
            const detail = e.type === 'blink' ? `${Math.round(e.duration)} ms${e.slow ? ' (slow)' : ''}` : '';
            rows.push([e.t, sec(e.t), e.type, detail, '', '', '']);
        }
        rows.sort((a, b) => a[0] - b[0]);
        const quote = v => (/[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
        const lines = [['time_s', 'kind', 'detail', 'perclos', 'fatigue', 'blinks_per_min'].join(',')];
        for (const r of rows) lines.push(r.slice(1).map(quote).join(','));
        return lines.join('\n') + '\n';
    }

    /** Plain-text summary for sharing by email or a messaging app. */
    summaryText(startDate = new Date(this.start)) {
        const s = this.summary();
        const pct = v => (v === null ? 'n/a' : `${(v * 100).toFixed(1)}%`);
        const num = v => (v === null ? 'n/a' : String(Math.round(v)));
        const lines = [
            `Driver alertness session, ${startDate.toLocaleString()}`,
            `Duration: ${formatDuration(s.durationMs)}`,
            `Warnings: ${s.warnings}${s.disputed ? ` (${s.disputed} disputed by the driver, still counted)` : ''}`,
            `Microsleeps: ${s.microsleeps}, eyes closed over 0.5 s: ${s.longClosures}`,
            `Head nods: ${s.nods}, yawns: ${s.yawns}`,
            `Average PERCLOS: ${pct(s.avgPerclos)}`,
            `Fatigue score: average ${num(s.avgFatigue)}, highest ${num(s.maxFatigue)} (0-100)`,
            'Only these numbers are shared. No video was recorded.',
        ];
        return lines.join('\n');
    }

    /** Fatigue score over time with a marker for each warning. */
    timelineSVG(width = 800, height = 200) {
        const pad = { left: 36, right: 10, top: 10, bottom: 24 };
        const w = width - pad.left - pad.right;
        const h = height - pad.top - pad.bottom;
        const span = Math.max(1, this.end - this.start);
        const x = t => pad.left + ((t - this.start) / span) * w;
        const y = v => pad.top + h - (v / 100) * h;
        const parts = [`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="100%" role="img" aria-label="Fatigue score and warnings over the session">`];
        for (const v of [0, 30, 60, 100]) {
            parts.push(`<line x1="${pad.left}" x2="${width - pad.right}" y1="${y(v)}" y2="${y(v)}" stroke="#334155" stroke-width="1"/>`);
            parts.push(`<text x="${pad.left - 6}" y="${y(v) + 4}" font-size="10" fill="#94a3b8" text-anchor="end">${v}</text>`);
        }
        if (this.samples.length) {
            const pts = this.samples.map(s => `${x(s.t).toFixed(1)},${y(s.fatigue).toFixed(1)}`).join(' ');
            parts.push(`<polyline points="${pts}" fill="none" stroke="#00d4ff" stroke-width="2"/>`);
        }
        for (const a of this.alerts) {
            parts.push(`<line x1="${x(a.t).toFixed(1)}" x2="${x(a.t).toFixed(1)}" y1="${pad.top}" y2="${pad.top + h}" stroke="${STATUS_COLORS[a.status]}" stroke-width="2"><title>${a.status}: ${escapeXml(a.message)}</title></line>`);
        }
        parts.push(`<text x="${pad.left}" y="${height - 6}" font-size="10" fill="#94a3b8">0:00</text>`);
        parts.push(`<text x="${width - pad.right}" y="${height - 6}" font-size="10" fill="#94a3b8" text-anchor="end">${formatDuration(span)}</text>`);
        parts.push(`<text x="${pad.left + w / 2}" y="${height - 6}" font-size="10" fill="#94a3b8" text-anchor="middle">line: fatigue score, bars: warnings</text>`);
        parts.push('</svg>');
        return parts.join('');
    }
}

function escapeXml(s) {
    return String(s).replace(/[<>&"]/g, c => ({ '<': '&lt;', '>': '&gt;', '&': '&amp;', '"': '&quot;' }[c]));
}

function formatDuration(ms) {
    const total = Math.floor(ms / 1000);
    return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, '0')}`;
}

if (typeof module !== 'undefined' && module.exports) {
    module.exports = { SessionRecorder, formatDuration, STATUS_COLORS };
}
