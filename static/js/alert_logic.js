/**
 * Alert decisions for the dashboard, kept free of DOM code so they can be
 * unit tested with Node (see tests/js/alert_logic.test.js).
 *
 * Every rule is time based, so the result does not depend on how many frames
 * per second the device manages to process.
 *
 * Head pitch convention (face_metrics.js): positive pitch is the head tilted
 * down, so "down" below means pitch above the calibrated baseline.
 */

const DEFAULT_CONFIG = {
    calibrationMs: 3000,        // learn this user's open-eye EAR and head pose first
    minCalibrationSamples: 10,
    closedRatio: 0.7,           // eyes count as closed below 70% of the open-eye EAR
    minEarThreshold: 0.12,
    maxEarThreshold: 0.22,
    defaultEarThreshold: 0.18,
    eyesClosedAlertMs: 500,     // longer than a normal blink
    microsleepMs: 1500,
    perclosWindowMs: 30000,
    perclosMinSpanMs: 5000,     // don't judge PERCLOS on a few seconds of data
    drowsyPerclos: 0.2,         // eyes closed 20% of the last 30 s
    yawnMar: 0.5,
    yawnMs: 1500,
    faceLostMs: 2000,           // no face for this long means the driver looked away
    lookAwayYaw: 30,            // degrees away from the calibrated head pose
    lookAwayPitch: 25,
    lookAwayMs: 2000,
    lookDownPitch: 20,          // looking down (e.g. at a phone) has a lower limit
    lookDownMs: 2000,
    nodPitch: 20,               // a nod: the head drops this far...
    nodMinMs: 200,              // ...for at least this long...
    nodMaxMs: 1500,             // ...and comes back up within this time
    nodAlertCount: 2,           // this many nods in nodWindowMs is an alert, one is drowsy
    nodWindowMs: 60000,
    nodHoldMs: 3000,            // keep showing a nod warning this long
    slowBlinkMs: 300,           // normal blinks are about 100-150 ms
    blinkWindowMs: 60000,
    blinkMinSpanMs: 20000,      // need this much data before reporting a blink rate
    fatigueWindowMs: 300000,    // events in the last 5 minutes feed the fatigue score
    fatigueSmoothingMs: 10000,
    fatigueDrowsy: 60,
    minConfidence: 0.3,         // below this the eye measurements are not trusted
};

const ALARM_STATUSES = new Set(['alert', 'microsleep', 'distracted']);

function median(values) {
    const sorted = [...values].sort((a, b) => a - b);
    return sorted[Math.floor(sorted.length / 2)];
}

function ramp(value, low, high) {
    return Math.min(1, Math.max(0, (value - low) / (high - low)));
}

/**
 * Fatigue score from 0 to 100 combining several signals. Each part is scaled
 * to 0-1 and weighted; the weights add up to 1.
 */
function fatigueScore(s) {
    const parts = [
        [0.30, ramp(s.perclos, 0.08, 0.30)],
        [0.10, s.blinkRate === null ? 0 : ramp(s.blinkRate, 20, 35)],
        [0.10, s.slowBlinkRatio === null ? 0 : ramp(s.slowBlinkRatio, 0.1, 0.5)],
        [0.15, ramp(s.yawns, 0, 3)],
        [0.20, ramp(s.nods, 0, 2)],
        [0.15, ramp(s.longClosures + 2 * s.microsleeps, 0, 3)],
    ];
    return 100 * parts.reduce((sum, [w, v]) => sum + w * v, 0);
}

/**
 * What the driver should do, based on the fatigue stats. Returns null when
 * nothing is needed. Microsleeps always mean stop, whatever the score.
 */
function suggestAction(stats) {
    if (!stats) return null;
    if (stats.microsleeps > 0 || stats.fatigueLevel === 'high') {
        return 'Stop somewhere safe and rest for 15 to 20 minutes. Coffee or fresh air only helps for a short time.';
    }
    if (stats.fatigueLevel === 'moderate') {
        return 'Signs of fatigue are building up. Plan a break in the next 30 minutes.';
    }
    return null;
}

function fatigueLevel(score) {
    if (score >= 60) return 'high';
    if (score >= 30) return 'moderate';
    return 'low';
}

class AlertMonitor {
    constructor(config = {}) {
        this.config = { ...DEFAULT_CONFIG, ...config };
        this.recalibrate();
    }

    /** Forget the calibration and start learning the user's baseline again. */
    recalibrate() {
        this.calibrated = false;
        this.calibrationStart = null;
        this.calibrationSamples = [];
        this.earThreshold = this.config.defaultEarThreshold;
        this.baseline = null;
        this.closedHistory = [];
        this.events = [];
        this.fatigue = 0;
        this.lastUpdate = null;
        this.nodAlertUntil = null;
        this.firstTrusted = null;
        this.resetTimers();
    }

    /** Clear timers that only make sense for an unbroken stream of frames (e.g. after the tab was hidden). */
    resetTimers() {
        this.closedSince = null;
        this.closureCounted = { long: false, microsleep: false };
        this.yawnSince = null;
        this.yawnCounted = false;
        this.lookAwaySince = null;
        this.lookDownSince = null;
        this.headDownSince = null;
        this.faceMissingSince = null;
    }

    static isAlarm(status) {
        return ALARM_STATUSES.has(status);
    }

    /**
     * Feed one frame of face metrics (face_metrics.js). Returns
     * {status, message, notices, perclos, stats, events}.
     * status is one of: calibrating, searching, normal, drowsy, alert,
     * microsleep, distracted. events lists what happened on this frame
     * (blink, yawn, nod, long_closure, microsleep).
     */
    update(sample, now) {
        const c = this.config;
        const notices = [];
        this.newEvents = [];
        if (sample.low_light) notices.push('Low light: eye tracking may be unreliable (a dim cabin light or an IR camera helps)');
        if ((sample.num_faces || 0) > 1) notices.push('More than one face: tracking the closest one');

        const faceFound = Boolean(sample.face_detected);
        if (!faceFound) {
            this.closedSince = null;
            this.yawnSince = null;
            this.lookAwaySince = null;
            this.lookDownSince = null;
            this.headDownSince = null;
            if (this.faceMissingSince === null) this.faceMissingSince = now;
            const missingMs = now - this.faceMissingSince;
            if (this.calibrated && missingMs >= c.faceLostMs) {
                return this.result('distracted', 'FACE NOT VISIBLE - Look at the road', notices, now);
            }
            return this.result('searching', 'Looking for a face...', notices, now);
        }
        this.faceMissingSince = null;

        const earLeft = sample.ear_left || 0;
        const earRight = sample.ear_right || 0;
        const avgEar = (earLeft + earRight) / 2;
        const confidence = sample.confidence ?? 1;
        const yaw = sample.yaw || 0;
        const pitch = sample.pitch || 0;

        if (!this.calibrated) {
            return this.calibrate(avgEar, yaw, pitch, now, notices);
        }

        // Head turned away from where the driver looked during calibration
        const down = pitch - this.baseline.pitch;
        const offYaw = Math.abs(yaw - this.baseline.yaw) > c.lookAwayYaw;
        const offPitch = Math.abs(down) > c.lookAwayPitch;
        this.lookAwaySince = (offYaw || offPitch) ? (this.lookAwaySince ?? now) : null;
        const lookAwayMs = this.lookAwaySince === null ? 0 : now - this.lookAwaySince;
        this.lookDownSince = down > c.lookDownPitch ? (this.lookDownSince ?? now) : null;
        const lookDownMs = this.lookDownSince === null ? 0 : now - this.lookDownSince;
        this.trackNod(down, now);

        // A low-confidence frame (far away, turned, dark) says little about the eyes
        const trusted = confidence >= c.minConfidence;
        if (trusted) {
            if (this.firstTrusted === null) this.firstTrusted = now;
            const closed = avgEar < this.earThreshold;
            this.closedHistory.push({ t: now, closed });
            this.trackEyes(closed, now);
            this.trackYawn((sample.mar || 0) > c.yawnMar, now);
        } else {
            notices.push('Low tracking confidence: move closer and face the camera');
        }
        while (this.closedHistory.length && now - this.closedHistory[0].t > c.perclosWindowMs) {
            this.closedHistory.shift();
        }

        const closedMs = this.closedSince === null ? 0 : now - this.closedSince;
        const yawnMs = this.yawnSince === null ? 0 : now - this.yawnSince;
        const perclos = this.perclos(now);
        const recentNods = this.count('nod', now, c.nodWindowMs);
        const nodShowing = this.nodAlertUntil !== null && now < this.nodAlertUntil;

        if (closedMs >= c.microsleepMs) {
            return this.result('microsleep', 'MICROSLEEP DETECTED - WAKE UP!', notices, now, perclos);
        }
        if (lookDownMs >= c.lookDownMs) {
            return this.result('distracted', 'LOOKING DOWN - Eyes on the road', notices, now, perclos);
        }
        if (lookAwayMs >= c.lookAwayMs) {
            return this.result('distracted', 'EYES OFF THE ROAD - Look ahead', notices, now, perclos);
        }
        if (closedMs >= c.eyesClosedAlertMs) {
            return this.result('alert', 'ALERT - Eyes closed', notices, now, perclos);
        }
        if (nodShowing && recentNods >= c.nodAlertCount) {
            return this.result('alert', `ALERT - Head nodding (${recentNods} in the last minute)`, notices, now, perclos);
        }
        if (nodShowing) {
            return this.result('drowsy', 'DROWSY - Head nod', notices, now, perclos);
        }
        if (perclos >= c.drowsyPerclos) {
            return this.result('drowsy', `DROWSY - Eyes closed ${(perclos * 100).toFixed(0)}% of the last 30 s`, notices, now, perclos);
        }
        if (yawnMs >= c.yawnMs) {
            return this.result('drowsy', 'DROWSY - Yawning', notices, now, perclos);
        }
        const res = this.result('normal', 'Normal - Eyes open', notices, now, perclos);
        if (res.stats.fatigue >= c.fatigueDrowsy) {
            res.status = 'drowsy';
            res.message = `DROWSY - Fatigue score ${Math.round(res.stats.fatigue)}/100, consider a break`;
        }
        return res;
    }

    /** Blinks, slow blinks, long closures and microsleeps from the open/closed stream. */
    trackEyes(closed, now) {
        const c = this.config;
        if (closed) {
            if (this.closedSince === null) {
                this.closedSince = now;
                this.closureCounted = { long: false, microsleep: false };
            }
            const ms = now - this.closedSince;
            if (ms >= c.eyesClosedAlertMs && !this.closureCounted.long) {
                this.closureCounted.long = true;
                this.addEvent('long_closure', now);
            }
            if (ms >= c.microsleepMs && !this.closureCounted.microsleep) {
                this.closureCounted.microsleep = true;
                this.addEvent('microsleep', now);
            }
            return;
        }
        if (this.closedSince !== null) {
            const duration = now - this.closedSince;
            if (duration < c.eyesClosedAlertMs) {
                this.addEvent('blink', now, { duration, slow: duration >= c.slowBlinkMs });
            }
            this.closedSince = null;
        }
    }

    trackYawn(mouthOpen, now) {
        if (!mouthOpen) {
            this.yawnSince = null;
            return;
        }
        if (this.yawnSince === null) {
            this.yawnSince = now;
            this.yawnCounted = false;
        }
        if (!this.yawnCounted && now - this.yawnSince >= this.config.yawnMs) {
            this.yawnCounted = true;
            this.addEvent('yawn', now);
        }
    }

    /** A nod is the head dropping and coming back up quickly, unlike looking down at something. */
    trackNod(down, now) {
        const c = this.config;
        if (down > c.nodPitch) {
            if (this.headDownSince === null) this.headDownSince = now;
            return;
        }
        if (this.headDownSince !== null && down < c.nodPitch / 2) {
            const duration = now - this.headDownSince;
            this.headDownSince = null;
            if (duration >= c.nodMinMs && duration <= c.nodMaxMs) {
                this.addEvent('nod', now, { duration });
                this.nodAlertUntil = now + c.nodHoldMs;
            }
        }
    }

    addEvent(type, t, extra = {}) {
        const event = { type, t, ...extra };
        this.events.push(event);
        this.newEvents.push(event);
    }

    count(type, now, windowMs, filter = () => true) {
        return this.events.filter(e => e.type === type && now - e.t <= windowMs && filter(e)).length;
    }

    /** Blink rate, slow blinks, event counts and the smoothed fatigue score. */
    stats(now, perclos) {
        const c = this.config;
        while (this.events.length && now - this.events[0].t > c.fatigueWindowMs) this.events.shift();

        const span = this.firstTrusted === null ? 0 : now - this.firstTrusted;
        const blinks = this.count('blink', now, c.blinkWindowMs);
        const slow = this.count('blink', now, c.blinkWindowMs, e => e.slow);
        const enough = span >= c.blinkMinSpanMs;
        const s = {
            perclos,
            blinkRate: enough ? blinks * 60000 / Math.min(span, c.blinkWindowMs) : null,
            slowBlinkRatio: enough && blinks >= 5 ? slow / blinks : null,
            yawns: this.count('yawn', now, c.fatigueWindowMs),
            nods: this.count('nod', now, c.fatigueWindowMs),
            longClosures: this.count('long_closure', now, c.fatigueWindowMs),
            microsleeps: this.count('microsleep', now, c.fatigueWindowMs),
        };
        const target = fatigueScore(s);
        if (this.lastUpdate === null) {
            this.fatigue = target;
        } else {
            const dt = Math.max(0, now - this.lastUpdate);
            this.fatigue += (target - this.fatigue) * (1 - Math.exp(-dt / c.fatigueSmoothingMs));
        }
        this.lastUpdate = now;
        s.fatigue = this.fatigue;
        s.fatigueLevel = fatigueLevel(this.fatigue);
        return s;
    }

    calibrate(avgEar, yaw, pitch, now, notices) {
        const c = this.config;
        if (this.calibrationStart === null) this.calibrationStart = now;
        this.calibrationSamples.push({ ear: avgEar, yaw, pitch });

        const enoughTime = now - this.calibrationStart >= c.calibrationMs;
        const enoughSamples = this.calibrationSamples.length >= c.minCalibrationSamples;
        if (!enoughTime || !enoughSamples) {
            return this.result('calibrating', 'Calibrating: look at the camera with your eyes open', notices, now);
        }

        const ear = median(this.calibrationSamples.map(s => s.ear));
        this.baseline = {
            ear,
            yaw: median(this.calibrationSamples.map(s => s.yaw)),
            pitch: median(this.calibrationSamples.map(s => s.pitch)),
        };
        this.earThreshold = Math.min(c.maxEarThreshold, Math.max(c.minEarThreshold, ear * c.closedRatio));
        this.calibrated = true;
        return this.result('normal', 'Calibrated - Eyes open', notices, now);
    }

    perclos(now) {
        const h = this.closedHistory;
        if (!h.length || now - h[0].t < this.config.perclosMinSpanMs) return 0;
        return h.filter(f => f.closed).length / h.length;
    }

    result(status, message, notices, now, perclos = this.calibrated ? this.perclos(now) : 0) {
        const stats = this.calibrated ? this.stats(now, perclos) : null;
        return {
            status, message, notices, perclos, stats,
            suggestion: suggestAction(stats),
            events: this.newEvents || [],
        };
    }
}

if (typeof module !== 'undefined' && module.exports) {
    module.exports = { AlertMonitor, DEFAULT_CONFIG, fatigueScore, fatigueLevel, suggestAction };
}
