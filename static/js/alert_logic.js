/**
 * Alert decisions for the dashboard, kept free of DOM code so they can be
 * unit tested with Node (see tests/js/alert_logic.test.js).
 *
 * Every rule is time based, so the result does not depend on how many frames
 * per second the device manages to process.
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
    minConfidence: 0.3,         // below this the eye measurements are not trusted
};

const ALARM_STATUSES = new Set(['alert', 'microsleep', 'distracted']);

function median(values) {
    const sorted = [...values].sort((a, b) => a - b);
    return sorted[Math.floor(sorted.length / 2)];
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
        this.resetTimers();
    }

    /** Clear timers that only make sense for an unbroken stream of frames (e.g. after the tab was hidden). */
    resetTimers() {
        this.closedSince = null;
        this.yawnSince = null;
        this.lookAwaySince = null;
        this.faceMissingSince = null;
    }

    static isAlarm(status) {
        return ALARM_STATUSES.has(status);
    }

    /**
     * Feed one frame of face metrics (face_metrics.js). Returns {status, message, notices, perclos}.
     * status is one of: calibrating, searching, normal, drowsy, alert,
     * microsleep, distracted.
     */
    update(sample, now) {
        const c = this.config;
        const notices = [];
        if (sample.low_light) notices.push('Low light: eye tracking may be unreliable');
        if ((sample.num_faces || 0) > 1) notices.push('More than one face: tracking the closest one');

        const faceFound = Boolean(sample.face_detected);
        if (!faceFound) {
            this.closedSince = null;
            this.yawnSince = null;
            this.lookAwaySince = null;
            if (this.faceMissingSince === null) this.faceMissingSince = now;
            const missingMs = now - this.faceMissingSince;
            if (this.calibrated && missingMs >= c.faceLostMs) {
                return this.result('distracted', 'FACE NOT VISIBLE - Look at the road', notices);
            }
            return this.result('searching', 'Looking for a face...', notices);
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
        const offYaw = Math.abs(yaw - this.baseline.yaw) > c.lookAwayYaw;
        const offPitch = Math.abs(pitch - this.baseline.pitch) > c.lookAwayPitch;
        this.lookAwaySince = (offYaw || offPitch) ? (this.lookAwaySince ?? now) : null;
        const lookAwayMs = this.lookAwaySince === null ? 0 : now - this.lookAwaySince;

        // A low-confidence frame (far away, turned, dark) says little about the eyes
        const trusted = confidence >= c.minConfidence;
        if (trusted) {
            const closed = avgEar < this.earThreshold;
            this.closedHistory.push({ t: now, closed });
            this.closedSince = closed ? (this.closedSince ?? now) : null;
            this.yawnSince = (sample.mar || 0) > c.yawnMar ? (this.yawnSince ?? now) : null;
        } else {
            notices.push('Low tracking confidence: move closer and face the camera');
        }
        while (this.closedHistory.length && now - this.closedHistory[0].t > c.perclosWindowMs) {
            this.closedHistory.shift();
        }

        const closedMs = this.closedSince === null ? 0 : now - this.closedSince;
        const yawnMs = this.yawnSince === null ? 0 : now - this.yawnSince;
        const perclos = this.perclos(now);

        if (closedMs >= c.microsleepMs) {
            return this.result('microsleep', 'MICROSLEEP DETECTED - WAKE UP!', notices, perclos);
        }
        if (lookAwayMs >= c.lookAwayMs) {
            return this.result('distracted', 'EYES OFF THE ROAD - Look ahead', notices, perclos);
        }
        if (closedMs >= c.eyesClosedAlertMs) {
            return this.result('alert', 'ALERT - Eyes closed', notices, perclos);
        }
        if (perclos >= c.drowsyPerclos) {
            return this.result('drowsy', `DROWSY - Eyes closed ${(perclos * 100).toFixed(0)}% of the last 30 s`, notices, perclos);
        }
        if (yawnMs >= c.yawnMs) {
            return this.result('drowsy', 'DROWSY - Yawning', notices, perclos);
        }
        return this.result('normal', 'Normal - Eyes open', notices, perclos);
    }

    calibrate(avgEar, yaw, pitch, now, notices) {
        const c = this.config;
        if (this.calibrationStart === null) this.calibrationStart = now;
        this.calibrationSamples.push({ ear: avgEar, yaw, pitch });

        const enoughTime = now - this.calibrationStart >= c.calibrationMs;
        const enoughSamples = this.calibrationSamples.length >= c.minCalibrationSamples;
        if (!enoughTime || !enoughSamples) {
            return this.result('calibrating', 'Calibrating: look at the camera with your eyes open', notices);
        }

        const ear = median(this.calibrationSamples.map(s => s.ear));
        this.baseline = {
            ear,
            yaw: median(this.calibrationSamples.map(s => s.yaw)),
            pitch: median(this.calibrationSamples.map(s => s.pitch)),
        };
        this.earThreshold = Math.min(c.maxEarThreshold, Math.max(c.minEarThreshold, ear * c.closedRatio));
        this.calibrated = true;
        return this.result('normal', 'Calibrated - Eyes open', notices);
    }

    perclos(now) {
        const h = this.closedHistory;
        if (!h.length || now - h[0].t < this.config.perclosMinSpanMs) return 0;
        return h.filter(f => f.closed).length / h.length;
    }

    result(status, message, notices, perclos = 0) {
        return { status, message, notices, perclos };
    }
}

if (typeof module !== 'undefined' && module.exports) {
    module.exports = { AlertMonitor, DEFAULT_CONFIG };
}
