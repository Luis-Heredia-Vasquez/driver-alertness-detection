/**
 * Alert sounds made with the Web Audio API, so no audio files are needed.
 *
 * Browsers only allow audio after a user gesture, so call unlock() from the
 * Start button's click handler.
 */
class AlertSound {
    constructor() {
        this.ctx = null;
        this.muted = localStorage.getItem('alertMuted') === '1';
        this.alarmTimer = null;
        this.alarmStarted = 0;
    }

    unlock() {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        if (!AudioCtx) return;
        if (!this.ctx) this.ctx = new AudioCtx();
        if (this.ctx.state === 'suspended') this.ctx.resume();
    }

    setMuted(muted) {
        this.muted = muted;
        localStorage.setItem('alertMuted', muted ? '1' : '0');
        if (muted) this.stopAlarm();
    }

    tone(freq, durationMs, { type = 'sine', volume = 0.25, delayMs = 0 } = {}) {
        if (this.muted || !this.ctx) return;
        const start = this.ctx.currentTime + delayMs / 1000;
        const end = start + durationMs / 1000;
        const osc = this.ctx.createOscillator();
        const gain = this.ctx.createGain();
        osc.type = type;
        osc.frequency.value = freq;
        // Short fade in and out avoids clicks
        gain.gain.setValueAtTime(0, start);
        gain.gain.linearRampToValueAtTime(volume, start + 0.01);
        gain.gain.setValueAtTime(volume, end - 0.02);
        gain.gain.linearRampToValueAtTime(0, end);
        osc.connect(gain).connect(this.ctx.destination);
        osc.start(start);
        osc.stop(end);
    }

    /** Soft two-note chime for drowsiness warnings. */
    chime() {
        this.tone(660, 180, { volume: 0.15 });
        this.tone(880, 260, { volume: 0.15, delayMs: 200 });
    }

    /** Single beep when the eyes stay closed. */
    beep() {
        this.tone(880, 200, { type: 'square', volume: 0.15 });
    }

    /**
     * Repeating alarm that gets faster and higher the longer it runs, for
     * microsleeps and eyes off the road. `urgent` starts it at a faster pace.
     */
    startAlarm(urgent = false) {
        if (this.alarmTimer) return;
        this.alarmStarted = Date.now();
        const ring = () => {
            const seconds = (Date.now() - this.alarmStarted) / 1000;
            const level = Math.min(1, seconds / 5);      // full intensity after 5 s
            const freq = (urgent ? 900 : 700) + 500 * level;
            this.tone(freq, 150, { type: 'sawtooth', volume: 0.2 + 0.15 * level });
            const gap = (urgent ? 350 : 600) - 200 * level;
            this.alarmTimer = setTimeout(ring, gap);
        };
        ring();
    }

    stopAlarm() {
        clearTimeout(this.alarmTimer);
        this.alarmTimer = null;
    }
}
