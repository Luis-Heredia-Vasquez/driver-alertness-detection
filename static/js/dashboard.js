/**
 * Driver Alertness Monitoring Dashboard
 * Runs face tracking on each webcam frame in the browser (face_tracker.js),
 * draws the eye landmarks and decides when to warn the driver (rules live in
 * alert_logic.js). No frames are sent to the server.
 */

const TRACKING_ERROR_LIMIT = 5;

class DashboardManager {
    constructor() {
        this.isMonitoring = false;
        this.paused = false;
        this.video = null;
        this.stream = null;
        this.drawRaf = null;
        this.lastVideoTime = -1;
        this.trackingErrors = 0;
        this.lastResult = null;

        this.monitor = new AlertMonitor();
        this.sound = new AlertSound();
        this.tracker = new FaceTracker();
        this.recorder = null;
        this.wakeLock = null;
        this.lastStats = null;

        // Statistics
        this.sessionStart = null;
        this.alertCount = 0;
        this.confidenceValues = [];
        this.perclosValues = [];
        this.processedFrames = 0;
        this.lastFpsTime = Date.now();
        this.lastStatus = 'idle';

        this.initializeUI();
    }

    initializeUI() {
        this.canvas = document.getElementById('overlay');
        this.ctx = this.canvas.getContext('2d');

        this.startBtn = document.getElementById('startBtn');
        this.stopBtn = document.getElementById('stopBtn');
        this.recalibrateBtn = document.getElementById('recalibrateBtn');
        this.muteBtn = document.getElementById('muteBtn');
        this.drivingBtn = document.getElementById('drivingBtn');
        this.wrongBtn = document.getElementById('wrongBtn');
        this.suggestionEl = document.getElementById('suggestion');
        this.guide = document.getElementById('guide');
        this.bigAlert = document.getElementById('bigAlert');
        this.blinkRateEl = document.getElementById('blinkRate');
        this.fatigueEl = document.getElementById('fatigue');
        this.slowBlinksEl = document.getElementById('slowBlinks');
        this.nodsYawnsEl = document.getElementById('nodsYawns');
        this.reportEl = document.getElementById('report');
        this.reportSummaryEl = document.getElementById('reportSummary');
        this.reportTimelineEl = document.getElementById('reportTimeline');
        this.reportWarningsEl = document.getElementById('reportWarnings');
        this.alertBanner = document.getElementById('alertBanner');
        this.alertStatus = document.getElementById('alertStatus');
        this.alertMessage = document.getElementById('alertMessage');
        this.noticeEl = document.getElementById('notice');
        this.fpsCounter = document.getElementById('fpsCounter');
        this.frameCounter = document.getElementById('frameCounter');

        this.earLeftEl = document.getElementById('earLeft');
        this.earRightEl = document.getElementById('earRight');
        this.marEl = document.getElementById('mar');
        this.perclosEl = document.getElementById('perclos');

        this.durationEl = document.getElementById('sessionDuration');
        this.alertCountEl = document.getElementById('alertCount');
        this.avgConfidenceEl = document.getElementById('avgConfidence');
        this.avgPerclosEl = document.getElementById('avgPerclos');

        this.debugOutput = document.getElementById('debugOutput');

        this.startBtn.addEventListener('click', () => this.start());
        this.stopBtn.addEventListener('click', () => this.stop());
        this.recalibrateBtn.addEventListener('click', () => this.recalibrate());
        this.muteBtn.addEventListener('click', () => this.toggleMute());
        this.drivingBtn.addEventListener('click', () => this.toggleDrivingMode());
        document.getElementById('downloadCsvBtn').addEventListener('click', () => this.downloadCsv());
        document.getElementById('shareBtn').addEventListener('click', () => this.shareReport());
        document.getElementById('guideBtn').addEventListener('click', () => this.openGuide());
        this.wrongBtn.addEventListener('click', () => this.markWrong());
        this.guide.addEventListener('close', () => {
            localStorage.setItem('guideSeen', '1');
            this.startPreview();
        });
        // Show the camera before Start so the driver can line it up. On a first
        // visit, wait until the guide is closed so the permission prompt makes sense.
        if (localStorage.getItem('guideSeen') !== '1') this.openGuide();
        else this.startPreview();
        document.getElementById('printBtn').addEventListener('click', () => window.print());
        document.addEventListener('visibilitychange', () => this.onVisibilityChange());
        this.updateMuteButton();

        this.initializeCharts();
    }

    initializeCharts() {
        // Charts are a nice extra: if the Chart.js CDN is blocked, monitoring still works
        if (typeof Chart === 'undefined') {
            this.log('Chart.js did not load; charts are disabled');
            this.earChart = this.confidenceChart = this.fatigueChart = null;
            return;
        }
        const commonOptions = {
            animation: false,
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    labels: {
                        color: '#a0aac0',
                        font: { family: "'Courier New', monospace" }
                    }
                }
            }
        };
        const line = (label, color) => ({
            label, data: [], borderColor: color, borderWidth: 2, pointRadius: 0, tension: 0.4, fill: false
        });

        this.earChart = new Chart(document.getElementById('earChart').getContext('2d'), {
            type: 'line',
            data: { labels: [], datasets: [line('Left EAR', '#00d4ff'), line('Right EAR', '#7c3aed')] },
            options: { ...commonOptions, scales: { x: { display: false }, y: { min: 0, max: 0.5 } } }
        });

        this.confidenceChart = new Chart(document.getElementById('confidenceChart').getContext('2d'), {
            type: 'line',
            data: { labels: [], datasets: [line('Tracking confidence', '#10b981')] },
            options: { ...commonOptions, scales: { x: { display: false }, y: { min: 0, max: 1.0 } } }
        });

        this.fatigueChart = new Chart(document.getElementById('fatigueChart').getContext('2d'), {
            type: 'line',
            data: { labels: [], datasets: [line('Fatigue score', '#f59e0b')] },
            options: { ...commonOptions, scales: { x: { display: false }, y: { min: 0, max: 100 } } }
        });
    }

    async start() {
        if (this.isMonitoring) return;
        this.sound.unlock();   // must happen inside the click handler

        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            this.showError('This browser cannot use the camera here. Open the page over HTTPS in Chrome, Edge, Firefox or Safari.');
            return;
        }

        this.startBtn.disabled = true;
        this.setBanner('idle', 'STARTING', 'Waiting for camera permission...');

        // Download the face model while the camera permission prompt is open
        const trackerReady = this.tracker.load();
        trackerReady.catch(() => {});

        try {
            await this.openCamera();
        } catch (err) {
            this.startBtn.disabled = false;
            this.showError(this.cameraErrorMessage(err));
            this.drawBoxMessage('Camera not available');
            return;
        }

        if (!this.tracker.ready) {
            this.setBanner('idle', 'LOADING', 'Loading the face tracking model (about 4 MB, cached after the first time)...');
        }
        try {
            await trackerReady;
            this.log(`Face tracking ready (${this.tracker.delegate})`);
        } catch (err) {
            this.startBtn.disabled = false;
            this.showError('Could not load the face tracking model. Check your internet connection and press Start again.');
            this.log(`Model load error: ${err.message}`);
            return;
        }
        cancelAnimationFrame(this.previewRaf);

        this.isMonitoring = true;
        this.paused = document.hidden;
        this.sessionStart = Date.now();
        this.alertCount = 0;
        this.confidenceValues = [];
        this.perclosValues = [];
        this.trackingErrors = 0;
        this.lastVideoTime = -1;
        this.lastResult = null;
        this.lastStatus = 'idle';
        this.lastStats = null;
        this.monitor.recalibrate();
        this.clearCharts();
        this.recorder = new SessionRecorder(Date.now());
        this.reportEl.hidden = true;
        this.requestWakeLock();

        this.stopBtn.disabled = false;
        this.recalibrateBtn.disabled = false;

        this.drawLoop();
        this.updateStatsLoop();
    }

    /** Turn the camera on (if it isn't already) and size the canvas to it. */
    openCamera() {
        if (this.stream && this.stream.active && this.video) return Promise.resolve();
        // The preview and the Start button can ask at the same time: share one request
        if (!this.cameraOpening) {
            this.cameraOpening = this.requestCamera().finally(() => { this.cameraOpening = null; });
        }
        return this.cameraOpening;
    }

    async requestCamera() {
        const stream = await navigator.mediaDevices.getUserMedia({
            video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' }
        });
        this.stream = stream;
        const video = document.createElement('video');
        video.autoplay = true;
        video.playsInline = true;
        video.muted = true;
        video.srcObject = stream;
        this.video = video;

        // Camera unplugged or taken by another app
        stream.getVideoTracks().forEach(track => {
            track.addEventListener('ended', () => {
                if (this.isMonitoring) {
                    this.stop();
                    this.showError('The camera disconnected. Plug it back in and press Start.');
                } else {
                    this.closeCamera();
                    this.drawBoxMessage('The camera disconnected');
                }
            });
        });

        try {
            await video.play();
        } catch (err) {
            this.log(`Video play error: ${err.message}`);
        }
        this.canvas.width = video.videoWidth || 640;
        this.canvas.height = video.videoHeight || 480;
        this.log(`Camera started at ${this.canvas.width}x${this.canvas.height}`);
    }

    closeCamera() {
        cancelAnimationFrame(this.previewRaf);
        if (this.stream) {
            this.stream.getTracks().forEach(t => t.stop());
            this.stream = null;
        }
        this.video = null;
    }

    /** Live picture before monitoring starts. Nothing is analysed yet. */
    async startPreview() {
        if (this.isMonitoring || this.stream) return;
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            this.drawBoxMessage('This browser cannot\nuse the camera here');
            return;
        }
        this.tracker.load().catch(() => {});   // get the model ready in the background
        try {
            await this.openCamera();
        } catch (err) {
            this.drawBoxMessage(err && err.name === 'NotAllowedError'
                ? 'Camera blocked\nAllow it in the address bar,\nthen press Start'
                : 'Camera not available\nPress Start to try again');
            this.log(`Preview: ${this.cameraErrorMessage(err)}`);
            return;
        }
        if (this.isMonitoring) return;
        this.setBanner('idle', 'READY', 'Check that your whole face is in the picture, then press Start Monitoring');
        this.previewLoop();
    }

    previewLoop = () => {
        if (this.isMonitoring || !this.video) return;
        this.ctx.drawImage(this.video, 0, 0, this.canvas.width, this.canvas.height);
        this.previewRaf = requestAnimationFrame(this.previewLoop);
    };

    // A short message in the video box; lines are split on \n
    drawBoxMessage(text) {
        if (!this.video) {
            this.canvas.width = 640;
            this.canvas.height = 480;
        }
        const ctx = this.ctx;
        const lines = text.split('\n');
        ctx.fillStyle = '#0f172a';
        ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
        ctx.fillStyle = '#a0aac0';
        ctx.font = '20px "Courier New"';
        ctx.textAlign = 'center';
        lines.forEach((line, i) => {
            ctx.fillText(line, this.canvas.width / 2, this.canvas.height / 2 + (i - (lines.length - 1) / 2) * 30);
        });
        ctx.textAlign = 'start';
    }

    stop() {
        if (!this.isMonitoring) return;
        this.isMonitoring = false;
        cancelAnimationFrame(this.drawRaf);
        this.sound.stopAlarm();
        this.closeCamera();
        this.drawBoxMessage('Camera off\nPress Start to turn it on');
        this.releaseWakeLock();
        this.showBigAlert(null);
        this.setSuggestion(null);
        this.wrongBtn.hidden = true;
        this.renderReport();
        this.startBtn.disabled = false;
        this.stopBtn.disabled = true;
        this.recalibrateBtn.disabled = true;
        this.setNotice([]);
        this.setBanner('idle', 'IDLE', 'System stopped');
        this.lastStatus = 'idle';
        this.log('Monitoring stopped');
    }

    recalibrate() {
        if (!this.isMonitoring) return;
        this.monitor.recalibrate();
        this.sound.stopAlarm();
        this.log('Recalibrating');
    }

    toggleMute() {
        this.sound.setMuted(!this.sound.muted);
        this.updateMuteButton();
    }

    // Driving mode: video and warnings only, full screen, for a phone on a dashboard mount
    openGuide() {
        if (typeof this.guide.showModal === 'function' && !this.guide.open) this.guide.showModal();
    }

    markWrong() {
        if (!this.recorder) return;
        const a = this.recorder.markLastWarningWrong(Date.now());
        if (a) this.log(`Disputed: ${a.message}`);
        this.updateWrongButton(Date.now());
    }

    // Offer "This alert was wrong" for a minute after a warning that can be disputed
    updateWrongButton(now) {
        this.wrongBtn.hidden = !(this.isMonitoring && this.recorder && this.recorder.disputable(now));
    }

    setSuggestion(text) {
        if (this.suggestionEl.textContent !== (text || '')) this.suggestionEl.textContent = text || '';
        this.suggestionEl.hidden = !text;
    }

    toggleDrivingMode() {
        const on = document.body.classList.toggle('driving');
        this.drivingBtn.setAttribute('aria-pressed', String(on));
        this.drivingBtn.textContent = on ? 'Exit driving mode' : 'Driving mode';
        if (on && document.documentElement.requestFullscreen && !document.fullscreenElement) {
            document.documentElement.requestFullscreen().catch(() => {});
        } else if (!on && document.fullscreenElement && document.exitFullscreen) {
            document.exitFullscreen().catch(() => {});
        }
        if (!on) this.showBigAlert(null);
    }

    // Keep the screen on while monitoring (phones dim and lock otherwise)
    async requestWakeLock() {
        if (!('wakeLock' in navigator) || this.wakeLock) return;
        try {
            this.wakeLock = await navigator.wakeLock.request('screen');
            this.wakeLock.addEventListener('release', () => { this.wakeLock = null; });
            this.log('Screen will stay on while monitoring');
        } catch (err) {
            this.log(`Screen wake lock not available: ${err.message}`);
        }
    }

    releaseWakeLock() {
        if (this.wakeLock) {
            this.wakeLock.release().catch(() => {});
            this.wakeLock = null;
        }
    }

    updateMuteButton() {
        this.muteBtn.textContent = this.sound.muted ? 'Sound: Off' : 'Sound: On';
        this.muteBtn.setAttribute('aria-pressed', String(this.sound.muted));
    }

    // Browsers throttle timers in hidden tabs, so pause instead of judging stale frames
    onVisibilityChange() {
        if (!this.isMonitoring) return;
        if (document.hidden) {
            this.paused = true;
            this.sound.stopAlarm();
            this.setBanner('idle', 'PAUSED', 'Monitoring pauses while this tab is hidden');
            this.lastStatus = 'idle';
            this.log('Paused: tab hidden');
        } else {
            this.paused = false;
            this.monitor.resetTimers();
            this.requestWakeLock();   // the browser drops the wake lock when the tab is hidden
            this.log('Resumed');
        }
    }

    cameraErrorMessage(err) {
        switch (err && err.name) {
            case 'NotAllowedError':
            case 'SecurityError':
                return 'Camera permission was denied. Allow the camera in the address bar, then press Start again.';
            case 'NotFoundError':
            case 'OverconstrainedError':
                return 'No camera was found. Connect a webcam and press Start again.';
            case 'NotReadableError':
            case 'AbortError':
                return 'The camera is busy. Close other apps using it (Zoom, Teams, another tab) and try again.';
            default:
                return `Could not start the camera: ${err ? err.message : 'unknown error'}`;
        }
    }

    // Each new video frame is analysed right here, so the overlay and the
    // numbers always describe the frame on screen
    drawLoop = () => {
        if (!this.isMonitoring || !this.video) return;
        const video = this.video;
        if (!this.paused && video.readyState >= 2 && video.currentTime !== this.lastVideoTime) {
            this.lastVideoTime = video.currentTime;
            this.analyseFrame(video);
        }
        this.ctx.drawImage(video, 0, 0, this.canvas.width, this.canvas.height);
        if (this.lastResult) this.drawOverlay(this.lastResult);
        if (this.paused) this.drawPausedOverlay();
        this.drawRaf = requestAnimationFrame(this.drawLoop);
    };

    analyseFrame(video) {
        let result;
        try {
            result = this.tracker.detect(video, performance.now());
            this.trackingErrors = 0;
        } catch (err) {
            this.trackingErrors++;
            this.log(`Tracking error: ${err.message}`);
            if (this.trackingErrors === TRACKING_ERROR_LIMIT) {
                this.sound.stopAlarm();
                this.setBanner('idle', 'TRACKING ERROR', 'Face tracking stopped working. Press Stop, then Start again.');
                this.lastStatus = 'idle';
            }
            return;
        }
        this.processResult(result);
    }

    processResult(result) {
        this.lastResult = result;
        this.countFrame();

        const earLeft = result.ear_left || 0;
        const earRight = result.ear_right || 0;
        const confidence = result.confidence || 0;
        this.earLeftEl.textContent = result.face_detected ? earLeft.toFixed(3) : '--';
        this.earRightEl.textContent = result.face_detected ? earRight.toFixed(3) : '--';
        this.marEl.textContent = result.face_detected ? (result.mar || 0).toFixed(3) : '--';

        if (result.face_detected) {
            this.confidenceValues.push(confidence);
            this.updateCharts(earLeft, earRight, confidence);
        }

        const now = Date.now();
        const decision = this.monitor.update(result, now);
        if (this.monitor.calibrated) {
            this.perclosEl.textContent = (decision.perclos * 100).toFixed(1) + '%';
            if (result.face_detected) this.perclosValues.push(decision.perclos);
        }
        if (decision.stats) this.showFatigueStats(decision.stats);
        if (this.recorder) this.recorder.record(decision, now);
        this.setSuggestion(decision.suggestion);
        this.updateWrongButton(now);
        this.setNotice(decision.notices);
        this.applyStatus(decision.status, decision.message);
    }

    showFatigueStats(stats) {
        this.lastStats = stats;
        this.blinkRateEl.textContent = stats.blinkRate === null ? '--' : stats.blinkRate.toFixed(0);
        this.fatigueEl.textContent = `${Math.round(stats.fatigue)} (${stats.fatigueLevel})`;
        this.slowBlinksEl.textContent = stats.slowBlinkRatio === null ? '--' : `${Math.round(stats.slowBlinkRatio * 100)}%`;
        this.nodsYawnsEl.textContent = `${stats.nods} / ${stats.yawns}`;
    }

    showBigAlert(status, message) {
        const show = document.body.classList.contains('driving')
            && (AlertMonitor.isAlarm(status) || status === 'drowsy');
        this.bigAlert.hidden = !show;
        if (!show) return;
        this.bigAlert.textContent = message;
        this.bigAlert.className = `big-alert ${status === 'drowsy' ? 'drowsy' : ''}`;
    }

    applyStatus(status, message) {
        this.showBigAlert(status, message);
        if (status !== this.lastStatus) {
            this.playSoundFor(status);
            if (AlertMonitor.isAlarm(status) && !AlertMonitor.isAlarm(this.lastStatus)) {
                this.alertCount++;
                if (navigator.vibrate) navigator.vibrate([300, 100, 300]);
            }
            this.log(`Status: ${status}`);
        }
        this.lastStatus = status;
        this.setBanner(status, status.toUpperCase(), message);
    }

    playSoundFor(status) {
        this.sound.stopAlarm();
        if (status === 'microsleep') this.sound.startAlarm(true);
        else if (status === 'distracted') this.sound.startAlarm(false);
        else if (status === 'alert') this.sound.beep();
        else if (status === 'drowsy') this.sound.chime();
    }

    setBanner(cssStatus, label, message) {
        this.alertBanner.className = `alert-banner alert-${cssStatus}`;
        this.alertStatus.textContent = label;
        this.alertMessage.textContent = message;
        this.alertCountEl.textContent = this.alertCount;
    }

    showError(message) {
        this.setBanner('alert', 'ERROR', message);
        this.log(message);
    }

    setNotice(notices) {
        this.noticeEl.textContent = notices.join(' · ');
        this.noticeEl.hidden = notices.length === 0;
    }

    countFrame() {
        this.processedFrames++;
        const now = Date.now();
        const elapsed = now - this.lastFpsTime;
        if (elapsed >= 1000) {
            this.fpsCounter.textContent = `FPS: ${(this.processedFrames * 1000 / elapsed).toFixed(1)}`;
            this.frameCounter.textContent = `Frames: ${this.confidenceValues.length}`;
            this.processedFrames = 0;
            this.lastFpsTime = now;
        }
    }

    clearCharts() {
        for (const chart of [this.earChart, this.confidenceChart, this.fatigueChart]) {
            if (!chart) continue;
            chart.data.labels = [];
            chart.data.datasets.forEach(ds => { ds.data = []; });
            chart.update();
        }
    }

    updateCharts(earLeft, earRight, confidence) {
        const label = new Date().toLocaleTimeString();
        const push = (chart, values) => {
            if (!chart) return;
            chart.data.labels.push(label);
            values.forEach((v, i) => chart.data.datasets[i].data.push(v));
            if (chart.data.labels.length > 60) {
                chart.data.labels.shift();
                chart.data.datasets.forEach(d => d.data.shift());
            }
            chart.update();
        };
        push(this.earChart, [earLeft, earRight]);
        push(this.confidenceChart, [confidence]);
    }

    drawOverlay(result) {
        const W = this.canvas.width;
        const H = this.canvas.height;
        const ctx = this.ctx;
        const threshold = this.monitor.earThreshold;

        if (!result.face_detected) {
            ctx.fillStyle = 'rgba(0, 0, 0, 0.55)';
            ctx.fillRect(5, 5, 170, 26);
            ctx.font = 'bold 13px "Courier New"';
            ctx.fillStyle = '#f59e0b';
            ctx.fillText('No face detected', 10, 23);
            return;
        }

        const earLeft = result.ear_left || 0;
        const earRight = result.ear_right || 0;

        const drawEyeRegion = (pts, ear) => {
            if (!pts || pts.length === 0) return;
            ctx.beginPath();
            ctx.moveTo(pts[0][0] * W, pts[0][1] * H);
            for (let i = 1; i < pts.length; i++) {
                ctx.lineTo(pts[i][0] * W, pts[i][1] * H);
            }
            ctx.closePath();
            ctx.strokeStyle = ear < threshold ? '#ef4444' : '#00d4ff';
            ctx.lineWidth = 2;
            ctx.stroke();

            ctx.fillStyle = '#00ff00';
            for (const [nx, ny] of pts) {
                ctx.beginPath();
                ctx.arc(nx * W, ny * H, 2, 0, Math.PI * 2);
                ctx.fill();
            }
        };
        drawEyeRegion(result.landmarks_left_eye, earLeft);
        drawEyeRegion(result.landmarks_right_eye, earRight);

        // EAR gauge at the bottom right (the FPS counter sits bottom left):
        // current average EAR against the closed-eye threshold
        const avgEar = (earLeft + earRight) / 2;
        const gaugeX = W - 260;
        const gaugeY = H - 24;
        const gaugeW = 130;
        ctx.fillStyle = 'rgba(0,0,0,0.55)';
        ctx.fillRect(gaugeX - 2, gaugeY - 2, gaugeW + 4, 16);
        ctx.fillStyle = avgEar < threshold ? '#ef4444' : '#10b981';
        ctx.fillRect(gaugeX, gaugeY, gaugeW * Math.min(avgEar / 0.5, 1.0), 12);
        ctx.fillStyle = '#ef4444';
        ctx.fillRect(gaugeX + gaugeW * Math.min(threshold / 0.5, 1.0) - 1, gaugeY - 2, 2, 16);
        ctx.fillStyle = '#ffffff';
        ctx.font = '10px "Courier New"';
        ctx.fillText(`EAR ${avgEar.toFixed(2)} thr:${threshold.toFixed(2)}`, gaugeX + gaugeW + 6, gaugeY + 11);

        ctx.fillStyle = 'rgba(0, 0, 0, 0.55)';
        ctx.fillRect(5, 5, 155, 70);
        ctx.font = 'bold 13px "Courier New"';
        ctx.fillStyle = earLeft < threshold ? '#ef4444' : '#00d4ff';
        ctx.fillText(`L-EAR: ${earLeft.toFixed(3)}`, 10, 25);
        ctx.fillStyle = earRight < threshold ? '#ef4444' : '#7c3aed';
        ctx.fillText(`R-EAR: ${earRight.toFixed(3)}`, 10, 45);
        ctx.fillStyle = '#a0aac0';
        ctx.fillText(`MAR:   ${(result.mar || 0).toFixed(3)}`, 10, 65);
    }

    drawPausedOverlay() {
        const ctx = this.ctx;
        ctx.fillStyle = 'rgba(0, 0, 0, 0.6)';
        ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
        ctx.fillStyle = '#ffffff';
        ctx.font = 'bold 18px "Courier New"';
        ctx.textAlign = 'center';
        ctx.fillText('Paused while the tab is hidden', this.canvas.width / 2, this.canvas.height / 2);
        ctx.textAlign = 'start';
    }

    updateStatsLoop = () => {
        if (!this.isMonitoring) return;
        this.updateStats();
        setTimeout(this.updateStatsLoop, 1000);
    };

    updateStats() {
        if (!this.sessionStart) return;
        const elapsed = Math.floor((Date.now() - this.sessionStart) / 1000);
        const minutes = Math.floor(elapsed / 60);
        const seconds = elapsed % 60;
        this.durationEl.textContent = `${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}`;

        if (this.fatigueChart && this.lastStats && !this.paused) {
            const chart = this.fatigueChart;
            chart.data.labels.push(new Date().toLocaleTimeString());
            chart.data.datasets[0].data.push(this.lastStats.fatigue);
            if (chart.data.labels.length > 600) {        // last 10 minutes
                chart.data.labels.shift();
                chart.data.datasets[0].data.shift();
            }
            chart.update();
        }

        const avg = values => values.reduce((a, b) => a + b, 0) / values.length;
        if (this.confidenceValues.length > 0) {
            this.avgConfidenceEl.textContent = (avg(this.confidenceValues) * 100).toFixed(1) + '%';
        }
        if (this.perclosValues.length > 0) {
            this.avgPerclosEl.textContent = (avg(this.perclosValues) * 100).toFixed(1) + '%';
        }
    }

    renderReport() {
        const r = this.recorder;
        if (!r || r.samples.length === 0) return;
        const s = r.summary();
        const pct = v => (v === null ? '--' : `${(v * 100).toFixed(1)}%`);
        const num = (v, d = 0) => (v === null ? '--' : v.toFixed(d));
        const items = [
            ['Duration', formatDuration(s.durationMs)],
            ['Warnings', s.warnings],
            ['Disputed (still counted)', s.disputed],
            ['Avg PERCLOS', pct(s.avgPerclos)],
            ['Avg fatigue', num(s.avgFatigue)],
            ['Max fatigue', num(s.maxFatigue)],
            ['Blinks / min', num(s.avgBlinkRate, 1)],
            ['Slow blinks', `${s.slowBlinks} of ${s.blinks}`],
            ['Nods', s.nods],
            ['Yawns', s.yawns],
            ['Eyes closed > 0.5 s', s.longClosures],
            ['Microsleeps', s.microsleeps],
        ];
        this.reportSummaryEl.replaceChildren(...items.map(([label, value]) => {
            const div = document.createElement('div');
            const strong = document.createElement('strong');
            strong.textContent = value;
            div.append(strong, label);
            return div;
        }));
        this.reportTimelineEl.innerHTML = r.timelineSVG();   // built from our own numbers; messages are escaped
        this.reportWarningsEl.replaceChildren(...r.alerts.map(a => {
            const li = document.createElement('li');
            li.textContent = `${formatDuration(a.t - r.start)}  ${a.message}${a.disputed ? ' (disputed by driver)' : ''}`;
            return li;
        }));
        this.reportEl.hidden = false;
    }

    csvFileName() {
        const stamp = new Date(this.recorder.start).toISOString().slice(0, 16).replace(/[:T]/g, '-');
        return `driver-session-${stamp}.csv`;
    }

    downloadCsv() {
        if (!this.recorder) return;
        const blob = new Blob([this.recorder.toCSV()], { type: 'text/csv' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = this.csvFileName();
        a.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
    }

    // Sharing is always the driver's choice: the phone's share sheet if there
    // is one, otherwise an email draft with the summary
    async shareReport() {
        if (!this.recorder) return;
        const text = this.recorder.summaryText();
        const file = new File([this.recorder.toCSV()], this.csvFileName(), { type: 'text/csv' });
        try {
            if (navigator.canShare && navigator.canShare({ files: [file] })) {
                await navigator.share({ title: 'Driver alertness session', text, files: [file] });
                return;
            }
            if (navigator.share) {
                await navigator.share({ title: 'Driver alertness session', text });
                return;
            }
        } catch (err) {
            if (err.name === 'AbortError') return;   // the driver closed the share sheet
            this.log(`Share failed: ${err.message}`);
        }
        window.location.href = `mailto:?subject=${encodeURIComponent('Driver alertness session')}&body=${encodeURIComponent(text)}`;
    }

    log(message) {
        const line = `[${new Date().toLocaleTimeString()}] ${message}`;
        const lines = (line + '\n' + this.debugOutput.textContent).split('\n');
        this.debugOutput.textContent = lines.slice(0, 20).join('\n');
    }
}

document.addEventListener('DOMContentLoaded', () => {
    window.dashboard = new DashboardManager();
});
