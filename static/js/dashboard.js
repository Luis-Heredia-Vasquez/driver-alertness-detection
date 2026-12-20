/**
 * Driver Alertness Monitoring Dashboard
 * Real-time webcam feed with facial landmark detection and alertness analysis
 */

class DashboardManager {
    constructor() {
        this.isMonitoring = false;
        this.video = null;
        this.canvas = null;
        this.ctx = null;
        this.drawRaf = null;
        this.lastResult = null;
        this.frameCount = 0;
        this.lastFrameTime = Date.now();
        this.fps = 0;

        // earHistory kept for alert logic; charts manage their own labels/data
        this.earHistory = [];
        this.maxHistorySize = 300;

        // Statistics
        this.sessionStart = null;
        this.alertCount = 0;
        this.confidenceValues = [];
        this.perclosValues = [];
        this.lastAlertStatus = 'idle';

        // Chart instances
        this.earChart = null;
        this.confidenceChart = null;

        // Alert settings. Everything is time based, so it works at any frame rate.
        this.calibrationMs = 3000;        // learn this user's open-eye EAR first
        this.closedRatio = 0.7;           // eyes count as closed below 70% of that baseline
        this.minEarThreshold = 0.12;
        this.maxEarThreshold = 0.22;
        this.earThreshold = 0.18;         // replaced after calibration
        this.eyesClosedAlertMs = 500;     // longer than a normal blink
        this.microsleepMs = 1500;
        this.perclosWindowMs = 30000;
        this.drowsyPerclos = 0.2;         // eyes closed 20% of the last 30 s
        this.yawnMar = 0.5;
        this.yawnMs = 1500;
        this.resetAlertState();

        this.initializeUI();
    }

    initializeUI() {
        this.video = null; // created dynamically in start()
        this.canvas = document.getElementById('overlay');
        this.ctx = this.canvas.getContext('2d');

        this.startBtn = document.getElementById('startBtn');
        this.stopBtn = document.getElementById('stopBtn');
        this.alertBanner = document.getElementById('alertBanner');
        this.alertStatus = document.getElementById('alertStatus');
        this.alertMessage = document.getElementById('alertMessage');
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

        this.initializeCharts();
    }

    initializeCharts() {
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

        const earCtx = document.getElementById('earChart').getContext('2d');
        this.earChart = new Chart(earCtx, {
            type: 'line',
            data: {
                labels: [],
                datasets: [
                    {
                        label: 'Left EAR',
                        data: [],
                        borderColor: '#00d4ff',
                        borderWidth: 2,
                        pointRadius: 0,
                        tension: 0.4,
                        fill: false
                    },
                    {
                        label: 'Right EAR',
                        data: [],
                        borderColor: '#7c3aed',
                        borderWidth: 2,
                        pointRadius: 0,
                        tension: 0.4,
                        fill: false
                    },
                ]
            },
            options: {
                ...commonOptions,
                scales: {
                    x: { display: false },
                    y: { min: 0, max: 0.5 }
                }
            }
        });

        const confCtx = document.getElementById('confidenceChart').getContext('2d');
        this.confidenceChart = new Chart(confCtx, {
            type: 'line',
            data: {
                labels: [],
                datasets: [
                    {
                        label: 'Confidence',
                        data: [],
                        borderColor: '#10b981',
                        borderWidth: 2,
                        pointRadius: 0,
                        tension: 0.4,
                        fill: false
                    }
                ]
            },
            options: {
                ...commonOptions,
                scales: {
                    x: { display: false },
                    y: { min: 0, max: 1.0 }
                }
            }
        });
    }

    async start() {
        try {
            this.log('Starting monitoring...');

            // Create video element in JS — does not need to be in the DOM
            const video = document.createElement('video');
            video.autoplay = true;
            video.playsInline = true;
            video.muted = true;
            this.video = video;

            navigator.mediaDevices.getUserMedia({ video: true }).then(stream => {
                video.srcObject = stream;
                video.play();
                video.addEventListener('playing', () => {
                    this.canvas.width = video.videoWidth || 640;
                    this.canvas.height = video.videoHeight || 480;
                    this.log(`Video playing at ${this.canvas.width}x${this.canvas.height}`);

                    const drawFrame = () => {
                        if (!this.isMonitoring) return;
                        this.ctx.drawImage(video, 0, 0, this.canvas.width, this.canvas.height);
                        if (this.lastResult) this.drawOverlay(this.lastResult);
                        this.drawRaf = requestAnimationFrame(drawFrame);
                    };
                    drawFrame();
                });
            }).catch(err => {
                this.log(`Camera error: ${err.message}`);
                alert('Failed to access webcam: ' + err.message);
            });

            this.isMonitoring = true;
            this.sessionStart = Date.now();
            this.alertCount = 0;
            this.confidenceValues = [];
            this.perclosValues = [];
            this.earHistory = [];
            this.lastResult = null;
            this.resetAlertState();

            // Clear chart data for fresh session
            this.earChart.data.labels = [];
            this.earChart.data.datasets.forEach(ds => { ds.data = []; });
            this.confidenceChart.data.labels = [];
            this.confidenceChart.data.datasets.forEach(ds => { ds.data = []; });

            this.startBtn.disabled = true;
            this.stopBtn.disabled = false;

            this.captureLoop();
            this.updateStatsLoop();
        } catch (err) {
            this.log(`Error: ${err.message}`);
            alert('Failed to access webcam: ' + err.message);
        }
    }

    stop() {
        this.isMonitoring = false;
        if (this.drawRaf) {
            cancelAnimationFrame(this.drawRaf);
            this.drawRaf = null;
        }
        if (this.video.srcObject) {
            this.video.srcObject.getTracks().forEach(t => t.stop());
            this.video.srcObject = null;
        }
        this.startBtn.disabled = false;
        this.stopBtn.disabled = true;
        this.setAlertStatus('idle', 'System stopped');
        this.log('Monitoring stopped');
    }

    // Runs at 10 Hz — captures and sends every frame to the backend
    captureLoop = async () => {
        if (!this.isMonitoring) return;

        try {
            const imageData = this.canvas.toDataURL('image/jpeg', 0.8);
            this.sendPredictionRequest(imageData);

            this.frameCount++;
            const now = Date.now();
            const elapsed = now - this.lastFrameTime;
            if (elapsed >= 1000) {
                this.fps = (this.frameCount * 1000) / elapsed;
                this.fpsCounter.textContent = `FPS: ${this.fps.toFixed(1)}`;
                this.frameCounter.textContent = `Frames: ${this.frameCount}`;
                this.frameCount = 0;
                this.lastFrameTime = now;
            }
        } catch (err) {
            this.log(`Capture error: ${err.message}`);
        }

        setTimeout(this.captureLoop, 100);
    };

    async sendPredictionRequest(imageData) {
        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ data: imageData })
            });

            if (!response.ok) {
                this.log(`Server error: ${response.status}`);
                return;
            }

            const result = await response.json();
            this.processPredictionResult(result);
        } catch (err) {
            this.log(`Prediction error: ${err.message}`);
        }
    }

    resetAlertState() {
        this.calibrationStart = null;
        this.calibrationSamples = [];
        this.calibrated = false;
        this.earThreshold = 0.18;
        this.closedSince = null;
        this.yawnSince = null;
        this.closedHistory = [];          // {t, closed} for PERCLOS
    }

    processPredictionResult(result) {
        const earLeft = result.ear_left || 0;
        const earRight = result.ear_right || 0;
        const mar = result.mar || 0;
        const avgEar = (earLeft + earRight) / 2;
        const confidence = result.confidence || 0;

        this.earLeftEl.textContent = earLeft.toFixed(3);
        this.earRightEl.textContent = earRight.toFixed(3);
        this.marEl.textContent = mar.toFixed(3);
        this.lastResult = result;

        const faceFound = Boolean(result.landmarks_left_eye) && avgEar > 0;
        if (!faceFound) {
            this.closedSince = null;
            this.yawnSince = null;
            this.showStatus('idle', 'No face detected');
            return;
        }

        this.earHistory.push(avgEar);
        this.confidenceValues.push(confidence);
        if (this.earHistory.length > this.maxHistorySize) {
            this.earHistory.shift();
        }
        this.updateCharts(earLeft, earRight, confidence);

        const now = Date.now();
        if (!this.calibrated) {
            this.calibrate(avgEar, now);
            return;
        }
        this.updateAlertStatus(avgEar, mar, now);
    }

    // Learn the user's normal open-eye EAR, since it varies with face shape, glasses and camera angle
    calibrate(avgEar, now) {
        if (this.calibrationStart === null) this.calibrationStart = now;
        this.calibrationSamples.push(avgEar);
        if (now - this.calibrationStart < this.calibrationMs) {
            this.showStatus('idle', 'Calibrating: look at the camera with your eyes open');
            return;
        }
        const sorted = [...this.calibrationSamples].sort((a, b) => a - b);
        const baseline = sorted[Math.floor(sorted.length / 2)];
        const threshold = baseline * this.closedRatio;
        this.earThreshold = Math.min(this.maxEarThreshold, Math.max(this.minEarThreshold, threshold));
        this.calibrated = true;
        this.log(`Calibrated: open-eye EAR ${baseline.toFixed(3)}, closed below ${this.earThreshold.toFixed(3)}`);
    }

    updateAlertStatus(avgEar, mar, now) {
        const closed = avgEar < this.earThreshold;

        this.closedHistory.push({ t: now, closed });
        while (this.closedHistory.length && now - this.closedHistory[0].t > this.perclosWindowMs) {
            this.closedHistory.shift();
        }
        const span = now - this.closedHistory[0].t;
        const perclos = span >= 5000
            ? this.closedHistory.filter(f => f.closed).length / this.closedHistory.length
            : 0;
        this.perclosEl.textContent = (perclos * 100).toFixed(1) + '%';
        this.perclosValues.push(perclos);

        this.closedSince = closed ? (this.closedSince ?? now) : null;
        this.yawnSince = mar > this.yawnMar ? (this.yawnSince ?? now) : null;
        const closedMs = this.closedSince === null ? 0 : now - this.closedSince;
        const yawnMs = this.yawnSince === null ? 0 : now - this.yawnSince;

        if (closedMs >= this.microsleepMs) {
            this.showStatus('microsleep', '⚠️ MICROSLEEP DETECTED - WAKE UP!');
        } else if (closedMs >= this.eyesClosedAlertMs) {
            this.showStatus('alert', '⚠️ ALERT - Eyes Closed');
        } else if (perclos >= this.drowsyPerclos) {
            this.showStatus('drowsy', `⚠️ DROWSY - Eyes closed ${(perclos * 100).toFixed(0)}% of the last 30 s`);
        } else if (yawnMs >= this.yawnMs) {
            this.showStatus('drowsy', '⚠️ DROWSY - Yawning');
        } else {
            this.showStatus('normal', '✓ Normal - Eyes Open');
        }
    }

    showStatus(status, message) {
        if (status === this.lastAlertStatus && message === this.alertMessage.textContent) return;
        const isAlarm = s => s === 'alert' || s === 'microsleep';
        if (isAlarm(status) && !isAlarm(this.lastAlertStatus)) {
            this.alertCount++;
        }
        this.lastAlertStatus = status;
        this.setAlertStatus(status, message);
    }

    setAlertStatus(status, message) {
        this.alertBanner.className = `alert-banner alert-${status}`;
        this.alertStatus.textContent = status.toUpperCase();
        this.alertMessage.textContent = message;
        this.alertCountEl.textContent = this.alertCount;
    }

    updateCharts(earLeft, earRight, confidence) {
        const label = new Date().toLocaleTimeString();

        this.earChart.data.labels.push(label);
        this.earChart.data.datasets[0].data.push(earLeft);
        this.earChart.data.datasets[1].data.push(earRight);
        if (this.earChart.data.labels.length > 60) {
            this.earChart.data.labels.shift();
            this.earChart.data.datasets.forEach(d => d.data.shift());
        }
        this.earChart.update();

        this.confidenceChart.data.labels.push(label);
        this.confidenceChart.data.datasets[0].data.push(confidence);
        if (this.confidenceChart.data.labels.length > 60) {
            this.confidenceChart.data.labels.shift();
            this.confidenceChart.data.datasets.forEach(d => d.data.shift());
        }
        this.confidenceChart.update();
    }

    drawOverlay(result) {
        const W = this.canvas.width;
        const H = this.canvas.height;
        const ctx = this.ctx;
        const earLeft = result.ear_left || 0;
        const earRight = result.ear_right || 0;

        // Draw eye landmark polygons and dots
        const drawEyeRegion = (pts, ear) => {
            if (!pts || pts.length === 0) return;
            const belowThreshold = ear < this.earThreshold;

            ctx.beginPath();
            ctx.moveTo(pts[0][0] * W, pts[0][1] * H);
            for (let i = 1; i < pts.length; i++) {
                ctx.lineTo(pts[i][0] * W, pts[i][1] * H);
            }
            ctx.closePath();
            ctx.strokeStyle = belowThreshold ? '#ef4444' : '#00d4ff';
            ctx.lineWidth = 2;
            ctx.stroke();

            ctx.fillStyle = '#00ff00';
            for (const [nx, ny] of pts) {
                ctx.beginPath();
                ctx.arc(nx * W, ny * H, 2, 0, Math.PI * 2);
                ctx.fill();
            }
        };

        if (result.landmarks_left_eye)  drawEyeRegion(result.landmarks_left_eye,  earLeft);
        if (result.landmarks_right_eye) drawEyeRegion(result.landmarks_right_eye, earRight);

        // EAR gauge bar at bottom-left: shows current avg EAR vs threshold
        const avgEar = (earLeft + earRight) / 2;
        const gaugeX = 10;
        const gaugeY = H - 24;
        const gaugeW = 130;
        const earFrac   = Math.min(avgEar / 0.5, 1.0);
        const threshFrac = Math.min(this.earThreshold / 0.5, 1.0);

        ctx.fillStyle = 'rgba(0,0,0,0.55)';
        ctx.fillRect(gaugeX - 2, gaugeY - 2, gaugeW + 4, 16);
        ctx.fillStyle = avgEar < this.earThreshold ? '#ef4444' : '#10b981';
        ctx.fillRect(gaugeX, gaugeY, gaugeW * earFrac, 12);
        ctx.fillStyle = '#ef4444';
        ctx.fillRect(gaugeX + gaugeW * threshFrac - 1, gaugeY - 2, 2, 16);
        ctx.fillStyle = '#ffffff';
        ctx.font = '10px "Courier New"';
        ctx.fillText(`EAR ${avgEar.toFixed(2)} thr:${this.earThreshold.toFixed(2)}`, gaugeX + gaugeW + 6, gaugeY + 11);

        // Info box top-left
        ctx.fillStyle = 'rgba(0, 0, 0, 0.55)';
        ctx.fillRect(5, 5, 155, 70);
        ctx.font = 'bold 13px "Courier New"';
        ctx.fillStyle = earLeft  < this.earThreshold ? '#ef4444' : '#00d4ff';
        ctx.fillText(`L-EAR: ${earLeft.toFixed(3)}`,  10, 25);
        ctx.fillStyle = earRight < this.earThreshold ? '#ef4444' : '#7c3aed';
        ctx.fillText(`R-EAR: ${earRight.toFixed(3)}`, 10, 45);
        ctx.fillStyle = '#a0aac0';
        ctx.fillText(`MAR:   ${(result.mar || 0).toFixed(3)}`, 10, 65);
    }

    updateStatsLoop = () => {
        if (this.isMonitoring) {
            this.updateStats();
            setTimeout(this.updateStatsLoop, 1000);
        }
    };

    updateStats() {
        if (!this.sessionStart) return;

        const elapsed = Math.floor((Date.now() - this.sessionStart) / 1000);
        const minutes = Math.floor(elapsed / 60);
        const seconds = elapsed % 60;
        this.durationEl.textContent = `${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}`;

        if (this.confidenceValues.length > 0) {
            const avgConf = this.confidenceValues.reduce((a, b) => a + b) / this.confidenceValues.length;
            this.avgConfidenceEl.textContent = (avgConf * 100).toFixed(1) + '%';
        }

        if (this.perclosValues.length > 0) {
            const avgPerclos = this.perclosValues.reduce((a, b) => a + b) / this.perclosValues.length;
            this.avgPerclosEl.textContent = (avgPerclos * 100).toFixed(1) + '%';
        }
    }

    log(message) {
        const time = new Date().toLocaleTimeString();
        const line = `[${time}] ${message}`;
        this.debugOutput.textContent = line + '\n' + this.debugOutput.textContent;
        const lines = this.debugOutput.textContent.split('\n');
        if (lines.length > 20) {
            this.debugOutput.textContent = lines.slice(0, 20).join('\n');
        }
    }
}

// Initialize on page load
document.addEventListener('DOMContentLoaded', () => {
    window.dashboard = new DashboardManager();
});
