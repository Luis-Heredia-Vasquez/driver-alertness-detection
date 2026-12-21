/**
 * Runs MediaPipe Face Landmarker in the browser (WebAssembly, GPU when
 * available) and turns each video frame into the metrics in face_metrics.js.
 * Frames are processed on this device; nothing is uploaded.
 */

const TASKS_VISION_URL = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0';
const FACE_MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

// Brightness only needs a rough average, so measure a tiny copy of the frame
const BRIGHTNESS_WIDTH = 64;
const BRIGHTNESS_HEIGHT = 48;

class FaceTracker {
    constructor() {
        this.landmarker = null;
        this.loading = null;
        this.delegate = null;
        this.lastTimestamp = -1;
        this.brightnessCanvas = document.createElement('canvas');
        this.brightnessCanvas.width = BRIGHTNESS_WIDTH;
        this.brightnessCanvas.height = BRIGHTNESS_HEIGHT;
        this.brightnessCtx = this.brightnessCanvas.getContext('2d', { willReadFrequently: true });
    }

    get ready() {
        return this.landmarker !== null;
    }

    /** Download the library and model once. A failed load can be retried. */
    load() {
        if (!this.loading) {
            this.loading = this.createLandmarker().catch(err => {
                this.loading = null;
                throw err;
            });
        }
        return this.loading;
    }

    async createLandmarker() {
        const vision = await import(`${TASKS_VISION_URL}/vision_bundle.mjs`);
        const fileset = await vision.FilesetResolver.forVisionTasks(`${TASKS_VISION_URL}/wasm`);
        const options = delegate => ({
            baseOptions: { modelAssetPath: FACE_MODEL_URL, delegate },
            runningMode: 'VIDEO',
            numFaces: 2,    // same as the Python version: notice a passenger, track the driver
            minFaceDetectionConfidence: 0.5,
            minFacePresenceConfidence: 0.5,
            minTrackingConfidence: 0.5,
            outputFacialTransformationMatrixes: true,
        });
        try {
            this.landmarker = await vision.FaceLandmarker.createFromOptions(fileset, options('GPU'));
            this.delegate = 'GPU';
        } catch (err) {
            // Some machines have no usable WebGL; the CPU path is slower but works
            this.landmarker = await vision.FaceLandmarker.createFromOptions(fileset, options('CPU'));
            this.delegate = 'CPU';
        }
    }

    /** Analyse the current video frame. Returns the same fields as the Python /predict API. */
    detect(video, nowMs) {
        // detectForVideo needs strictly increasing timestamps
        const timestamp = Math.max(nowMs, this.lastTimestamp + 1);
        this.lastTimestamp = timestamp;
        const result = this.landmarker.detectForVideo(video, timestamp);
        return faceMetrics(result, video.videoWidth, video.videoHeight, this.measureBrightness(video));
    }

    measureBrightness(video) {
        this.brightnessCtx.drawImage(video, 0, 0, BRIGHTNESS_WIDTH, BRIGHTNESS_HEIGHT);
        return frameBrightness(this.brightnessCtx.getImageData(0, 0, BRIGHTNESS_WIDTH, BRIGHTNESS_HEIGHT).data);
    }
}
