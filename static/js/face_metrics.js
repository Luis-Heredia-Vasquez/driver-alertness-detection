/**
 * Face measurements computed in the browser from MediaPipe Face Landmarker
 * output. This is a line by line port of src/preprocessing/landmark_extractor.py
 * so both versions give the same numbers for the same landmarks
 * (tests/fixtures/face_metrics_parity.json checks that from both sides).
 *
 * No DOM code here, so Node can load it for the tests.
 */

// Same MediaPipe face mesh indices as the Python version
const LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144];
const RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380];
// Inner lip points in EAR order: left corner, two upper, right corner, two lower
const MOUTH_INDICES = [78, 82, 312, 308, 317, 87];

// Mean pixel brightness (0-255) below which landmarks get unreliable
const LOW_LIGHT_BRIGHTNESS = 40.0;

function dist(a, b) {
    return Math.hypot(a[0] - b[0], a[1] - b[1]);
}

/**
 * Six point aspect ratio: (|p2-p6| + |p3-p5|) / (2 |p1-p4|).
 * Used for both the eyes (EAR) and the mouth (MAR). Returns 0 when p1 == p4.
 */
function aspectRatio(points) {
    if (!points || points.length !== 6) throw new Error('need exactly 6 points');
    const a = dist(points[1], points[5]);
    const b = dist(points[2], points[4]);
    const c = dist(points[0], points[3]);
    if (c === 0) return 0.0;
    return (a + b) / (2.0 * c);
}

const computeEar = aspectRatio;
const computeMar = aspectRatio;

/** Map an Euler angle into [-90, 90], same as wrap_angle in Python. */
function wrapAngle(angle) {
    while (angle > 90.0) angle -= 180.0;
    while (angle < -90.0) angle += 180.0;
    return angle;
}

/**
 * Euler angles (degrees) of a 3x3 rotation matrix given as rows, for
 * R = Rz(roll) * Ry(yaw) * Rx(pitch). After wrapAngle this matches what
 * cv2.decomposeProjectionMatrix returns in the Python version.
 */
function rotationToEuler(R) {
    const deg = 180 / Math.PI;
    const sy = Math.hypot(R[0][0], R[1][0]);
    return [
        wrapAngle(Math.atan2(R[2][1], R[2][2]) * deg),
        wrapAngle(Math.atan2(-R[2][0], sy) * deg),
        wrapAngle(Math.atan2(R[1][0], R[0][0]) * deg),
    ];
}

/**
 * Head pose from Face Landmarker's facial transformation matrix
 * (4x4, column major). MediaPipe's camera has y up and looks down -z;
 * flipping y and z puts it in OpenCV's camera frame, which is what the
 * Python solvePnP version uses, so the signs of pitch, yaw and roll agree.
 */
function headPoseFromMatrix(data) {
    const m = (row, col) => data[col * 4 + row];
    const R = [
        [m(0, 0), m(0, 1), m(0, 2)],
        [-m(1, 0), -m(1, 1), -m(1, 2)],
        [-m(2, 0), -m(2, 1), -m(2, 2)],
    ];
    return rotationToEuler(R);
}

/**
 * Mean brightness (0-255) of RGBA pixels, e.g. ImageData.data. Uses OpenCV's
 * fixed point BGR2GRAY formula so it matches frame_brightness() exactly.
 */
function frameBrightness(rgba) {
    const n = Math.floor(rgba.length / 4);
    if (n === 0) return 0.0;
    let sum = 0;
    for (let i = 0; i < n * 4; i += 4) {
        sum += (rgba[i] * 9798 + rgba[i + 1] * 19235 + rgba[i + 2] * 3735 + 16384) >> 15;
    }
    return sum / n;
}

/** 0 at or below `low`, 1 at or above `high`, linear in between. */
function ramp(value, low, high) {
    if (high <= low) return value >= high ? 1.0 : 0.0;
    return Math.min(1.0, Math.max(0.0, (value - low) / (high - low)));
}

// Like Python's round(x, 3): toFixed rounds the exact binary value, so
// 0.8115 (stored as 0.81149999...) becomes 0.811, not 0.812.
function round3(x) {
    return Number(x.toFixed(3));
}

/**
 * How much to trust this frame's eye and mouth measurements, from 0 to 1:
 * small (far away) faces, heads turned away and dark images score lower.
 */
function trackingConfidence(faceDetected, faceWidth, yaw, pitch, brightness) {
    if (!faceDetected) return 0.0;
    const size = ramp(faceWidth, 0.08, 0.20);
    const yawScore = 1.0 - ramp(Math.abs(yaw), 20.0, 45.0);
    const pitchScore = 1.0 - ramp(Math.abs(pitch), 20.0, 40.0);
    const light = ramp(brightness, 25.0, 70.0);
    return round3(size * yawScore * pitchScore * light);
}

function faceWidth(face) {
    let lo = Infinity;
    let hi = -Infinity;
    for (const p of face) {
        if (p.x < lo) lo = p.x;
        if (p.x > hi) hi = p.x;
    }
    return hi - lo;
}

function pixelPoints(face, indices, width, height) {
    return indices.map(i => [face[i].x * width, face[i].y * height]);
}

/**
 * Turn one Face Landmarker result into the same metrics object the Python
 * /predict endpoint returns, so the alert logic works with either one.
 *
 * result: {faceLandmarks: [[{x, y, z}]], facialTransformationMatrixes: [{data}]}
 * width, height: size of the video frame in pixels
 * brightness: frameBrightness() of the same frame
 */
function faceMetrics(result, width, height, brightness) {
    const metrics = {
        ear_left: 0.0,
        ear_right: 0.0,
        mar: 0.0,
        pitch: 0.0,
        yaw: 0.0,
        roll: 0.0,
        perclos: 0.0,
        confidence: 0.0,
        face_detected: false,
        num_faces: 0,
        brightness: Math.round(brightness * 10) / 10,
        low_light: brightness < LOW_LIGHT_BRIGHTNESS,
        landmarks_available: true,
    };
    const faces = (result && result.faceLandmarks) || [];
    if (faces.length === 0) return metrics;

    // With more than one face (a passenger, a photo), track the largest one
    const widths = faces.map(faceWidth);
    let best = 0;
    widths.forEach((w, i) => { if (w > widths[best]) best = i; });
    const face = faces[best];

    let pitch = 0.0, yaw = 0.0, roll = 0.0;
    const matrices = result.facialTransformationMatrixes || [];
    if (matrices[best] && matrices[best].data && matrices[best].data.length === 16) {
        [pitch, yaw, roll] = headPoseFromMatrix(matrices[best].data);
    }

    Object.assign(metrics, {
        ear_left: computeEar(pixelPoints(face, LEFT_EYE_INDICES, width, height)),
        ear_right: computeEar(pixelPoints(face, RIGHT_EYE_INDICES, width, height)),
        mar: computeMar(pixelPoints(face, MOUTH_INDICES, width, height)),
        pitch, yaw, roll,
        face_detected: true,
        num_faces: faces.length,
        confidence: trackingConfidence(true, widths[best], yaw, pitch, brightness),
        landmarks_left_eye: LEFT_EYE_INDICES.map(i => [face[i].x, face[i].y]),
        landmarks_right_eye: RIGHT_EYE_INDICES.map(i => [face[i].x, face[i].y]),
    });
    return metrics;
}

if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
        LEFT_EYE_INDICES, RIGHT_EYE_INDICES, MOUTH_INDICES, LOW_LIGHT_BRIGHTNESS,
        computeEar, computeMar, wrapAngle, rotationToEuler, headPoseFromMatrix,
        frameBrightness, ramp, trackingConfidence, faceMetrics,
    };
}
