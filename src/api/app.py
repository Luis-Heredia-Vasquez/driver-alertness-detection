import os
import threading
import time
from flask import Flask, request, render_template, jsonify
from src.api.inference import InferenceEngine
from src.utils.logger import get_logger
import numpy as np
import base64
import io

logger = get_logger(__name__)

# Mean pixel brightness (0-255) below which landmarks get unreliable
LOW_LIGHT_BRIGHTNESS = 40.0

# Try to import heavy dependencies
try:
    import cv2
    HAS_CV2 = True
except Exception:
    HAS_CV2 = False

try:
    from src.preprocessing.landmark_extractor import (
        FrameProcessor, LEFT_EYE_INDICES, RIGHT_EYE_INDICES,
        frame_brightness, tracking_confidence)
    HAS_LANDMARK_EXTRACTOR = True
except Exception:
    HAS_LANDMARK_EXTRACTOR = False


def _load_env_defaults(example_path: str = None) -> None:
    """Load environment defaults from a .env.example file if env vars missing.

    This is a lightweight parser that sets os.environ only for missing keys.
    """
    if example_path is None:
        example_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '.env.example'))
    if not os.path.exists(example_path):
        return
    with open(example_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            k, v = line.split('=', 1)
            if k not in os.environ:
                os.environ[k] = v


def decode_image_from_base64(image_data_url: str) -> np.ndarray | None:
    """Decode a base64 image data URL to numpy array (BGR)."""
    if not HAS_CV2:
        return None
    try:
        # Remove data URL prefix if present
        if ',' in image_data_url:
            image_data_url = image_data_url.split(',')[1]
        # Decode base64
        image_bytes = base64.b64decode(image_data_url)
        # Convert to numpy array
        nparr = np.frombuffer(image_bytes, np.uint8)
        # Decode image
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        return frame
    except Exception as e:
        logger.error(f'Error decoding image: {e}')
        return None


def create_app():
    _load_env_defaults()
    templates_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'templates'))
    static_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'static'))
    app = Flask(__name__, template_folder=templates_dir, static_folder=static_dir)
    model_path = os.environ.get('MODEL_PATH', 'model_weights.pth')
    app.config['MODEL_PATH'] = model_path
    app.inference = InferenceEngine(model_path=model_path)

    # Initialize landmark processor if available
    frame_processor = None
    if HAS_LANDMARK_EXTRACTOR:
        try:
            frame_processor = FrameProcessor(static_image_mode=False, refine_landmarks=True)
            app.frame_processor = frame_processor
            # MediaPipe graphs are not thread safe and gunicorn runs threaded workers
            app.frame_lock = threading.Lock()
            logger.info('Landmark extractor initialized')
        except Exception as e:
            logger.warning(f'Failed to initialize FrameProcessor: {e}')
            frame_processor = None

    @app.route('/')
    def index():
        return render_template('index.html')

    @app.route('/fleet.html')
    def fleet():
        """Fleet dashboard demo with generated data."""
        return render_template('fleet.html')

    @app.route('/health')
    def health():
        """Health check endpoint."""
        return jsonify({
            'status': 'healthy',
            'timestamp': time.time(),
            'mediapipe_available': HAS_LANDMARK_EXTRACTOR
        })

    @app.route('/predict', methods=['POST'])
    def predict():
        """Process image and return facial metrics."""
        try:
            payload = request.get_json(force=True)
            image_data = payload.get('data', '')

            if not image_data:
                return jsonify({'error': 'No image data provided'}), 400

            # Decode image
            frame = decode_image_from_base64(image_data)
            if frame is None:
                return jsonify({'error': 'Failed to decode image'}), 400

            # Every key is always present so the dashboard can rely on the schema.
            # PERCLOS needs a time window, so the dashboard computes it across frames;
            # a single frame always reports 0 here.
            metrics = {
                'ear_left': 0.0,
                'ear_right': 0.0,
                'mar': 0.0,
                'pitch': 0.0,
                'yaw': 0.0,
                'roll': 0.0,
                'perclos': 0.0,
                'confidence': 0.0,
                'face_detected': False,
                'num_faces': 0,
                'brightness': 0.0,
                'low_light': False,
                'landmarks_available': HAS_LANDMARK_EXTRACTOR,
            }

            processor = getattr(app, 'frame_processor', None)
            if processor is None:
                # Without MediaPipe there is nothing to measure; say so instead of guessing.
                return jsonify(metrics)

            brightness = frame_brightness(frame)
            metrics['brightness'] = round(brightness, 1)
            metrics['low_light'] = brightness < LOW_LIGHT_BRIGHTNESS

            try:
                with app.frame_lock:
                    features = processor.process(frame)
            except Exception as e:
                logger.error(f'Error processing landmarks: {e}')
                return jsonify(metrics)

            if not features.face_detected:
                return jsonify(metrics)

            metrics.update({
                'ear_left': float(features.ear_left),
                'ear_right': float(features.ear_right),
                'mar': float(features.mar),
                'pitch': float(features.pitch),
                'yaw': float(features.yaw),
                'roll': float(features.roll),
                'face_detected': True,
                'num_faces': int(features.num_faces),
                'confidence': tracking_confidence(True, features.face_width, features.yaw,
                                                  features.pitch, brightness),
            })

            # Eye landmark coordinates (normalized 0-1) for the dashboard overlay
            lm = features.landmarks
            if lm is not None and lm.shape[0] >= 468:
                metrics['landmarks_left_eye'] = [
                    [float(lm[i][0]), float(lm[i][1])] for i in LEFT_EYE_INDICES
                ]
                metrics['landmarks_right_eye'] = [
                    [float(lm[i][0]), float(lm[i][1])] for i in RIGHT_EYE_INDICES
                ]

            return jsonify(metrics)
        except Exception as e:
            logger.error(f'Prediction error: {e}')
            return jsonify({'error': str(e)}), 500

    return app

app = create_app()

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
