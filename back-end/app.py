"""
app.py — SkinCare.AI Flask Application
Slim entry point: configuration, data loading, and routes only.
All business logic lives in validators.py, recommender.py, and routine.py.
"""

import os
import tempfile
import pandas as pd
import joblib
import h5py
import numpy as np
from PIL import Image, ImageOps
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from google.cloud import storage

from validators import validate_profile
from recommender import recommend_products, precompute_product_features
from routine import generate_routine_response

# --- CONFIGURATION & DATA LOADING ---
base_dir = os.path.dirname(os.path.abspath(__file__))
frontend_dir = os.path.join(base_dir, '../front-end')
data_dir = os.path.join(base_dir, '../data')
model_path = os.path.join(base_dir, 'trained_skincare_model.joblib')
scan_model_path = os.path.join(base_dir, 'skin_defect_detection_model_augmented.h5')
scan_model_weights = {}
scan_model_classes = ['Acne', 'Dark Spots', 'Wrinkles']
scan_confidence_threshold = 0.65
scan_no_detection_label = 'No visible concern detected'
recommender_model_gcs_uri = os.environ.get('SKIN_RECOMMENDER_MODEL_GCS_URI')
scan_model_gcs_uri = os.environ.get('SKIN_SCAN_MODEL_GCS_URI')

app = Flask(__name__, static_folder=frontend_dir, static_url_path='')
CORS(app)


def download_model_from_gcs(uri, setting_name, suffix):
    if not uri.startswith('gs://'):
        raise ValueError(f'{setting_name} must use the gs://bucket/object format.')

    bucket_name, separator, object_name = uri[5:].partition('/')
    if not bucket_name or not separator or not object_name:
        raise ValueError(f'{setting_name} must include a bucket and object path.')

    file_descriptor, local_path = tempfile.mkstemp(suffix=suffix)
    os.close(file_descriptor)
    try:
        storage.Client().bucket(bucket_name).blob(object_name).download_to_filename(local_path)
    except Exception:
        os.remove(local_path)
        raise

    return local_path


# Load recommendation model
model = None
feature_names = []
model_load_path = (
    download_model_from_gcs(
        recommender_model_gcs_uri,
        'SKIN_RECOMMENDER_MODEL_GCS_URI',
        '.joblib'
    )
    if recommender_model_gcs_uri else model_path
)
try:
    if os.path.exists(model_load_path):
        try:
            model = joblib.load(model_load_path)
            feature_names = list(model.feature_names_in_)
            print("[OK] Model loaded successfully.")
        except Exception as e:
            print(f"[ERROR] Error loading model: {e}")
    else:
        print(f"[WARN] Model file not found at {model_load_path}")
finally:
    if recommender_model_gcs_uri:
        os.remove(model_load_path)


def load_skin_scan_weights(path):
    weights = {}
    if not os.path.exists(path):
        return weights

    try:
        with h5py.File(path, 'r') as f:
            for layer in ['conv2d', 'conv2d_1', 'conv2d_2', 'dense', 'dense_1']:
                layer_group = f['model_weights'][layer]['sequential'][layer]
                weights[f'{layer}_kernel'] = np.array(layer_group['kernel'])
                weights[f'{layer}_bias'] = np.array(layer_group['bias'])
    except Exception as e:
        print(f"[ERROR] Could not load face scan model weights: {e}")
    return weights


def relu(x):
    return np.maximum(x, 0.0)


def softmax(logits):
    vals = np.exp(logits - np.max(logits))
    return vals / np.sum(vals)


def conv2d_valid(x, kernel, bias):
    kh, kw, _, out_channels = kernel.shape
    h, w, _ = x.shape
    oh = h - kh + 1
    ow = w - kw + 1
    out = np.zeros((oh, ow, out_channels), dtype=np.float32)

    for oc in range(out_channels):
        filt = kernel[..., oc]
        accumulator = np.zeros((oh, ow), dtype=np.float32)
        for i in range(kh):
            for j in range(kw):
                accumulator += np.sum(x[i:i + oh, j:j + ow, :] * filt[i, j, :], axis=2)
        out[..., oc] = accumulator + bias[oc]

    return out


def max_pool2d(x):
    h, w, c = x.shape
    x = x[: h - (h % 2), : w - (w % 2), :]
    return x.reshape(h // 2, 2, w // 2, 2, c).max(axis=(1, 3))


def dense(x, kernel, bias):
    return np.dot(x, kernel) + bias


def preprocess_face_image(file_storage):
    image = Image.open(file_storage)
    image = ImageOps.exif_transpose(image)
    if image.mode != 'RGB':
        image = image.convert('RGB')

    width, height = image.size
    crop_size = min(width, height)
    left = (width - crop_size) // 2
    top = (height - crop_size) // 2
    image = image.crop((left, top, left + crop_size, top + crop_size))
    image = image.resize((224, 224), Image.LANCZOS)

    array = np.array(image, dtype=np.float32) / 255.0
    if array.ndim == 2:
        array = np.stack([array] * 3, axis=-1)
    return array


def run_skin_scan_model(image_array):
    if not scan_model_weights:
        raise RuntimeError('Skin scan model is not loaded.')

    x = relu(conv2d_valid(image_array, scan_model_weights['conv2d_kernel'], scan_model_weights['conv2d_bias']))
    x = max_pool2d(x)
    x = relu(conv2d_valid(x, scan_model_weights['conv2d_1_kernel'], scan_model_weights['conv2d_1_bias']))
    x = max_pool2d(x)
    x = relu(conv2d_valid(x, scan_model_weights['conv2d_2_kernel'], scan_model_weights['conv2d_2_bias']))
    x = max_pool2d(x)
    x = x.reshape(-1)
    x = relu(dense(x, scan_model_weights['dense_kernel'], scan_model_weights['dense_bias']))
    logits = dense(x, scan_model_weights['dense_1_kernel'], scan_model_weights['dense_1_bias'])
    probabilities = softmax(logits)

    index = int(np.argmax(probabilities))
    confidence = float(probabilities[index])
    top_predictions = sorted(
        [
            {'label': scan_model_classes[i], 'confidence': float(probabilities[i])}
            for i in range(len(scan_model_classes))
        ],
        key=lambda item: item['confidence'],
        reverse=True
    )

    is_confident = confidence >= scan_confidence_threshold
    label = scan_model_classes[index] if is_confident else scan_no_detection_label

    return {
        'label': label,
        'raw_label': scan_model_classes[index],
        'confidence': confidence,
        'is_confident': is_confident,
        'detected': is_confident,
        'top_predictions': top_predictions,
        'probabilities': {
            scan_model_classes[i]: float(probabilities[i])
            for i in range(len(scan_model_classes))
        }
    }


def merge_detected_concerns(sanitized):
    concerns = [c.strip() for c in sanitized.get('concerns', '').split(',') if c.strip()]
    detected = sanitized.get('detected_concerns', [])
    if isinstance(detected, str):
        detected = [c.strip() for c in detected.split(',') if c.strip()]
    if isinstance(detected, list):
        detected = [c.strip() for c in detected if isinstance(c, str) and c.strip()]
    else:
        detected = []

    for value in detected:
        if value not in concerns:
            concerns.append(value)

    sanitized['concerns'] = ', '.join(concerns)
    return sanitized

if scan_model_gcs_uri:
    downloaded_scan_model_path = download_model_from_gcs(
        scan_model_gcs_uri,
        'SKIN_SCAN_MODEL_GCS_URI',
        '.h5'
    )
    try:
        scan_model_weights = load_skin_scan_weights(downloaded_scan_model_path)
    finally:
        os.remove(downloaded_scan_model_path)
else:
    scan_model_weights = load_skin_scan_weights(scan_model_path)

if scan_model_weights:
    print('[OK] Skin defect detection model loaded successfully.')
else:
    print(f"[WARN] Skin defect detection model file not found or could not be loaded at {scan_model_path}")

# Load products database
products_df = pd.DataFrame()
try:
    products_df = pd.read_csv(os.path.join(data_dir, 'products.csv'))
    print(f"[OK] Loaded {len(products_df)} products.")
except Exception as e:
    print(f"[ERROR] Error loading products: {e}")

# Precompute product feature matrix at startup for performance
precomputed_features = None
if model is not None and not products_df.empty:
    try:
        precomputed_features = precompute_product_features(products_df, feature_names)
        print("[OK] Product features precomputed.")
    except Exception as e:
        print(f"[WARN] Could not precompute features: {e}")


# --- ROUTES ---

@app.route('/')
def home():
    return send_from_directory(app.static_folder, 'index.html')


@app.route('/health')
def health():
    """Health check endpoint for monitoring."""
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None,
        'face_scan_model_loaded': bool(scan_model_weights),
        'products_count': len(products_df),
        'features_precomputed': precomputed_features is not None
    })


@app.route('/<path:path>')
def serve_static(path):
    return send_from_directory(app.static_folder, path)


@app.route('/analyze', methods=['POST'])
def analyze():
    """
    Main analysis endpoint.
    1. Validate input
    2. Generate recommendations
    3. Build routine response
    """
    try:
        data = request.json

        # Step 1: Validate
        validation = validate_profile(data)
        if not validation['valid']:
            return jsonify({
                'error': 'Validation failed',
                'field_errors': validation['errors']
            }), 400

        sanitized = validation['sanitized']

        # Step 2: Merge optional face-scan concerns and get recommendations
        sanitized = merge_detected_concerns(sanitized)
        rec_out = recommend_products(
            sanitized, model, products_df,
            feature_names, precomputed_features
        )

        # Step 3: Generate response
        response = generate_routine_response(sanitized, rec_out)
        return jsonify(response)

    except Exception as e:
        print(f"[ERROR] Error analyzing profile: {e}")
        return jsonify({
            'error': 'An internal error occurred. Please try again.',
            'details': str(e)
        }), 500


@app.route('/scan-face', methods=['POST'])
def scan_face():
    if not scan_model_weights:
        return jsonify({
            'error': 'Face scan model is unavailable. Please try again later.'
        }), 503

    if 'face_image' not in request.files:
        return jsonify({
            'error': 'No face image uploaded. Attach an image under name face_image.'
        }), 400

    face_image = request.files['face_image']
    if face_image.filename == '':
        return jsonify({
            'error': 'Invalid face image upload.'
        }), 400

    try:
        image_array = preprocess_face_image(face_image)
        detection = run_skin_scan_model(image_array)
        detected_concerns = [detection['label']] if detection['detected'] else []
        if detection['detected']:
            message = 'Detected ' + detection['label'] + ' with ' + str(int(detection['confidence'] * 100)) + '% confidence.'
        else:
            message = 'No visible concern detected. Everything looks fine from this scan.'

        return jsonify({
            'success': True,
            'detected_concerns': detected_concerns,
            'face_scan': detection,
            'message': message
        })
    except Exception as e:
        print('[ERROR] Face scan failed: ' + str(e))
        return jsonify({
            'error': 'Face scan failed. Please upload a clearer front-facing photo and try again.',
            'details': str(e)
        }), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
