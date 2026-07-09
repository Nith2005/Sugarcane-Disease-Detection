"""
Sugarcane Disease Detection - Flask Web Application
Combined RS + YLD inference pipeline
"""

from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from ultralytics import YOLO
import cv2
from PIL import Image
import os
import base64
from io import BytesIO
from pathlib import Path

app = Flask(__name__)

# -------------------------------------------------
# CONFIGURATION
# -------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

UPLOAD_FOLDER = BASE_DIR / "uploads"
RESULTS_FOLDER = BASE_DIR / "results"

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff'}
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB

app.config['UPLOAD_FOLDER'] = str(UPLOAD_FOLDER)
app.config['RESULTS_FOLDER'] = str(RESULTS_FOLDER)
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------
# MODEL PATHS
# -------------------------------------------------
RS_MODEL_PATH = PROJECT_ROOT / "models" / "rs_best.pt"
YLD_MODEL_PATH = PROJECT_ROOT / "models" / "yld_best.pt"

print("Loading RS and YLD models...")

rs_model = None
yld_model = None

try:
    rs_model = YOLO(str(RS_MODEL_PATH))
    print("✓ RS model loaded successfully!")
except Exception as e:
    print(f"✗ Failed to load RS model: {e}")

try:
    yld_model = YOLO(str(YLD_MODEL_PATH))
    print("✓ YLD model loaded successfully!")
except Exception as e:
    print(f"✗ Failed to load YLD model: {e}")

if rs_model is None and yld_model is None:
    print("\nERROR: No models could be loaded.")
    exit(1)

# -------------------------------------------------
# HELPER FUNCTIONS
# -------------------------------------------------
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def pil_to_base64(img):
    buffered = BytesIO()
    img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return f"data:image/png;base64,{img_str}"


def result_to_base64(result):
    annotated_img = result.plot()
    annotated_img = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
    annotated_pil = Image.fromarray(annotated_img)
    return pil_to_base64(annotated_pil)


def run_rs_inference(image_path, conf_threshold=0.25):
    if rs_model is None:
        return {
            "available": False,
            "count": 0,
            "image": None,
            "message": "RS model not available"
        }

    results = rs_model.predict(source=image_path, conf=conf_threshold, save=False)
    result = results[0]
    boxes = result.boxes
    count = len(boxes) if boxes is not None else 0

    return {
        "available": True,
        "count": count,
        "image": result_to_base64(result),
        "message": f"{count} RS detection(s) found"
    }


def run_yld_inference(image_path, conf_threshold=0.25):
    if yld_model is None:
        return {
            "available": False,
            "count": 0,
            "image": None,
            "message": "YLD model not available"
        }

    results = yld_model.predict(source=image_path, conf=conf_threshold, save=False)
    result = results[0]
    boxes = result.boxes
    count = len(boxes) if boxes is not None else 0

    return {
        "available": True,
        "count": count,
        "image": result_to_base64(result),
        "message": f"{count} YLD detection(s) found"
    }


def build_combined_analysis(rs_result, yld_result):
    rs_count = rs_result["count"]
    yld_count = yld_result["count"]

    if rs_count == 0 and yld_count == 0:
        status = "healthy"
        message = "No RS or YLD disease detected in the uploaded image."
        recommendations = [
            "No immediate disease symptoms detected.",
            "Continue regular field monitoring.",
            "Recheck with another image if symptoms are visible but not detected."
        ]
    else:
        status = "warning"
        detected = []
        if rs_count > 0:
            detected.append(f"RS detected ({rs_count})")
        if yld_count > 0:
            detected.append(f"YLD detected ({yld_count})")

        message = " | ".join(detected)

        recommendations = []
        if rs_count > 0:
            recommendations.append("Ring Spot symptoms detected. Inspect affected leaves and monitor spread.")
        if yld_count > 0:
            recommendations.append("Yellow Leaf Disease symptoms detected. Check field condition and consider agronomic intervention.")

    return {
        "status": status,
        "message": message,
        "rs_count": rs_count,
        "yld_count": yld_count,
        "recommendations": recommendations
    }

# -------------------------------------------------
# ROUTES
# -------------------------------------------------
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/analyze', methods=['POST'])
def analyze():
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file uploaded'}), 400

        file = request.files['file']

        if file.filename == '':
            return jsonify({'success': False, 'error': 'No file selected'}), 400

        if not allowed_file(file.filename):
            return jsonify({'success': False, 'error': 'Invalid file type'}), 400

        conf_threshold = float(request.form.get('conf_threshold', 0.15))

        filename = secure_filename(file.filename)
        filepath = UPLOAD_FOLDER / filename
        file.save(filepath)

        # Run both models
        rs_result = run_rs_inference(str(filepath), conf_threshold)
        yld_result = run_yld_inference(str(filepath), conf_threshold)

        combined_analysis = build_combined_analysis(rs_result, yld_result)

        # Delete uploaded file after inference
        if filepath.exists():
            filepath.unlink()

        return jsonify({
            'success': True,
            'rs_result': rs_result,
            'yld_result': yld_result,
            'analysis': combined_analysis
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'healthy',
        'rs_model_loaded': rs_model is not None,
        'yld_model_loaded': yld_model is not None,
        'rs_model_path': str(RS_MODEL_PATH),
        'yld_model_path': str(YLD_MODEL_PATH)
    })


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("🌾 Sugarcane Disease Detection System")
    print("=" * 60)
    print("RS + YLD combined inference mode")
    print("Open your browser at: http://localhost:5000")
    print("=" * 60 + "\n")

    app.run(debug=False, host='0.0.0.0', port=5000, use_reloader=False)