import os
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from predict import run_inference

app = Flask(__name__)
CORS(app)

# Directory for saving temporary predictions (spectrogram & cam)
FILES_DIR = os.path.join(os.getcwd(), "predictions")
os.makedirs(FILES_DIR, exist_ok=True)


@app.route("/files/<path:filename>")
def serve_files(filename):
    """Serve saved images (spectrogram, heatmap)."""
    return send_from_directory(FILES_DIR, filename)


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    filename = file.filename
    save_path = os.path.join(FILES_DIR, filename)
    file.save(save_path)

    # Run model inference
    result = run_inference(save_path, save_dir=FILES_DIR, return_cam=True)

    # Convert local paths → URL
    spec_url = None
    cam_url = None

    if result.get("spec_path"):
        spec_url = f"http://127.0.0.1:5000/files/{os.path.basename(result['spec_path'])}"

    if result.get("cam_path"):
        cam_url = f"http://127.0.0.1:5000/files/{os.path.basename(result['cam_path'])}"

    response = {
        "predicted_class": result["predicted_class"],
        "confidence": result["confidence"],
        "probabilities": result["probabilities"],
        "doctor_summary": result["doctor_summary"],
        "spec_url": spec_url,
        "cam_url": cam_url
    }

    return jsonify(response)


if __name__ == "__main__":
    print("🚀 Starting Flask API on http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000)
