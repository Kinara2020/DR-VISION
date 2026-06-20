from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import os, uuid, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import load_model, predict, generate_gradcam
from database import init_db, log_prediction, get_history

app = Flask(__name__)
CORS(app)
init_db()

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

print("Loading model...")
model = load_model()
print("Model loaded!")

@app.route('/predict', methods=['POST'])
def predict_route():
    if 'image' not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file     = request.files['image']
    filename = f"{uuid.uuid4()}.png"
    path     = os.path.join(UPLOAD_FOLDER, filename)
    file.save(path)

    result       = predict(model, path)
    gradcam_path = generate_gradcam(model, path)

    log_prediction(
        filename,
        result['label'],
        result['severity'],
        result['confidence']
    )

    result['gradcam_url'] = f"/gradcam/{os.path.basename(gradcam_path)}"
    return jsonify(result)

@app.route('/gradcam/<filename>')
def serve_gradcam(filename):
    path = os.path.join(UPLOAD_FOLDER, filename)
    return send_file(path)

@app.route('/history')
def history():
    return jsonify(get_history())

@app.route('/health')
def health():
    return jsonify({"status": "ok"})

if __name__ == '__main__':
    app.run(debug=True, port=5000)