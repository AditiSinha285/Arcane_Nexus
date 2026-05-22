import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image
import io

app = Flask(__name__)
CORS(app)

# ✅ Correct size for your MobileNetV2 model
IMG_SIZE = (128, 128)

# Load model
model = tf.keras.models.load_model('general_ai_detector.keras')
print(f"✅ Model loaded. Input shape: {model.input_shape}")


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file found'}), 400

    file = request.files['file']

    try:
        # Read and process image
        img_bytes = file.stream.read()
        img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        img = img.resize(IMG_SIZE)  # ✅ Resize to 128x128

        # Normalize and add batch dimension
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)  # Shape: (1, 128, 128, 3)

        # Predict
        prediction = model.predict(img_array)
        score = float(prediction[0][0])
        label = "Real Image" if score > 0.5 else "AI Generated/Fake Image"

        print(f"📊 Prediction: {label} (score: {score:.4f})")

        return jsonify({
            'label': label,
            'score': score,
            'status': 'success'
        })

    except Exception as e:
        print(f"❌ ERROR: {e}")
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)