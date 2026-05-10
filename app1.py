from flask import Flask, request, jsonify, render_template
from predict import load_model, analyze
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import io
app = Flask(__name__)

# Text model
model, tokenizer, device = load_model()

# Image model
img_model = tf.keras.models.load_model("general_ai_detector.keras")
IMG_SIZE = (128, 128)
THRESHOLD = 0.005

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    text = request.json.get("text", "")
    result = analyze(text, model, tokenizer, device)
    fusion = result["fusion"]

    # ⚡ Debugging tip — add these lines
    print("DEBUG fusion:", fusion)
    print("DEBUG fact_check:", result["fact_check"])

    return jsonify({
        "verdict":      fusion.get("label", "unknown"),   # safer than fusion["verdict"]
        "confidence":   fusion["confidence"],             # already a % value
        "dominant":     fusion["dominant_signal"],
        "needs_review": fusion["needs_review"],
        "conflict":     fusion["conflict"],
        "fact_check":   result["fact_check"].get("found", False),
        "fc_verdict":   result["fact_check"].get("verdict", "Not found"),
        "fc_source":    result["fact_check"].get("source", ""),
    })

@app.route("/predict-image", methods=["POST"])
def predict_image():

    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    img_file = request.files["image"]

    # Convert uploaded file into readable bytes
    img_bytes = img_file.read()

    # Load image using BytesIO
    img = image.load_img(
        io.BytesIO(img_bytes),
        target_size=IMG_SIZE
    )

    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = img_model.predict(img_array)

    score = float(prediction[0][0])

    verdict = (
        "Real Image"
        if score > THRESHOLD
        else "AI Generated / Fake Image"
    )

    return jsonify({
        "score": score,
        "verdict": verdict
    })
if __name__ == "__main__":
    app.run(debug=True)