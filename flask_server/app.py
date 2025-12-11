from flask import Flask, request, jsonify
import torch
import os
import sys
import json
import ollama
sys.path.append(os.path.abspath(os.path.join(os.pardir, "src")))
app = Flask(__name__)
from model import CNN   # <- make sure model.py is copied here
from utils import preprocess_image, predict_single

MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "CNN_model.pth")
META_PATH = os.path.join(MODEL_DIR, "metadata.json")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model + metadata
with open(META_PATH, "r") as f:
    meta = json.load(f)

model = CNN(num_classes=meta["n_classes"])
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()


@app.route("/ping", methods=["GET"])
def ping():
    return jsonify({"status": "ok"}), 200


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    img_path = "/tmp/uploaded.jpg"
    file.save(img_path)

    # preprocess + predict
    img_tensor = preprocess_image(img_path, img_size=224)
    pred, probs = predict_single(model, img_tensor, device=device)

    if torch.is_tensor(pred):
        pred = pred.item()
    if torch.is_tensor(probs):
        probs = probs.tolist()

    return jsonify({"pred": pred, "probs": probs})

@app.route("/llm", methods=["POST"])
def LLM_response():
    tumortype = request.json["tumortype"]
    output = ollama.generate(
                           model="qwen3:8b",
                           prompt=f"Tumor prediction: {tumortype}\nExplain this tumor type in simple terms."
                   )
    print(output["response"])
    return jsonify({"response": output["response"]})

if __name__ == "__main__":
    from waitress import serve
    serve(app, host="0.0.0.0", port=8000)