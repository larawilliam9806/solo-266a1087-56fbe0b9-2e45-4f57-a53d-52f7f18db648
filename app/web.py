"""Flask training page for the handwritten-digit linear classifier."""

from __future__ import annotations

import io
import os
import tempfile

from flask import (Flask, jsonify, render_template, request, send_file)

from inference import (InferenceEngine, InferenceError, ModelSnapshot,
                       load_pixel_csv)
from trainer import Trainer, TrainingError

DATA_DIR = os.environ.get("TRAINER_DATA_DIR", "/data")
UPLOAD_DIR = os.path.join(DATA_DIR, "uploads")


def _ensure_dirs() -> None:
    os.makedirs(UPLOAD_DIR, exist_ok=True)


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 256 * 1024 * 1024  # 256 MB

trainer = Trainer(DATA_DIR)
# Cache/in-flight table is process-wide, so it is shared by every upload.
inference_engine = InferenceEngine()


def _current_model() -> ModelSnapshot | None:
    """Snapshot the completed model, or ``None`` if training is unfinished."""
    pair = trainer.completed_model()
    if pair is None:
        return None
    return ModelSnapshot(*pair)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.get("/api/info")
def info():
    """Tell the page whether inference is available and the expected width."""
    try:
        status = trainer.status()
    except TrainingError as exc:
        return jsonify({"ok": True, "model_available": False,
                        "n_features": None, "error": str(exc),
                        "cache_size": inference_engine.cache_size,
                        "cache_capacity": inference_engine.cache.capacity})
    error = status.get("error") if status else None
    finished = bool(status and status.get("finished") and not status["running"]
                    and not error)
    return jsonify({
        "ok": True,
        "model_available": finished,
        "n_features": status["n_features"] if finished else None,
        "cache_size": inference_engine.cache_size,
        "cache_capacity": inference_engine.cache.capacity,
    })


@app.post("/api/train")
def start_training():
    upload = request.files.get("csv")
    if upload is None or upload.filename == "":
        return jsonify({"ok": False, "error": "请选择带标签的像素 CSV 文件"}), 400

    seed = request.form.get("seed", "0")
    epochs = request.form.get("epochs", "1")

    # Keep each upload in its own freshly created directory; the file is
    # untrusted input, never interpreted as code.
    _ensure_dirs()
    upload_dir = tempfile.mkdtemp(prefix="upload-", dir=UPLOAD_DIR)
    csv_path = os.path.join(upload_dir, "data.csv")
    upload.save(csv_path)

    try:
        result = trainer.start(csv_path, seed, epochs)
    except TrainingError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({"ok": True, **result})


@app.get("/api/status")
def get_status():
    status = trainer.status()
    if status is None:
        return jsonify({"ok": True, "status": None})
    return jsonify({"ok": True, "status": status})


@app.post("/api/infer")
@app.post("/api/predict")
def infer_batch():
    # Accept either field name; "csv" is what the page uses, "file" is the
    # conventional multipart name and is also accepted for API clients.
    upload = request.files.get("csv")
    if upload is None:
        upload = request.files.get("file")
    if upload is None or upload.filename == "":
        return jsonify({"ok": False, "error": "请选择无标签的像素 CSV 文件"}), 400

    try:
        model = _current_model()
    except TrainingError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 409
    if model is None:
        return jsonify({
            "ok": False,
            "error": "当前没有已完成训练的模型，无法推理。请先完成一次训练。",
        }), 409

    _ensure_dirs()
    upload_dir = tempfile.mkdtemp(prefix="infer-", dir=UPLOAD_DIR)
    csv_path = os.path.join(upload_dir, "data.csv")
    upload.save(csv_path)

    try:
        pixels = load_pixel_csv(csv_path)
    except InferenceError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400

    try:
        result = inference_engine.predict_batch(pixels, model)
    except InferenceError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400

    return jsonify(result.to_dict())


@app.post("/api/reset")
def reset_progress():
    try:
        trainer.reset()
    except TrainingError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    # The model is gone, so cached predictions can never be reused.
    inference_engine.clear_cache()
    return jsonify({"ok": True})


@app.get("/api/weights")
def download_weights():
    blob = trainer.weights_bytes()
    if blob is None:
        return jsonify({"ok": False,
                        "error": "权重尚不可下载（训练未完成）"}), 409
    return send_file(
        io.BytesIO(blob),
        mimetype="application/octet-stream",
        as_attachment=True,
        download_name="weights.npz",
    )


@app.get("/favicon.ico")
def favicon():
    return ("", 204)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, threaded=True)
