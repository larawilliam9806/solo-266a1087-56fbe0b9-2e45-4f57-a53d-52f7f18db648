"""HTTP tests for the batch-inference endpoint."""

from __future__ import annotations

import importlib
import io
import os
import sys
import tempfile
import threading
import time

import numpy as np
import pytest

os.environ.setdefault("TRAINER_DATA_DIR", tempfile.mkdtemp(prefix="webdata-"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

import web as web_module  # noqa: E402

from inference import InferenceEngine  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    data_dir = tmp_path / "webdata"
    data_dir.mkdir()
    monkeypatch.setenv("TRAINER_DATA_DIR", str(data_dir))
    web = importlib.reload(web_module)
    web.app.config.update(TESTING=True)
    yield web.app.test_client()
    web.trainer.join(timeout=60)


def _post_train(client, csv_path, seed=42, epochs=1):
    with open(csv_path, "rb") as fh:
        data = {
            "csv": (io.BytesIO(fh.read()), "train.csv"),
            "seed": str(seed),
            "epochs": str(epochs),
        }
    return client.post("/api/train", data=data,
                       content_type="multipart/form-data")


def _wait_finished(client, tries=200):
    for _ in range(tries):
        st = client.get("/api/status").get_json()["status"]
        if st and st["finished"] and not st["running"]:
            return st
        time.sleep(0.05)
    raise AssertionError("training did not finish")


def _post_infer(client, rows):
    buf = io.StringIO()
    np.savetxt(buf, np.asarray(rows, dtype=np.int64), delimiter=",", fmt="%d")
    return client.post(
        "/api/infer",
        data={"csv": (io.BytesIO(buf.getvalue().encode()), "digits.csv")},
        content_type="multipart/form-data",
    )


def _train_model(client, csv_factory, n=80, pixels=12):
    client.post("/api/reset")
    path = csv_factory(name="train.csv", n=n, pixels=pixels, seed=5)
    r = _post_train(client, path, seed=7, epochs=1)
    assert r.get_json()["ok"] is True
    _wait_finished(client)
    return pixels


def test_infer_requires_completed_model(client):
    r = _post_infer(client, [[1, 2]])
    assert r.status_code == 409
    assert "模型" in r.get_json()["error"]


def test_infer_requires_upload(client):
    r = client.post("/api/infer", data={},
                    content_type="multipart/form-data")
    assert r.status_code == 400
    assert "CSV" in r.get_json()["error"]


def test_infer_rows_in_order_with_duplicates(client, csv_factory):
    n_features = _train_model(client, csv_factory)
    rng = np.random.default_rng(9)
    pix = rng.integers(0, 256, size=(4, n_features))
    pix[2] = pix[0]  # duplicate row
    pix[3] = pix[1]
    r = _post_infer(client, pix)
    body = r.get_json()
    assert body["ok"] is True
    assert body["n_rows"] == 4
    # 4 rows, 2 unique images -> only 2 computations on the first upload.
    assert body["unique_images"] == 2
    assert body["inference_count"] == 2
    assert body["cache_hits"] == 0
    # Original order preserved and duplicates agree.
    rows = body["rows"]
    assert [row["row"] for row in rows] == [1, 2, 3, 4]
    assert rows[0]["prediction"] == rows[2]["prediction"]
    assert rows[1]["prediction"] == rows[3]["prediction"]
    assert all(row.get("error") is None for row in rows)

def test_infer_second_upload_hits_cache(client, csv_factory):
    n_features = _train_model(client, csv_factory)
    pix = np.arange(n_features, dtype=np.int64).reshape(1, -1)
    first = _post_infer(client, pix).get_json()
    assert first["inference_count"] == 1
    second = _post_infer(client, pix).get_json()
    assert second["inference_count"] == 0
    assert second["cache_hits"] == 1
    assert second["rows"][0]["prediction"] == first["rows"][0]["prediction"]


def test_infer_rejects_wrong_feature_count(client, csv_factory):
    n_features = _train_model(client, csv_factory)
    r = _post_infer(client, np.zeros((2, n_features + 1), dtype=np.int64))
    assert r.status_code == 400
    assert "不一致" in r.get_json()["error"]


def test_infer_rejects_out_of_range_pixels(client, csv_factory):
    n_features = _train_model(client, csv_factory)
    r = _post_infer(client, np.full((1, n_features), 300, dtype=np.int64))
    assert r.status_code == 400
    assert "像素" in r.get_json()["error"]


def test_infer_row_errors_are_reported_and_not_cached(client, csv_factory,
                                                      monkeypatch):
    n_features = _train_model(client, csv_factory)
    web = importlib.import_module("web")
    bad = np.zeros(n_features, dtype=np.int64)
    good = np.ones(n_features, dtype=np.int64)
    mode = {"fail": True}

    def flaky(pixel, snap):
        if mode["fail"] and np.array_equal(pixel, bad / 255.0):
            raise RuntimeError("row boom")
        return snap.predict_one(pixel)

    engine = InferenceEngine(predictor=flaky)
    monkeypatch.setattr(web, "inference_engine", engine)

    body = _post_infer(client, np.stack([good, bad, good])).get_json()
    assert body["ok"] is True
    assert body["rows"][0]["prediction"] is not None
    assert body["rows"][1]["error"] == "row boom"
    assert body["rows"][2]["prediction"] == body["rows"][0]["prediction"]

    # A later upload recomputes the failed image.
    mode["fail"] = False
    retry = _post_infer(client, np.stack([bad])).get_json()
    assert retry["inference_count"] == 1
    assert retry["rows"][0]["error"] is None
    assert retry["rows"][0]["prediction"] is not None


def test_info_reports_model_availability(client, csv_factory):
    info = client.get("/api/info").get_json()
    assert info["model_available"] is False
    assert info["n_features"] is None
    assert info["cache_capacity"] == 256

    n_features = _train_model(client, csv_factory)
    info = client.get("/api/info").get_json()
    assert info["model_available"] is True
    assert info["n_features"] == n_features


def test_reset_clears_inference_cache(client, csv_factory):
    n_features = _train_model(client, csv_factory)
    pix = np.ones((1, n_features), dtype=np.int64)
    assert _post_infer(client, pix).get_json()["inference_count"] == 1
    assert client.get("/api/info").get_json()["cache_size"] == 1

    web = importlib.import_module("web")
    assert client.post("/api/reset").get_json()["ok"] is True
    assert web.inference_engine.cache_size == 0
    assert client.get("/api/info").get_json()["cache_size"] == 0


def test_predict_alias_and_file_field(client, csv_factory):
    n_features = _train_model(client, csv_factory)
    buf = io.StringIO()
    np.savetxt(buf, np.ones((1, n_features), dtype=np.int64),
               delimiter=",", fmt="%d")
    r = client.post(
        "/api/predict",
        data={"file": (io.BytesIO(buf.getvalue().encode()), "digits.csv")},
        content_type="multipart/form-data",
    )
    body = r.get_json()
    assert body["ok"] is True
    assert body["rows"][0]["prediction"] is not None


def test_concurrent_http_batches_share_computation(client, csv_factory,
                                                   monkeypatch):
    """Two uploads processed at the same time compute a shared image once."""
    n_features = _train_model(client, csv_factory)
    web = importlib.import_module("web")
    x = np.arange(n_features, dtype=np.int64)
    y = np.full(n_features, 200, dtype=np.int64)
    x_pix = x / 255.0
    y_pix = y / 255.0
    calls = []
    lock = threading.Lock()
    release = threading.Event()

    def slow(pixel, snap):
        with lock:
            calls.append(pixel.tobytes())
        if np.array_equal(pixel, x_pix):
            assert release.wait(timeout=30)
        return snap.predict_one(pixel)

    engine = InferenceEngine(predictor=slow, wait_timeout=10)
    monkeypatch.setattr(web, "inference_engine", engine)
    # Each thread gets its own test client: a single client serialises
    # requests, which would hide the shared in-flight computation.
    clients = [web.app.test_client(), web.app.test_client()]
    results = [None, None]

    def run(index, rows):
        try:
            results[index] = _post_infer(clients[index],
                                         rows).get_json()
        except BaseException as exc:  # noqa: BLE001
            results[index] = exc

    a = threading.Thread(target=run, args=(0, np.stack([x])))
    b = threading.Thread(target=run, args=(1, np.stack([y, x])))
    a.start()

    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        with lock:
            if x_pix.tobytes() in calls:
                break
        time.sleep(0.005)
    else:
        release.set()
        a.join(30)
        pytest.fail("first upload did not start the shared computation")
    b.start()

    # Batch B's unique image is computed before it waits on the shared one.
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        with lock:
            if y_pix.tobytes() in calls:
                break
        time.sleep(0.005)
    else:
        release.set()
        pytest.fail("second upload did not compute its unique image while "
                    "the shared image was still blocked")
    release.set()
    a.join(30)
    b.join(30)

    ra, rb = results
    assert not isinstance(ra, Exception), ra
    assert not isinstance(rb, Exception), rb
    assert ra["inference_count"] == 1
    assert rb["inference_count"] == 1
    assert rb["shared_images"] == 1
    assert ra["rows"][0]["prediction"] == rb["rows"][1]["prediction"]
    with lock:
        assert len(calls) == 2
        assert calls.count(x_pix.tobytes()) == 1
        assert calls.count(y_pix.tobytes()) == 1
