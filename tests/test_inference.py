"""Batch inference: normalisation, cache, de-duplication and concurrency."""

from __future__ import annotations

import os
import sys
import threading
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

from inference import (CACHE_CAPACITY, InferenceCache, InferenceEngine,
                       InferenceError, ModelSnapshot, _Future,
                       load_pixel_csv, pixel_digest)  # noqa: E402
from trainer import NUM_CLASSES, Trainer, load_csv  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _write_csv(path, rows):
    np.savetxt(path, np.asarray(rows, dtype=np.int64), delimiter=",",
               fmt="%d")
    return str(path)


def _model(n_features=20, seed=3):
    rng = np.random.default_rng(seed)
    return ModelSnapshot(rng.normal(size=(n_features, NUM_CLASSES)),
                         rng.normal(size=NUM_CLASSES))


def _predictor(model):
    return lambda pixel, snap: snap.predict_one(pixel)


# ---------------------------------------------------------------------------
# Unlabelled CSV loading
# ---------------------------------------------------------------------------
def test_load_pixel_csv_normalises_like_training(tmp_path):
    pixels = [[0, 255, 17], [3, 4, 250]]
    p = _write_csv(tmp_path / "infer.csv", pixels)
    got = load_pixel_csv(p)
    labels, train_pixels = load_csv(_write_csv(tmp_path / "train.csv",
                                              [[0, 0, 255, 17],
                                               [0, 3, 4, 250]]))
    # Same /255 rule as training: identical values.
    np.testing.assert_array_equal(got, train_pixels)
    assert got.dtype == np.float64
    assert got.min() == 0.0 and got.max() == 1.0


def test_load_pixel_csv_rejects_bad_values(tmp_path):
    with pytest.raises(InferenceError, match="像素"):
        load_pixel_csv(_write_csv(tmp_path / "a.csv", [[300, 1]]))
    with pytest.raises(InferenceError, match="像素"):
        load_pixel_csv(_write_csv(tmp_path / "b.csv", [[-1, 1]]))
    (tmp_path / "nan.csv").write_text("nan,1\n2,3\n")
    with pytest.raises(InferenceError, match="NaN"):
        load_pixel_csv(str(tmp_path / "nan.csv"))


def test_load_pixel_csv_rejects_malformed(tmp_path):
    (tmp_path / "empty.csv").write_text("")
    with pytest.raises(InferenceError):
        load_pixel_csv(str(tmp_path / "empty.csv"))
    (tmp_path / "rag.csv").write_text("1,2,3\n4,5\n")
    with pytest.raises(InferenceError):
        load_pixel_csv(str(tmp_path / "rag.csv"))
    (tmp_path / "txt.csv").write_text("1,a\n2,3\n")
    with pytest.raises(InferenceError):
        load_pixel_csv(str(tmp_path / "txt.csv"))


# ---------------------------------------------------------------------------
# Model snapshot
# ---------------------------------------------------------------------------
def test_model_snapshot_prediction_matches_linear_classifier():
    model = _model(n_features=5)
    pixels = np.array([[0.1, 0.2, 0.3, 0.4, 0.5],
                       [0.9, 0.0, 0.1, 0.2, 0.3]])
    expected = np.argmax(pixels @ model.weights + model.bias, axis=1)
    got = [model.predict_one(row) for row in pixels]
    np.testing.assert_array_equal(got, expected)


def test_model_snapshot_digest_ignores_copy_but_tracks_bias():
    model = _model()
    same = ModelSnapshot(model.weights, model.bias)
    assert model.digest == same.digest
    other = ModelSnapshot(model.weights, model.bias + 0.5)
    assert other.digest != model.digest


def test_pixel_digest_canonicalises_signed_zero():
    a = np.array([0.0, 1.0])
    b = np.array([-0.0, 1.0])
    assert pixel_digest(a) == pixel_digest(b)


# ---------------------------------------------------------------------------
# Cache: content keys, LRU capacity, failures not cached
# ---------------------------------------------------------------------------
def test_cache_lru_evicts_least_recently_used():
    cache = InferenceCache(capacity=2)
    cache.put(("m", "a"), 1)
    cache.put(("m", "b"), 2)
    assert cache.get(("m", "a")) == 1  # refresh "a"
    cache.put(("m", "c"), 3)           # evicts "b"
    assert len(cache) == 2
    assert cache.get(("m", "b")) is None
    assert cache.get(("m", "a")) == 1
    assert cache.get(("m", "c")) == 3


def test_default_cache_capacity_is_256():
    assert CACHE_CAPACITY == 256
    engine = InferenceEngine()
    model = _model(n_features=1)
    for i in range(300):
        engine.predict_batch(np.array([[i / 300.0]]), model)
    assert engine.cache_size == 256


def test_cached_zero_prediction_is_a_hit_not_a_miss():
    calls = []

    def zero(pixel, snap):
        calls.append(1)
        return 0

    engine = InferenceEngine(predictor=zero)
    model = _model(n_features=2)
    pixels = np.array([[0.3, 0.4]])
    first = engine.predict_batch(pixels, model)
    assert first.predictions == [0]
    second = engine.predict_batch(pixels, model)
    assert second.inference_count == 0
    assert second.cache_hits == 1
    assert second.predictions == [0]
    assert len(calls) == 1


def test_orphaned_shared_future_times_out_and_is_retryable():
    """If an owner disappears without settling, waiters get an error."""
    engine = InferenceEngine(wait_timeout=0.01)
    model = _model(n_features=2)
    pixel = np.array([[0.1, 0.2]])
    key = (model.digest, pixel_digest(pixel[0]))

    orphan = _Future()
    with engine._lock:
        engine._inflight[key] = orphan

    # A new batch finds the orphan, waits briefly, then reports an error.
    result = engine.predict_batch(pixel, model)
    assert result.inference_count == 0
    assert "超时" in result.errors[0]

    # The orphan registration was dropped, so a retry computes it fresh.
    result = engine.predict_batch(pixel, model)
    assert result.inference_count == 1
    assert result.errors == [None]
    assert result.predictions[0] is not None
    with engine._lock:
        assert key not in engine._inflight


def test_cache_requires_identical_weights_and_bias():
    calls = []

    def counting(pixel, snap):
        calls.append(1)
        return snap.predict_one(pixel)

    engine = InferenceEngine(predictor=counting)
    base = _model(n_features=3)
    pixels = np.array([[0.1, 0.2, 0.3]])

    engine.predict_batch(pixels, base)
    engine.predict_batch(pixels, ModelSnapshot(base.weights, base.bias))
    assert len(calls) == 1  # identical weights+bias reused

    # Same pixels but one weight changed (same bias) -> miss.
    w = np.array(base.weights, copy=True)
    w[0, 0] += 0.1
    engine.predict_batch(pixels, ModelSnapshot(w, base.bias))
    assert len(calls) == 2

    # Same weights, bias changed -> miss as well.
    engine.predict_batch(pixels, ModelSnapshot(base.weights,
                                               base.bias + 0.1))
    assert len(calls) == 3


# ---------------------------------------------------------------------------
# Batch-level de-duplication and cache use
# ---------------------------------------------------------------------------
def test_duplicate_rows_in_one_batch_computed_once():
    calls = []

    def counting(pixel, snap):
        calls.append(pixel.tobytes())
        return snap.predict_one(pixel)

    engine = InferenceEngine(predictor=counting)
    model = _model(n_features=4)
    unique = np.array([[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]])
    pixels = unique[[0, 1, 0, 0, 1]]
    result = engine.predict_batch(pixels, model)

    assert result.inference_count == 2
    assert result.unique_images == 2
    assert len(calls) == 2
    # Original row order preserved, duplicates share the same answer.
    assert result.n_rows == 5
    assert result.predictions[0] == result.predictions[2]
    assert result.predictions[1] == result.predictions[4]


def test_second_batch_hits_cache():
    calls = []

    def counting(pixel, snap):
        calls.append(1)
        return snap.predict_one(pixel)

    engine = InferenceEngine(predictor=counting)
    model = _model(n_features=4)
    pixels = np.random.default_rng(1).normal(size=(10, 4))

    first = engine.predict_batch(pixels, model)
    assert first.inference_count == 10
    assert first.cache_hits == 0

    second = engine.predict_batch(pixels, model)
    assert second.inference_count == 0
    assert second.cache_hits == 10
    assert second.predictions == first.predictions
    assert len(calls) == 10


def test_partial_duplicates_compute_only_new_images():
    engine = InferenceEngine()
    model = _model(n_features=3)
    a = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    engine.predict_batch(a, model)
    result = engine.predict_batch(
        np.array([[0.1, 0.2, 0.3], [0.7, 0.8, 0.9]]), model)
    assert result.cache_hits == 1
    assert result.inference_count == 1
    assert result.unique_images == 2


def test_dimension_mismatch_rejected():
    engine = InferenceEngine()
    model = _model(n_features=3)
    with pytest.raises(InferenceError, match="不一致"):
        engine.predict_batch(np.zeros((2, 4)), model)


# ---------------------------------------------------------------------------
# Failures
# ---------------------------------------------------------------------------
def test_failure_marks_only_affected_rows_and_is_retried():
    model = _model(n_features=3)
    bad = np.array([0.9, 0.9, 0.9])
    good = np.array([0.1, 0.1, 0.1])
    mode = {"fail": True}
    calls = []

    def flaky(pixel, snap):
        calls.append(pixel.tobytes())
        if mode["fail"] and np.array_equal(pixel, bad):
            raise RuntimeError("boom")
        return snap.predict_one(pixel)

    engine = InferenceEngine(predictor=flaky)
    pixels = np.array([good, bad, good, bad])
    result = engine.predict_batch(pixels, model)

    assert result.inference_count == 2
    assert result.predictions[0] is not None
    assert result.predictions[2] is not None
    assert result.errors[1] == "boom"
    assert result.errors[3] == "boom"
    assert result.predictions[1] is None

    # The failed image was not cached: a later upload recomputes it.
    mode["fail"] = False
    retry = engine.predict_batch(np.array([bad]), model)
    assert retry.inference_count == 1
    assert retry.errors == [None]
    assert retry.predictions[0] is not None
    # ...and only that image was recomputed; the other one came from the cache.
    # (The retry above cached the previously failing image, so a third pass
    # is a complete cache hit.)
    again = engine.predict_batch(pixels, model)
    assert again.inference_count == 0
    assert again.cache_hits == 2
    bad_pred = retry.predictions[0]
    assert again.predictions[1] == bad_pred
    assert again.predictions[3] == bad_pred
    assert again.predictions[0] == again.predictions[2]


# ---------------------------------------------------------------------------
# Concurrency: shared images computed once, unique images run first
# ---------------------------------------------------------------------------
def _run_in_thread(fn, results, index):
    try:
        results[index] = fn()
    except BaseException as exc:  # noqa: BLE001 - forwarded to assertion
        results[index] = exc


def _start_owner_then_second(x, y, first_batch, second_batch, calls, lock,
                             release):
    """Drive the concurrency scenario deterministically.

    The first batch is started and allowed to claim ``x`` (it blocks inside
    the predictor on ``release``).  Only then is the second batch started; it
    must compute its own image ``y`` while ``x`` is still blocked, then wait
    for ``x``.  ``release`` is set once that ordering has been observed.
    """
    results = [None, None]

    def wait_for(pixel, timeout=30):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with lock:
                if pixel.tobytes() in calls:
                    return True
            time.sleep(0.005)
        return False

    def run(index, fn):
        _run_in_thread(fn, results, index)

    ta = threading.Thread(target=run, args=(0, first_batch))
    ta.start()
    started = wait_for(x)
    if not started:
        release.set()
        ta.join(30)
        pytest.fail("first batch did not start computing the shared image")

    tb = threading.Thread(target=run, args=(1, second_batch))
    tb.start()
    try:
        # The second batch's unique image is computed before it waits on x.
        unique_first = wait_for(y)
    finally:
        release.set()
    ta.join(30)
    tb.join(30)
    if not unique_first:
        pytest.fail("second batch did not compute its unique image while "
                    "the shared image was still blocked")
    return results


def test_shared_image_computed_once_across_concurrent_batches():
    model = _model(n_features=3)
    x = np.array([0.2, 0.3, 0.4])
    y = np.array([0.5, 0.6, 0.7])
    calls = []
    lock = threading.Lock()
    release = threading.Event()

    def slow(pixel, snap):
        with lock:
            calls.append(pixel.tobytes())
        if np.array_equal(pixel, x):
            # Hold the shared image so the other batch sees it in flight.
            assert release.wait(timeout=30)
        return snap.predict_one(pixel)

    engine = InferenceEngine(predictor=slow)

    def batch_a():
        return engine.predict_batch(np.array([x]), model)

    def batch_b():
        return engine.predict_batch(np.array([y, x]), model)

    results = _start_owner_then_second(
        x, y, batch_a, batch_b, calls, lock, release)

    a, b = results
    assert not isinstance(a, Exception), a
    assert not isinstance(b, Exception), b
    # x was computed exactly once despite appearing in both batches.
    with lock:
        assert len(calls) == 2
        assert calls.count(x.tobytes()) == 1
    assert a.inference_count == 1
    assert b.inference_count == 1
    assert b.shared_images == 1
    assert a.predictions[0] == b.predictions[1]


def test_overlapping_batches_cannot_deadlock():
    """A batch claims all its images under one lock, so batches never form a
    "waiting on each other" cycle: one batch owns, the other waits."""
    model = _model(n_features=2)
    x = np.array([0.1, 0.9])
    y = np.array([0.9, 0.1])
    calls = []
    lock = threading.Lock()
    release = threading.Event()
    results = [None, None]

    def slow(pixel, snap):
        with lock:
            calls.append(pixel.tobytes())
        if np.array_equal(pixel, x):
            assert release.wait(timeout=30)
        return snap.predict_one(pixel)

    engine = InferenceEngine(predictor=slow, wait_timeout=30)

    def batch_a():
        return engine.predict_batch(np.array([x, y]), model)

    def batch_b():
        return engine.predict_batch(np.array([y, x]), model)

    a = threading.Thread(target=_run_in_thread, args=(batch_a, results, 0))
    b = threading.Thread(target=_run_in_thread, args=(batch_b, results, 1))
    a.start()
    # A has claimed x and y atomically before computing x (which blocks).
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        with lock:
            if x.tobytes() in calls:
                break
        time.sleep(0.005)
    assert x.tobytes() in calls, "batch A did not start computing"
    b.start()
    time.sleep(0.05)  # let B register against A's in-flight images
    release.set()
    a.join(30)
    b.join(30)

    assert not a.is_alive() and not b.is_alive()
    for result in results:
        assert not isinstance(result, Exception), result
    with lock:
        assert calls.count(x.tobytes()) == 1
        assert calls.count(y.tobytes()) == 1
    # A did all the work; B waited for both images.
    ra, rb = results
    assert ra.inference_count == 2
    assert rb.inference_count == 0
    assert rb.shared_images == 2
    assert ra.predictions == [rb.predictions[1], rb.predictions[0]]


def test_shared_failure_propagates_to_all_rows_and_allows_retry():
    model = _model(n_features=2)
    x = np.array([0.25, 0.75])
    y = np.array([0.5, 0.5])
    mode = {"fail": True}
    calls = []
    lock = threading.Lock()
    release = threading.Event()

    def flaky(pixel, snap):
        with lock:
            calls.append(pixel.tobytes())
        if np.array_equal(pixel, x) and mode["fail"]:
            assert release.wait(timeout=30)
            raise RuntimeError("shared boom")
        return snap.predict_one(pixel)

    engine = InferenceEngine(predictor=flaky)

    def batch_a():
        return engine.predict_batch(np.array([x]), model)

    def batch_b():
        return engine.predict_batch(np.array([x, x, y]), model)

    results = _start_owner_then_second(
        x, y, batch_a, batch_b, calls, lock, release)

    a, b = results
    assert not isinstance(a, Exception), a
    assert not isinstance(b, Exception), b
    # Every row carrying x reports the shared failure; the unrelated row is ok.
    assert a.errors == ["shared boom"]
    assert b.errors[0] == "shared boom"
    assert b.errors[1] == "shared boom"
    assert b.errors[2] is None
    assert b.predictions[2] is not None

    # The failure was not cached: next upload recomputes x successfully.
    mode["fail"] = False
    retry = engine.predict_batch(np.array([x]), model)
    assert retry.inference_count == 1
    assert retry.errors == [None]
    with lock:
        assert calls.count(x.tobytes()) == 2  # initial attempt + retry


# ---------------------------------------------------------------------------
# Trained-model integration (real weights from the trainer)
# ---------------------------------------------------------------------------
def test_predictions_use_trained_model(csv_factory, paths):
    csv_path = csv_factory(name="train.csv", n=60, pixels=8, seed=2)
    data_dir = str(paths["root"] / "model")
    trainer = Trainer(data_dir)
    trainer.start(csv_path, 11, 1)
    trainer.join(timeout=60)
    pair = trainer.completed_model()
    assert pair is not None
    model = ModelSnapshot(*pair)

    labels, pixels = load_csv(csv_path)
    result = InferenceEngine().predict_batch(pixels[:20], model)
    expected = np.argmax(pixels[:20] @ model.weights + model.bias, axis=1)
    np.testing.assert_array_equal(result.predictions, expected)


def test_completed_model_absent_while_unfinished(csv_path, paths):
    data_dir = str(paths["root"] / "partial")
    trainer = Trainer(data_dir)
    assert trainer.completed_model() is None
    # A paused checkpoint (not finished) still exposes no model.
    trainer.start(csv_path, 1, 1)
    trainer.join(timeout=60)
    assert trainer.status()["finished"] is True
    state = trainer.load_checkpoint()
    state.finished = False
    trainer.save_checkpoint(state)
    assert trainer.completed_model() is None
