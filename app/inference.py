"""Batch inference for unlabelled pixel CSVs.

The service recognises handwritten digits with the *currently completed*
linear classifier and reuses results across uploads.  Three guarantees shape
the implementation:

* **Same normalisation as training.**  Pixel values are validated in 0..255
  and divided by 255, exactly like :func:`trainer.load_csv`.
* **Content-addressed cache.**  A cached prediction is reused only when both
  the pixel values and the model parameters (weights *and* bias) are
  identical.  The cache holds at most :data:`CACHE_CAPACITY` (256) successful
  results and evicts the least recently used one.  Failures are never cached.
* **In-flight de-duplication.**  For one model, a pixel row that is being
  inferred is registered once.  Further rows with the same pixels -- in the
  same batch or in concurrent batches -- wait for that single computation
  instead of starting another.  A batch first computes the images it owns and
  only then waits for images shared with other batches.
"""

from __future__ import annotations

import hashlib
import threading
import warnings
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from trainer import NUM_CLASSES, PIXEL_SCALE

CACHE_CAPACITY = 256
# Upper bound on how long one batch waits for another batch's in-flight image.
_WAIT_TIMEOUT = 120.0


class InferenceError(ValueError):
    """Invalid inference input (bad CSV or incompatible model dimensions)."""


# ---------------------------------------------------------------------------
# Unlabelled CSV loading
# ---------------------------------------------------------------------------
def load_pixel_csv(path: str) -> np.ndarray:
    """Load an *unlabelled* pixel CSV and normalise pixels to ``[0, 1]``.

    Every column is a pixel value (0..255); there is no label column.  Rows
    must have a consistent column count.  The returned array is float64 and
    C-contiguous, using the same /255 rule as training.
    """
    try:
        with warnings.catch_warnings():
            # An empty file makes numpy emit a warning before returning an
            # empty array; we reject it below with a proper error instead.
            warnings.simplefilter("ignore", UserWarning)
            raw = np.loadtxt(path, delimiter=",", dtype=np.float64,
                             ndmin=2)
    except OSError as exc:
        raise InferenceError(f"无法读取 CSV 文件: {exc}") from exc
    except ValueError as exc:
        raise InferenceError(
            f"CSV 解析失败（需要纯数字、逗号分隔、每行列数一致）: {exc}"
        ) from exc

    if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[1] < 1:
        raise InferenceError("CSV 至少需要一行样本，且每行包含至少一个像素列")

    if not np.all(np.isfinite(raw)):
        raise InferenceError("像素数据包含 NaN 或无穷大")
    if raw.min() < 0.0 or raw.max() > PIXEL_SCALE:
        raise InferenceError("像素值必须落在 0..255 范围内")

    return np.ascontiguousarray(raw / PIXEL_SCALE, dtype=np.float64)


# ---------------------------------------------------------------------------
# Model snapshot, content digests and LRU cache
# ---------------------------------------------------------------------------
def _model_digest(weights: np.ndarray, bias: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(str(weights.shape).encode())
    h.update(str(bias.shape).encode())
    h.update(weights.tobytes())
    h.update(bias.tobytes())
    return h.hexdigest()


def pixel_digest(pixel: np.ndarray) -> str:
    """Stable digest of one normalised pixel row.

    ``-0.0`` and ``0.0`` are numerically equal pixel values, so they are
    canonicalised before hashing and never split a cache entry.
    """
    array = np.array(pixel, dtype=np.float64, order="C", copy=True)
    array[array == 0.0] = 0.0
    h = hashlib.sha256()
    h.update(str(array.shape).encode())
    h.update(array.tobytes())
    return h.hexdigest()


class ModelSnapshot:
    """Immutable copy of the weights/bias used for one inference request."""

    __slots__ = ("weights", "bias", "digest")

    def __init__(self, weights: np.ndarray, bias: np.ndarray):
        w = np.array(weights, dtype=np.float64, order="C", copy=True)
        b = np.array(bias, dtype=np.float64, order="C", copy=True)
        if w.ndim != 2 or w.shape[1] != NUM_CLASSES:
            raise InferenceError(
                "模型权重形状不正确（应为 特征数 × 10）")
        if b.ndim != 1 or b.shape[0] != NUM_CLASSES:
            raise InferenceError("模型偏置形状不正确（应为 10 维）")
        w.flags.writeable = False
        b.flags.writeable = False
        self.weights = w
        self.bias = b
        self.digest = _model_digest(w, b)

    @property
    def n_features(self) -> int:
        return int(self.weights.shape[0])

    def predict_one(self, pixel: np.ndarray) -> int:
        """Argmax of the linear classifier logits for one pixel row."""
        logits = np.asarray(pixel, dtype=np.float64) @ self.weights + self.bias
        if not np.all(np.isfinite(logits)):
            raise InferenceError("模型输出包含 NaN 或无穷大")
        return int(np.argmax(logits))


class InferenceCache:
    """Bounded LRU cache of successful predictions.

    Keys are ``(model_digest, pixel_digest)`` tuples.  Only successful integer
    results are stored; a failed computation is removed from the in-flight
    table and can therefore be recomputed by a later upload.
    """

    def __init__(self, capacity: int = CACHE_CAPACITY):
        if capacity <= 0:
            raise ValueError("缓存容量必须为正整数")
        self.capacity = int(capacity)
        self._data: "OrderedDict[Tuple[str, str], int]" = OrderedDict()

    def __len__(self) -> int:
        return len(self._data)

    def get(self, key: Tuple[str, str]) -> Optional[int]:
        value = self._data.get(key)
        if value is None:
            return None
        self._data.move_to_end(key)
        return value

    def put(self, key: Tuple[str, str], value: int) -> None:
        self._data[key] = int(value)
        self._data.move_to_end(key)
        while len(self._data) > self.capacity:
            self._data.popitem(last=False)

    def clear(self) -> None:
        self._data.clear()


# ---------------------------------------------------------------------------
# Batch result
# ---------------------------------------------------------------------------
@dataclass
class BatchResult:
    """Outcome of one uploaded batch, in original row order."""

    predictions: List[Optional[int]]
    errors: List[Optional[str]]
    inference_count: int
    unique_images: int
    cache_hits: int
    shared_images: int

    @property
    def n_rows(self) -> int:
        return len(self.predictions)

    def to_rows(self) -> List[dict]:
        """Per-row payload in original order.

        Each row always carries both keys: a success has ``prediction`` set
        and ``error`` null; a failure has ``error`` set and ``prediction``
        null.  ``row`` is 1-based (the uploaded line number) and ``index`` is
        0-based.
        """
        rows = []
        for i, (prediction, error) in enumerate(
                zip(self.predictions, self.errors)):
            rows.append({
                "row": i + 1,
                "index": i,
                "prediction": prediction,
                "error": error,
            })
        return rows

    def to_dict(self) -> dict:
        return {
            "ok": True,
            "inference_count": self.inference_count,
            "n_rows": self.n_rows,
            "unique_images": self.unique_images,
            "cache_hits": self.cache_hits,
            "shared_images": self.shared_images,
            "predictions": list(self.predictions),
            "errors": list(self.errors),
            "rows": self.to_rows(),
        }


# ---------------------------------------------------------------------------
# Concurrent inference engine
# ---------------------------------------------------------------------------
class _Future:
    """Result slot shared by all batches waiting on one pixel computation."""

    __slots__ = ("event", "value", "error", "done")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.value: Optional[int] = None
        self.error: Optional[str] = None
        self.done = False

    def settle(self, value: Optional[int], error: Optional[str]) -> None:
        self.value = value
        self.error = error
        self.done = True
        self.event.set()

    def take(self, timeout: float = _WAIT_TIMEOUT
             ) -> Tuple[Optional[int], Optional[str]]:
        """Read the settled outcome, propagating an interrupted owner.

        An owner that dies without settling would otherwise leave waiters
        blocked forever, so we time out and surface a retryable error; the
        registration is dropped so a later upload recomputes the image.
        """
        if not self.event.wait(timeout=timeout):
            return None, "共享推理等待超时，请重新上传后重试"
        return self.value, self.error


Predictor = Callable[[np.ndarray, ModelSnapshot], int]


class InferenceEngine:
    """Runs batches concurrently with a shared cache and in-flight table.

    ``predictor`` may be replaced for tests; the default computes the argmax
    of the linear classifier.  All shared state is guarded by ``self._lock``.
    """

    def __init__(self, capacity: int = CACHE_CAPACITY,
                 predictor: Optional[Predictor] = None,
                 wait_timeout: float = _WAIT_TIMEOUT):
        if wait_timeout <= 0:
            raise ValueError("等待超时必须为正数")
        self.cache = InferenceCache(capacity)
        self.predictor: Predictor = predictor or _default_predictor
        self.wait_timeout = float(wait_timeout)
        self._lock = threading.Lock()
        # Key -> future for computations currently owned by some batch.
        self._inflight: Dict[Tuple[str, str], _Future] = {}

    @property
    def cache_size(self) -> int:
        return len(self.cache)

    def clear(self) -> None:
        """Drop cached successes and all in-flight registrations."""
        with self._lock:
            self.cache.clear()
            self._inflight.clear()

    def clear_cache(self) -> None:
        """Drop cached successes, leaving in-flight computations untouched.

        Used when the model changes (reset / new training): in-flight batches
        still receive their results, while stale entries that can never be
        reused under the old model no longer occupy the LRU capacity.
        """
        with self._lock:
            self.cache.clear()

    def predict_batch(self, pixels: np.ndarray,
                      model: ModelSnapshot) -> BatchResult:
        """Predict every row, sharing work with cache and concurrent batches."""
        pixels = np.asarray(pixels, dtype=np.float64)
        if pixels.ndim != 2 or pixels.shape[0] == 0:
            raise InferenceError("像素数据必须是非空二维数组")
        if pixels.shape[1] != model.n_features:
            raise InferenceError(
                "像素列数与当前模型的特征数不一致："
                f"{pixels.shape[1]} != {model.n_features}")

        keys = [(model.digest, pixel_digest(row)) for row in pixels]
        # First occurrence per unique image; duplicates share its outcome.
        unique_keys: List[Tuple[str, str]] = list(dict.fromkeys(keys))
        pixel_by_key = {}
        for key, row in zip(keys, pixels):
            pixel_by_key.setdefault(key, row)

        outcomes: Dict[Tuple[str, str], Tuple[Optional[int],
                                              Optional[str]]] = {}
        waiters: List[Tuple[Tuple[str, str], _Future]] = []
        owned: List[Tuple[Tuple[str, str], np.ndarray, _Future]] = []
        cache_hits = 0

        with self._lock:
            for key in unique_keys:
                cached = self.cache.get(key)
                if cached is not None:
                    outcomes[key] = (cached, None)
                    cache_hits += 1
                    continue
                existing = self._inflight.get(key)
                if existing is not None:
                    # Another batch owns this computation.  Wait for it, but
                    # only after our own unique images have been computed.
                    waiters.append((key, existing))
                    continue
                future = _Future()
                self._inflight[key] = future
                owned.append((key, pixel_by_key[key], future))

        # Phase 1: this batch's unique images.  A failure affects only the
        # rows carrying those pixels and is not put into the cache.
        for key, row, future in owned:
            value: Optional[int] = None
            error: Optional[str] = None
            try:
                value = self._run_predictor(row, model)
                if value < 0 or value >= NUM_CLASSES:
                    raise InferenceError(
                        f"预测结果不在 0..{NUM_CLASSES - 1} 范围内")
            except Exception as exc:  # noqa: BLE001 - surfaced per row
                value = None
                error = str(exc) or exc.__class__.__name__
            with self._lock:
                if error is None:
                    self.cache.put(key, int(value))
                # Remove the registration as soon as the computation settles
                # so a later upload can retry a failed image.
                if self._inflight.get(key) is future:
                    del self._inflight[key]
                future.settle(value, error)
                outcomes[key] = (value, error)

        # Phase 2: images shared with other batches.  Own work is already
        # done, so waiting here cannot delay this batch's unique images.
        for key, future in waiters:
            outcomes[key] = future.take(timeout=self.wait_timeout)
            if future.done:
                continue
            # Timed out: the owner never settled. Drop its registration so a
            # later upload can retry the image instead of waiting on it again.
            with self._lock:
                if self._inflight.get(key) is future:
                    del self._inflight[key]

        predictions = [outcomes[key][0] for key in keys]
        errors = [outcomes[key][1] for key in keys]
        return BatchResult(
            predictions=predictions,
            errors=errors,
            inference_count=len(owned),
            unique_images=len(unique_keys),
            cache_hits=cache_hits,
            shared_images=len(waiters),
        )

    def _run_predictor(self, pixel: np.ndarray,
                       model: ModelSnapshot) -> int:
        return int(self.predictor(pixel, model))


def _default_predictor(pixel: np.ndarray, model: ModelSnapshot) -> int:
    return model.predict_one(pixel)
