"""Optional, stdlib-only offline ML and hardware diagnostics helper for NeuralForge.

This module intentionally uses only the Python standard library by default, with
no subprocess execution and no external network access.

Subcommands:
  train        Fit a linear regression model (with bias) by deterministic CPU
               batch gradient descent on JSONL rows {"x": [numbers], "y": number}.
  distill      Fit a linear student model (with bias) by deterministic CPU batch
               gradient descent on offline numeric teacher labels
               {"x": [numbers], "teacher": number}. This does not invoke a live
               teacher model or perform logit/neural-network distillation.
  logreg       Fit a binary logistic regression model (with bias) by deterministic
               CPU batch gradient descent on JSONL rows {"x": [numbers], "y": 0|1}.
  pca          Compute deterministic power-iteration PCA with deflation on JSONL
               rows {"x": [numbers]}.
  hpo-grid     Run a deterministic grid search over linear or logistic regression
               and emit JSONL trial rows compatible with `neuralforge analyze hpo`.
  synthetic-data
               Generate reproducible synthetic JSONL datasets for offline
               training, logistic regression, PCA, clustering, and RAG eval.
  diagnostics  Probe CPU count, best-effort RAM, executable PATH presence
               (shutil.which), and Python module discoverability
               (importlib.util.find_spec) without executing binaries or
               importing third-party modules.
"""

from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import sys
import time
from typing import Any, Callable, Optional, Sequence, TextIO

SCHEMA_VERSION = 1
WEIGHTS_FORMAT = "neuralforge.offline_ml.linear_weights"
LOGREG_WEIGHTS_FORMAT = "neuralforge.offline_ml.logreg_weights"
PCA_FORMAT = "neuralforge.offline_ml.pca"
DIAGNOSTICS_FORMAT = "neuralforge.offline_ml.diagnostics"

MAX_INPUT_BYTES = 1024 * 1024  # 1 MiB
MAX_ROWS = 10_000
MAX_FEATURES = 256
MAX_STEPS = 5_000
MAX_LR = 100.0
MAX_L2 = 1_000.0
MAX_OPS = 25_000_000  # upper bound on steps * total_rows * feature_count
MAX_ABS_VALUE = 1e100  # leaves wide headroom against float64 squaring overflow
MAX_PROC_MEMINFO_BYTES = 16 * 1024
MAX_PCA_COMPONENTS = 64
MAX_PCA_ITERS = 5_000
MAX_PROJECTED_ROWS = 500
MAX_GRID_VALUES = 16
MAX_GRID_TRIALS = 256
MAX_GRID_OPS = 50_000_000
MAX_SYNTH_ROWS = 2_000
MAX_SYNTH_FEATURES = 64
MAX_SYNTH_NOISE = 10.0

PROBED_EXECUTABLES: tuple[str, ...] = (
    "python",
    "python3",
    "cargo",
    "rustc",
    "ollama",
    "llama-server",
    "llama-cli",
    "vllm",
    "nvidia-smi",
    "rocm-smi",
)

PROBED_MODULES: tuple[str, ...] = (
    "numpy",
    "scipy",
    "sklearn",
    "torch",
    "onnxruntime",
    "transformers",
    "peft",
    "accelerate",
    "llama_cpp",
)


class OfflineMLError(ValueError):
    """Raised on validation, boundary, I/O, or numerical stability errors."""


@dataclass(frozen=True)
class Dataset:
    features: list[list[float]]
    targets: list[float]
    feature_count: int
    input_sha256: str
    target_field: str


@dataclass(frozen=True)
class TrainConfig:
    task: str = "train"
    steps: int = 50
    lr: float = 0.01
    val_split: float = 0.2
    seed: int = 42
    log_every: int = 1
    max_ops: int = MAX_OPS
    l2: float = 0.0


@dataclass(frozen=True)
class FeatureMatrix:
    features: list[list[float]]
    feature_count: int
    input_sha256: str


@dataclass(frozen=True)
class LogRegResult:
    task: str
    target_field: str
    input_sha256: str
    feature_count: int
    weights: list[float]
    bias: float
    initial_loss: float
    final_step: int
    final_loss: float
    final_accuracy: float
    final_val_loss: Optional[float]
    final_val_accuracy: Optional[float]
    total_rows: int
    train_rows: int
    val_rows: int
    metrics: list[dict[str, Any]]
    config: TrainConfig


@dataclass(frozen=True)
class TrainResult:
    task: str
    target_field: str
    input_sha256: str
    feature_count: int
    weights: list[float]
    bias: float
    initial_loss: float
    final_step: int
    final_loss: float
    final_val_loss: Optional[float]
    total_rows: int
    train_rows: int
    val_rows: int
    metrics: list[dict[str, Any]]
    config: TrainConfig


class _WindowsMemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _is_real_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _reject_json_constant(token: str) -> Any:
    raise OfflineMLError(f"non-finite JSON constant is not allowed: {token}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise OfflineMLError("duplicate JSON key in object")
        obj[key] = value
    return obj


def _to_finite_float(value: Any, *, field_name: str, line_no: int) -> float:
    if not _is_real_number(value):
        raise OfflineMLError(
            f"line {line_no}: field '{field_name}' must contain finite numbers"
        )
    try:
        num = float(value)
    except OverflowError as exc:
        raise OfflineMLError(
            f"line {line_no}: field '{field_name}' exceeds float64 range"
        ) from exc
    if not math.isfinite(num):
        raise OfflineMLError(
            f"line {line_no}: field '{field_name}' must be finite"
        )
    if abs(num) > MAX_ABS_VALUE:
        raise OfflineMLError(
            f"line {line_no}: field '{field_name}' exceeds magnitude bound ({MAX_ABS_VALUE:g})"
        )
    return num


def read_bounded_bytes(path: str | Path, *, max_bytes: int = MAX_INPUT_BYTES) -> bytes:
    """Read at most max_bytes from a regular local file or stdin ('-')."""
    if not _is_real_int(max_bytes) or max_bytes < 1:
        raise OfflineMLError("max_bytes must be a positive integer")
    if max_bytes > MAX_INPUT_BYTES:
        raise OfflineMLError(f"max_bytes cannot exceed {MAX_INPUT_BYTES}")

    if str(path) == "-":
        raw = sys.stdin.buffer.read(max_bytes + 1)
    else:
        raw_path = str(path)
        if not raw_path.strip():
            raise OfflineMLError("input path must not be empty")
        p = Path(raw_path)
        if not p.exists():
            raise OfflineMLError("input file does not exist")
        if p.is_dir():
            raise OfflineMLError("input path is a directory, expected a file")
        if not p.is_file():
            raise OfflineMLError("input path is not a regular file")
        try:
            with p.open("rb") as handle:
                raw = handle.read(max_bytes + 1)
        except OSError as exc:
            raise OfflineMLError(f"failed to read input file: {exc}") from exc

    if len(raw) > max_bytes:
        raise OfflineMLError(f"input exceeds maximum of {max_bytes} bytes")
    return raw


def parse_jsonl_dataset(
    raw_bytes: bytes,
    *,
    target_field: str,
    max_rows: int = MAX_ROWS,
    max_features: int = MAX_FEATURES,
    binary_only: bool = False,
) -> Dataset:
    """Parse and strictly validate a UTF-8 JSONL dataset for train, distill, or logreg."""
    if target_field not in ("y", "teacher"):
        raise OfflineMLError("target_field must be 'y' or 'teacher'")
    if not _is_real_int(max_rows) or max_rows < 1 or max_rows > MAX_ROWS:
        raise OfflineMLError(f"max_rows must be an integer between 1 and {MAX_ROWS}")
    if not _is_real_int(max_features) or max_features < 1 or max_features > MAX_FEATURES:
        raise OfflineMLError(
            f"max_features must be an integer between 1 and {MAX_FEATURES}"
        )
    if len(raw_bytes) > MAX_INPUT_BYTES:
        raise OfflineMLError(f"input exceeds maximum of {MAX_INPUT_BYTES} bytes")

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise OfflineMLError("input must be valid UTF-8") from exc

    features: list[list[float]] = []
    targets: list[float] = []
    expected_dim: Optional[int] = None

    for line_no, raw_line in enumerate(text.split("\n"), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        if len(features) >= max_rows:
            raise OfflineMLError(f"dataset exceeds maximum of {max_rows} rows")
        try:
            parsed = json.loads(
                stripped,
                parse_constant=_reject_json_constant,
                object_pairs_hook=_reject_duplicate_keys,
            )
        except (json.JSONDecodeError, RecursionError) as exc:
            raise OfflineMLError(f"line {line_no}: invalid JSON") from exc

        if not isinstance(parsed, dict):
            raise OfflineMLError(f"line {line_no}: row must be a JSON object")
        if "x" not in parsed:
            raise OfflineMLError(f"line {line_no}: missing required field 'x'")
        if target_field not in parsed:
            raise OfflineMLError(
                f"line {line_no}: missing required field '{target_field}'"
            )

        x_raw = parsed["x"]
        if not isinstance(x_raw, list) or len(x_raw) == 0:
            raise OfflineMLError(
                f"line {line_no}: field 'x' must be a non-empty JSON array"
            )
        if len(x_raw) > max_features:
            raise OfflineMLError(
                f"line {line_no}: feature count exceeds maximum of {max_features}"
            )
        if expected_dim is None:
            expected_dim = len(x_raw)
        elif len(x_raw) != expected_dim:
            raise OfflineMLError(
                f"line {line_no}: expected {expected_dim} features, got {len(x_raw)}"
            )

        x_row = [
            _to_finite_float(item, field_name="x", line_no=line_no) for item in x_raw
        ]
        y_val = _to_finite_float(
            parsed[target_field], field_name=target_field, line_no=line_no
        )
        if binary_only:
            if y_val not in (0.0, 1.0):
                raise OfflineMLError(
                    f"line {line_no}: field '{target_field}' must be binary (0 or 1)"
                )
        features.append(x_row)
        targets.append(y_val)

    if not features or expected_dim is None:
        raise OfflineMLError("dataset contains no data rows")

    return Dataset(
        features=features,
        targets=targets,
        feature_count=expected_dim,
        input_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        target_field=target_field,
    )


def parse_jsonl_features(
    raw_bytes: bytes,
    *,
    max_rows: int = MAX_ROWS,
    max_features: int = MAX_FEATURES,
) -> FeatureMatrix:
    """Parse and strictly validate a UTF-8 JSONL feature matrix {'x': [numbers]}."""
    if not _is_real_int(max_rows) or max_rows < 1 or max_rows > MAX_ROWS:
        raise OfflineMLError(f"max_rows must be an integer between 1 and {MAX_ROWS}")
    if not _is_real_int(max_features) or max_features < 1 or max_features > MAX_FEATURES:
        raise OfflineMLError(
            f"max_features must be an integer between 1 and {MAX_FEATURES}"
        )
    if len(raw_bytes) > MAX_INPUT_BYTES:
        raise OfflineMLError(f"input exceeds maximum of {MAX_INPUT_BYTES} bytes")

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise OfflineMLError("input must be valid UTF-8") from exc

    features: list[list[float]] = []
    expected_dim: Optional[int] = None

    for line_no, raw_line in enumerate(text.split("\n"), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        if len(features) >= max_rows:
            raise OfflineMLError(f"dataset exceeds maximum of {max_rows} rows")
        try:
            parsed = json.loads(
                stripped,
                parse_constant=_reject_json_constant,
                object_pairs_hook=_reject_duplicate_keys,
            )
        except (json.JSONDecodeError, RecursionError) as exc:
            raise OfflineMLError(f"line {line_no}: invalid JSON") from exc

        if not isinstance(parsed, dict):
            raise OfflineMLError(f"line {line_no}: row must be a JSON object")
        if "x" not in parsed:
            raise OfflineMLError(f"line {line_no}: missing required field 'x'")

        x_raw = parsed["x"]
        if not isinstance(x_raw, list) or len(x_raw) == 0:
            raise OfflineMLError(
                f"line {line_no}: field 'x' must be a non-empty JSON array"
            )
        if len(x_raw) > max_features:
            raise OfflineMLError(
                f"line {line_no}: feature count exceeds maximum of {max_features}"
            )
        if expected_dim is None:
            expected_dim = len(x_raw)
        elif len(x_raw) != expected_dim:
            raise OfflineMLError(
                f"line {line_no}: expected {expected_dim} features, got {len(x_raw)}"
            )

        features.append(
            [_to_finite_float(item, field_name="x", line_no=line_no) for item in x_raw]
        )

    if not features or expected_dim is None:
        raise OfflineMLError("dataset contains no data rows")

    return FeatureMatrix(
        features=features,
        feature_count=expected_dim,
        input_sha256=hashlib.sha256(raw_bytes).hexdigest(),
    )


def validate_train_config(config: TrainConfig) -> None:
    """Validate bounded training hyperparameters."""
    if config.task not in ("train", "distill", "logreg"):
        raise OfflineMLError("task must be 'train', 'distill', or 'logreg'")
    if not _is_real_int(config.steps) or config.steps < 1 or config.steps > MAX_STEPS:
        raise OfflineMLError(f"steps must be an integer between 1 and {MAX_STEPS}")
    if not _is_real_number(config.lr):
        raise OfflineMLError("lr must be a finite positive number")
    lr = float(config.lr)
    if not math.isfinite(lr) or lr <= 0.0 or lr > MAX_LR:
        raise OfflineMLError(f"lr must be in (0, {MAX_LR:g}]")
    if not _is_real_number(config.l2):
        raise OfflineMLError("l2 must be a finite non-negative number")
    l2 = float(config.l2)
    if not math.isfinite(l2) or l2 < 0.0 or l2 > MAX_L2:
        raise OfflineMLError(f"l2 must be in [0, {MAX_L2:g}]")
    if not _is_real_number(config.val_split):
        raise OfflineMLError("val_split must be a finite number in [0, 1)")
    val_split = float(config.val_split)
    if not math.isfinite(val_split) or val_split < 0.0 or val_split >= 1.0:
        raise OfflineMLError("val_split must be in [0, 1)")
    if not _is_real_int(config.seed):
        raise OfflineMLError("seed must be an integer")
    if (
        not _is_real_int(config.log_every)
        or config.log_every < 1
        or config.log_every > MAX_STEPS
    ):
        raise OfflineMLError(f"log_every must be an integer between 1 and {MAX_STEPS}")
    if not _is_real_int(config.max_ops) or config.max_ops < 1 or config.max_ops > MAX_OPS:
        raise OfflineMLError(f"max_ops must be an integer between 1 and {MAX_OPS}")


def _split_indices(
    row_count: int, val_split: float, seed: int
) -> tuple[list[int], list[int]]:
    if val_split == 0.0:
        return list(range(row_count)), []
    if row_count < 2:
        raise OfflineMLError(
            "at least 2 rows are required when val_split > 0; pass --val-split 0 for a single row"
        )
    val_count = int(round(row_count * val_split))
    val_count = max(1, min(row_count - 1, val_count))
    indices = list(range(row_count))
    rng = random.Random(seed)
    rng.shuffle(indices)
    return indices[val_count:], indices[:val_count]


def predict_linear(
    weights: Sequence[float], bias: float, x: Sequence[float]
) -> float:
    """Compute linear prediction bias + dot(weights, x)."""
    if len(weights) != len(x):
        raise OfflineMLError(
            f"feature length mismatch: expected {len(weights)}, got {len(x)}"
        )
    pred = float(bias)
    for w, xi in zip(weights, x):
        pred += float(w) * float(xi)
    if not math.isfinite(pred):
        raise OfflineMLError(
            "prediction overflowed to non-finite value; try a smaller --lr"
        )
    return pred


def _compute_mse(
    features: Sequence[Sequence[float]],
    targets: Sequence[float],
    indices: Sequence[int],
    weights: Sequence[float],
    bias: float,
) -> float:
    if not indices:
        raise OfflineMLError("cannot compute MSE on an empty split")
    total = 0.0
    for idx in indices:
        err = predict_linear(weights, bias, features[idx]) - targets[idx]
        sq = err * err
        if not math.isfinite(sq):
            raise OfflineMLError(
                "loss overflowed to non-finite value; try a smaller --lr"
            )
        total += sq
        if not math.isfinite(total):
            raise OfflineMLError(
                "loss overflowed to non-finite value; try a smaller --lr"
            )
    loss = total / len(indices)
    if not math.isfinite(loss):
        raise OfflineMLError("loss is not finite; try a smaller --lr")
    return loss


def train_linear(dataset: Dataset, config: TrainConfig) -> TrainResult:
    """Run deterministic CPU batch gradient descent for linear regression (MSE)."""
    validate_train_config(config)
    if config.task not in ("train", "distill"):
        raise OfflineMLError("train_linear supports task 'train' or 'distill'")
    expected_field = "y" if config.task == "train" else "teacher"
    if dataset.target_field != expected_field:
        raise OfflineMLError(
            f"task '{config.task}' expects target field '{expected_field}', "
            f"got '{dataset.target_field}'"
        )

    total_rows = len(dataset.features)
    dim = dataset.feature_count
    if total_rows < 1 or dim < 1 or len(dataset.targets) != total_rows:
        raise OfflineMLError("dataset is empty or malformed")

    estimated_ops = config.steps * total_rows * dim
    if estimated_ops > config.max_ops:
        raise OfflineMLError(
            f"requested computation ({estimated_ops} ops) exceeds bound ({config.max_ops} ops)"
        )

    lr = float(config.lr)
    val_split = float(config.val_split)
    train_idx, val_idx = _split_indices(total_rows, val_split, config.seed)

    weights = [0.0] * dim
    bias = 0.0
    initial_loss = _compute_mse(
        dataset.features, dataset.targets, train_idx, weights, bias
    )

    scale = 2.0 / len(train_idx)
    metrics: list[dict[str, Any]] = []
    final_loss = initial_loss
    final_val_loss: Optional[float] = None

    for step in range(1, config.steps + 1):
        grad_w = [0.0] * dim
        grad_b = 0.0
        for idx in train_idx:
            row = dataset.features[idx]
            err = predict_linear(weights, bias, row) - dataset.targets[idx]
            grad_b += err
            for j in range(dim):
                grad_w[j] += err * row[j]

        if not math.isfinite(grad_b):
            raise OfflineMLError(
                "gradient overflowed to non-finite value; try a smaller --lr"
            )
        for j in range(dim):
            if not math.isfinite(grad_w[j]):
                raise OfflineMLError(
                    "gradient overflowed to non-finite value; try a smaller --lr"
                )
            step_grad = grad_w[j] * scale
            if config.l2 > 0.0:
                step_grad += float(config.l2) * weights[j]
            if not math.isfinite(step_grad):
                raise OfflineMLError(
                    "gradient overflowed to non-finite value; try a smaller --lr"
                )
            new_w = weights[j] - lr * step_grad
            if not math.isfinite(new_w):
                raise OfflineMLError(
                    "weights overflowed to non-finite value; try a smaller --lr"
                )
            weights[j] = new_w

        new_b = bias - lr * (grad_b * scale)
        if not math.isfinite(new_b):
            raise OfflineMLError(
                "bias overflowed to non-finite value; try a smaller --lr"
            )
        bias = new_b

        if step % config.log_every == 0 or step == config.steps:
            final_loss = _compute_mse(
                dataset.features, dataset.targets, train_idx, weights, bias
            )
            final_val_loss = (
                _compute_mse(dataset.features, dataset.targets, val_idx, weights, bias)
                if val_idx
                else None
            )
            metrics.append(
                {
                    "step": step,
                    "loss": final_loss,
                    "val_loss": final_val_loss,
                    "task": config.task,
                }
            )

    return TrainResult(
        task=config.task,
        target_field=dataset.target_field,
        input_sha256=dataset.input_sha256,
        feature_count=dim,
        weights=weights,
        bias=bias,
        initial_loss=initial_loss,
        final_step=config.steps,
        final_loss=final_loss,
        final_val_loss=final_val_loss,
        total_rows=total_rows,
        train_rows=len(train_idx),
        val_rows=len(val_idx),
        metrics=metrics,
        config=config,
    )


def _sigmoid(z: float) -> float:
    if not math.isfinite(z):
        raise OfflineMLError("logit overflowed to non-finite value; try a smaller --lr")
    if z >= 0.0:
        if z > 709.0:
            return 1.0
        return 1.0 / (1.0 + math.exp(-z))
    if z < -709.0:
        return 0.0
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _bce_loss(z: float, y: float) -> float:
    if not math.isfinite(z):
        raise OfflineMLError("logit overflowed to non-finite value; try a smaller --lr")
    abs_z = abs(z)
    tail = math.log1p(math.exp(-abs_z)) if abs_z <= 709.0 else 0.0
    loss = (z if z > 0.0 else 0.0) - z * y + tail
    if not math.isfinite(loss):
        raise OfflineMLError("loss overflowed to non-finite value; try a smaller --lr")
    return loss


def _eval_logreg(
    features: Sequence[Sequence[float]],
    targets: Sequence[float],
    indices: Sequence[int],
    weights: Sequence[float],
    bias: float,
) -> tuple[float, float]:
    if not indices:
        raise OfflineMLError("cannot evaluate logistic regression on an empty split")
    total_loss = 0.0
    correct = 0
    for idx in indices:
        z = predict_linear(weights, bias, features[idx])
        y = targets[idx]
        total_loss += _bce_loss(z, y)
        if not math.isfinite(total_loss):
            raise OfflineMLError("loss overflowed to non-finite value; try a smaller --lr")
        pred = 1.0 if z >= 0.0 else 0.0
        if pred == y:
            correct += 1
    loss = total_loss / len(indices)
    if not math.isfinite(loss):
        raise OfflineMLError("loss is not finite; try a smaller --lr")
    return loss, correct / len(indices)


def train_logreg(dataset: Dataset, config: TrainConfig) -> LogRegResult:
    """Run deterministic CPU batch gradient descent for binary logistic regression.

    Minimizes mean BCE + 0.5 * l2 * sum(w_j^2) (bias is unregularized).
    Reported metric 'loss' and 'val_loss' are unregularized mean BCE so train
    and validation splits remain directly comparable.
    """
    validate_train_config(config)
    if config.task != "logreg":
        raise OfflineMLError("train_logreg requires task 'logreg'")
    if dataset.target_field != "y":
        raise OfflineMLError(
            f"task 'logreg' expects target field 'y', got '{dataset.target_field}'"
        )

    total_rows = len(dataset.features)
    dim = dataset.feature_count
    if total_rows < 1 or dim < 1 or len(dataset.targets) != total_rows:
        raise OfflineMLError("dataset is empty or malformed")

    for row_idx, y_val in enumerate(dataset.targets, start=1):
        if y_val not in (0.0, 1.0):
            raise OfflineMLError(
                f"row {row_idx}: logistic regression requires binary labels (0 or 1)"
            )

    estimated_ops = config.steps * total_rows * dim
    if estimated_ops > config.max_ops:
        raise OfflineMLError(
            f"requested computation ({estimated_ops} ops) exceeds bound ({config.max_ops} ops)"
        )

    lr = float(config.lr)
    l2 = float(config.l2)
    train_idx, val_idx = _split_indices(total_rows, float(config.val_split), config.seed)

    weights = [0.0] * dim
    bias = 0.0
    initial_loss, final_accuracy = _eval_logreg(
        dataset.features, dataset.targets, train_idx, weights, bias
    )
    final_loss = initial_loss
    final_val_loss: Optional[float] = None
    final_val_accuracy: Optional[float] = None
    scale = 1.0 / len(train_idx)
    metrics: list[dict[str, Any]] = []

    for step in range(1, config.steps + 1):
        grad_w = [0.0] * dim
        grad_b = 0.0
        for idx in train_idx:
            row = dataset.features[idx]
            z = predict_linear(weights, bias, row)
            err = _sigmoid(z) - dataset.targets[idx]
            grad_b += err
            for j in range(dim):
                grad_w[j] += err * row[j]

        if not math.isfinite(grad_b):
            raise OfflineMLError(
                "gradient overflowed to non-finite value; try a smaller --lr"
            )
        for j in range(dim):
            if not math.isfinite(grad_w[j]):
                raise OfflineMLError(
                    "gradient overflowed to non-finite value; try a smaller --lr"
                )
            step_grad = grad_w[j] * scale + l2 * weights[j]
            if not math.isfinite(step_grad):
                raise OfflineMLError(
                    "gradient overflowed to non-finite value; try a smaller --lr"
                )
            new_w = weights[j] - lr * step_grad
            if not math.isfinite(new_w):
                raise OfflineMLError(
                    "weights overflowed to non-finite value; try a smaller --lr"
                )
            weights[j] = new_w

        new_b = bias - lr * (grad_b * scale)
        if not math.isfinite(new_b):
            raise OfflineMLError(
                "bias overflowed to non-finite value; try a smaller --lr"
            )
        bias = new_b

        if step % config.log_every == 0 or step == config.steps:
            final_loss, final_accuracy = _eval_logreg(
                dataset.features, dataset.targets, train_idx, weights, bias
            )
            if val_idx:
                final_val_loss, final_val_accuracy = _eval_logreg(
                    dataset.features, dataset.targets, val_idx, weights, bias
                )
            else:
                final_val_loss = None
                final_val_accuracy = None
            metrics.append(
                {
                    "step": step,
                    "loss": final_loss,
                    "accuracy": final_accuracy,
                    "val_loss": final_val_loss,
                    "val_accuracy": final_val_accuracy,
                    "task": "logreg",
                }
            )

    return LogRegResult(
        task="logreg",
        target_field=dataset.target_field,
        input_sha256=dataset.input_sha256,
        feature_count=dim,
        weights=weights,
        bias=bias,
        initial_loss=initial_loss,
        final_step=config.steps,
        final_loss=final_loss,
        final_accuracy=final_accuracy,
        final_val_loss=final_val_loss,
        final_val_accuracy=final_val_accuracy,
        total_rows=total_rows,
        train_rows=len(train_idx),
        val_rows=len(val_idx),
        metrics=metrics,
        config=config,
    )


def logreg_weights_to_payload(result: LogRegResult) -> dict[str, Any]:
    """Convert a LogRegResult into the versioned JSON weights artifact schema."""
    return {
        "version": SCHEMA_VERSION,
        "format": LOGREG_WEIGHTS_FORMAT,
        "task": result.task,
        "target_field": result.target_field,
        "input_sha256": result.input_sha256,
        "feature_count": result.feature_count,
        "weights": list(result.weights),
        "bias": result.bias,
        "hyperparameters": {
            "steps": result.config.steps,
            "lr": float(result.config.lr),
            "l2": float(result.config.l2),
            "val_split": float(result.config.val_split),
            "seed": result.config.seed,
            "log_every": result.config.log_every,
        },
        "dataset": {
            "total_rows": result.total_rows,
            "train_rows": result.train_rows,
            "val_rows": result.val_rows,
        },
        "metrics": {
            "initial_loss": result.initial_loss,
            "final_step": result.final_step,
            "final_loss": result.final_loss,
            "final_accuracy": result.final_accuracy,
            "final_val_loss": result.final_val_loss,
            "final_val_accuracy": result.final_val_accuracy,
        },
    }


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    total = 0.0
    for x, y in zip(a, b):
        total += x * y
    if not math.isfinite(total):
        raise OfflineMLError("numerical overflow in vector dot product")
    return total


def _norm(v: Sequence[float]) -> float:
    total = 0.0
    for x in v:
        total += x * x
    if not math.isfinite(total):
        raise OfflineMLError("numerical overflow in vector norm")
    return math.sqrt(total)


def _orthogonalize(vec: list[float], basis: Sequence[Sequence[float]]) -> list[float]:
    out = list(vec)
    for b in basis:
        proj = _dot(out, b)
        for j in range(len(out)):
            out[j] -= proj * b[j]
    return out


def _pick_orthogonal_unit(dim: int, basis: Sequence[Sequence[float]]) -> list[float]:
    best_vec: Optional[list[float]] = None
    best_norm = -1.0
    for j in range(dim):
        cand = [0.0] * dim
        cand[j] = 1.0
        orth = _orthogonalize(cand, basis)
        nrm = _norm(orth)
        if nrm > best_norm:
            best_norm = nrm
            best_vec = [x / nrm for x in orth] if nrm > 0.0 else None
    if best_vec is None or best_norm <= 0.0:
        out = [0.0] * dim
        out[0] = 1.0
        return out
    return best_vec


def _canonicalize_sign(vec: list[float]) -> list[float]:
    pivot = 0
    best_abs = -1.0
    for j, val in enumerate(vec):
        av = abs(val)
        if av > best_abs:
            best_abs = av
            pivot = j
    if vec[pivot] < 0.0:
        return [-x for x in vec]
    return vec


def _matvec(matrix: Sequence[Sequence[float]], vec: Sequence[float]) -> list[float]:
    dim = len(vec)
    out = [0.0] * dim
    for i in range(dim):
        row = matrix[i]
        total = 0.0
        for j in range(dim):
            total += row[j] * vec[j]
        if not math.isfinite(total):
            raise OfflineMLError("numerical overflow in PCA power iteration")
        out[i] = total
    return out


def compute_pca(
    matrix: FeatureMatrix,
    *,
    components: int = 2,
    iters: int = 100,
    seed: int = 42,
    include_projected: bool = True,
    max_ops: int = MAX_OPS,
) -> dict[str, Any]:
    """Compute deterministic power-iteration PCA with Gram-Schmidt deflation."""
    rows = len(matrix.features)
    dim = matrix.feature_count
    if rows < 2:
        raise OfflineMLError("PCA requires at least 2 rows")
    if dim < 1:
        raise OfflineMLError("PCA requires at least 1 feature")
    if not _is_real_int(components) or components < 1 or components > MAX_PCA_COMPONENTS:
        raise OfflineMLError(
            f"components must be an integer between 1 and {MAX_PCA_COMPONENTS}"
        )
    if components > dim:
        raise OfflineMLError(
            f"components ({components}) cannot exceed feature count ({dim})"
        )
    if not _is_real_int(iters) or iters < 1 or iters > MAX_PCA_ITERS:
        raise OfflineMLError(
            f"iters must be an integer between 1 and {MAX_PCA_ITERS}"
        )
    if not _is_real_int(seed):
        raise OfflineMLError("seed must be an integer")

    estimated_ops = rows * dim * dim + components * iters * dim * dim
    if estimated_ops > max_ops:
        raise OfflineMLError(
            f"requested PCA computation ({estimated_ops} ops) exceeds bound ({max_ops} ops)"
        )

    # Center data
    mean = [0.0] * dim
    for row in matrix.features:
        for j in range(dim):
            mean[j] += row[j]
    mean = [m / rows for m in mean]
    if not all(math.isfinite(m) for m in mean):
        raise OfflineMLError("feature mean overflowed to non-finite value")

    centered: list[list[float]] = []
    for row in matrix.features:
        c_row = [row[j] - mean[j] for j in range(dim)]
        if not all(math.isfinite(v) for v in c_row):
            raise OfflineMLError("centered feature overflowed to non-finite value")
        centered.append(c_row)

    # Symmetric sample covariance matrix
    denom = float(rows - 1)
    cov = [[0.0] * dim for _ in range(dim)]
    for i in range(dim):
        for j in range(i, dim):
            total = 0.0
            for row in centered:
                total += row[i] * row[j]
            val = total / denom
            if not math.isfinite(val):
                raise OfflineMLError("covariance matrix overflowed to non-finite value")
            cov[i][j] = val
            cov[j][i] = val

    total_variance = 0.0
    for i in range(dim):
        total_variance += cov[i][i]
    if not math.isfinite(total_variance):
        raise OfflineMLError("total variance overflowed to non-finite value")
    if total_variance < 0.0:
        total_variance = 0.0

    # Deflated residual covariance matrix
    residual = [list(row) for row in cov]
    rng = random.Random(seed)
    vectors: list[list[float]] = []
    explained_variance: list[float] = []

    for _ in range(components):
        init = [rng.gauss(0.0, 1.0) for _ in range(dim)]
        vec = _orthogonalize(init, vectors)
        nrm = _norm(vec)
        if nrm <= 1e-15:
            vec = _pick_orthogonal_unit(dim, vectors)
        else:
            vec = [x / nrm for x in vec]

        for _step in range(iters):
            nxt = _matvec(residual, vec)
            nxt = _orthogonalize(nxt, vectors)
            nxt_norm = _norm(nxt)
            if nxt_norm <= 1e-15:
                break
            nxt = [x / nxt_norm for x in nxt]
            # Stop early once converged up to sign
            alignment = abs(_dot(vec, nxt))
            vec = nxt
            if alignment >= 1.0 - 1e-14:
                break

        vec = _orthogonalize(vec, vectors)
        final_norm = _norm(vec)
        if final_norm <= 1e-15:
            vec = _pick_orthogonal_unit(dim, vectors)
        else:
            vec = [x / final_norm for x in vec]
        vec = _canonicalize_sign(vec)

        cv = _matvec(cov, vec)
        eig = _dot(vec, cv)
        if eig < 0.0:
            eig = 0.0
        vectors.append(vec)
        explained_variance.append(eig)

        # Hotelling deflation on residual covariance
        res_v = _matvec(residual, vec)
        res_eig = max(0.0, _dot(vec, res_v))
        for i in range(dim):
            vi = res_eig * vec[i]
            for j in range(dim):
                residual[i][j] -= vi * vec[j]

    explained_ratio: list[float] = []
    cumulative_ratio: list[float] = []
    running = 0.0
    for eig in explained_variance:
        ratio = (eig / total_variance) if total_variance > 0.0 else 0.0
        running = min(1.0, running + ratio)
        explained_ratio.append(ratio)
        cumulative_ratio.append(running)

    payload: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        "format": PCA_FORMAT,
        "task": "pca",
        "rows": rows,
        "features": dim,
        "components": components,
        "total_variance": total_variance,
        "mean": mean,
        "explained_variance": explained_variance,
        "explained_variance_ratio": explained_ratio,
        "cumulative_variance_ratio": cumulative_ratio,
        "vectors": vectors,
    }
    if include_projected:
        cap = min(rows, MAX_PROJECTED_ROWS)
        payload["projected"] = [
            [_dot(centered[r], v) for v in vectors] for r in range(cap)
        ]
        if rows > cap:
            payload["projected_truncated"] = True
    return payload


def parse_float_grid(raw: str, *, name: str, positive_only: bool) -> list[float]:
    """Parse a comma-separated list of bounded finite floats for hpo-grid."""
    if not isinstance(raw, str) or not raw.strip():
        raise OfflineMLError(f"{name} must be a non-empty comma-separated list")
    parts = raw.split(",")
    if len(parts) > MAX_GRID_VALUES:
        raise OfflineMLError(f"{name} cannot contain more than {MAX_GRID_VALUES} values")
    values: list[float] = []
    for part in parts:
        token = part.strip()
        if not token:
            raise OfflineMLError(f"{name} contains an empty entry")
        try:
            val = float(token)
        except ValueError as exc:
            raise OfflineMLError(f"{name} contains an invalid number") from exc
        if not math.isfinite(val):
            raise OfflineMLError(f"{name} must contain only finite numbers")
        if positive_only:
            if val <= 0.0 or val > MAX_LR:
                raise OfflineMLError(f"{name} values must be in (0, {MAX_LR:g}]")
        else:
            if val < 0.0 or val > MAX_L2:
                raise OfflineMLError(f"{name} values must be in [0, {MAX_L2:g}]")
        values.append(val)
    return values


def run_hpo_grid(
    dataset: Dataset,
    *,
    task: str,
    lrs: Sequence[float],
    l2s: Sequence[float],
    steps: int = 50,
    val_split: float = 0.2,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Run deterministic grid search over linear or logistic regression."""
    if task not in ("linear", "logreg"):
        raise OfflineMLError("hpo-grid task must be 'linear' or 'logreg'")
    if not lrs or not l2s:
        raise OfflineMLError("hpo-grid requires non-empty lr and l2 grids")
    if len(lrs) > MAX_GRID_VALUES or len(l2s) > MAX_GRID_VALUES:
        raise OfflineMLError(f"grid axis cannot exceed {MAX_GRID_VALUES} values")
    trial_total = len(lrs) * len(l2s)
    if trial_total > MAX_GRID_TRIALS:
        raise OfflineMLError(
            f"grid contains {trial_total} trials; maximum is {MAX_GRID_TRIALS}"
        )

    estimated_ops = trial_total * steps * len(dataset.features) * dataset.feature_count
    if estimated_ops > MAX_GRID_OPS:
        raise OfflineMLError(
            f"requested grid computation ({estimated_ops} ops) exceeds bound ({MAX_GRID_OPS} ops)"
        )

    # Validate hyperparameters and split upfront using a probe config
    internal_task = "train" if task == "linear" else "logreg"
    probe_cfg = TrainConfig(
        task=internal_task,
        steps=steps,
        lr=lrs[0],
        l2=l2s[0],
        val_split=val_split,
        seed=seed,
        log_every=steps,
    )
    validate_train_config(probe_cfg)
    _split_indices(len(dataset.features), float(val_split), seed)

    trials: list[dict[str, Any]] = []
    trial_idx = 0
    for lr in lrs:
        for l2 in l2s:
            trial_idx += 1
            cfg = TrainConfig(
                task=internal_task,
                steps=steps,
                lr=float(lr),
                l2=float(l2),
                val_split=float(val_split),
                seed=seed,
                log_every=steps,
            )
            t0 = time.perf_counter()
            try:
                if task == "linear":
                    res = train_linear(dataset, cfg)
                    score = (
                        res.final_val_loss
                        if res.final_val_loss is not None
                        else res.final_loss
                    )
                else:
                    lres = train_logreg(dataset, cfg)
                    score = (
                        lres.final_val_loss
                        if lres.final_val_loss is not None
                        else lres.final_loss
                    )
                duration_s = round(max(0.0, time.perf_counter() - t0), 6)
                trials.append(
                    {
                        "trial_id": f"t{trial_idx}",
                        "params": {"lr": float(lr), "l2": float(l2)},
                        "score": score,
                        "duration_s": duration_s,
                        "state": "complete",
                    }
                )
            except OfflineMLError:
                duration_s = round(max(0.0, time.perf_counter() - t0), 6)
                trials.append(
                    {
                        "trial_id": f"t{trial_idx}",
                        "params": {"lr": float(lr), "l2": float(l2)},
                        "score": None,
                        "duration_s": duration_s,
                        "state": "failed",
                    }
                )
    return trials


_SYNTH_RAG_TOPICS: tuple[tuple[str, str, str, str], ...] = (
    (
        "vector cache",
        "HNSW indexing",
        "low-latency approximate nearest neighbor search",
        "sub-millisecond recall under 95% accuracy",
    ),
    (
        "KV cache quantization",
        "8-bit integer scaling",
        "reduced GPU memory footprint during long-context decoding",
        "nearly two times longer batch context lengths",
    ),
    (
        "batch scheduler",
        "continuous dynamic batching",
        "higher GPU utilization across mixed prompt lengths",
        "stable tail latency under concurrent load",
    ),
    (
        "gradient clipping",
        "global L2 norm scaling",
        "protection against exploding parameter updates",
        "smoother convergence with higher learning rates",
    ),
    (
        "MinHash deduplication",
        "word shingle signatures",
        "fast near-duplicate document clustering across corpora",
        "lower train-eval contamination risk",
    ),
    (
        "BM25 retriever",
        "term-frequency saturation and IDF weighting",
        "deterministic lexical ranking without embedding models",
        "strong baseline recall on rare technical terms",
    ),
    (
        "LoRA adapter",
        "low-rank matrix decomposition",
        "parameter-efficient fine-tuning on frozen base weights",
        "small adapter checkpoints with fast task switching",
    ),
    (
        "temperature scaling",
        "single-scalar logit calibration",
        "improved expected calibration error on validation logits",
        "unchanged top-1 classification accuracy",
    ),
)

_SYNTH_RAG_DISTRACTORS: tuple[str, ...] = (
    "Unrelated archival note about seasonal office thermostat scheduling and lighting presets.",
    "Legacy inventory summary covering spare cooling fans, cables, and rack mounting brackets.",
    "Routine maintenance reminder for weekly backup rotation and power strip inspections.",
    "Historical changelog entry describing stylesheet margin adjustments on static status pages.",
)


def generate_synthetic_rows(
    *,
    preset: str,
    rows: int = 100,
    features: int = 4,
    noise: float = 0.1,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generate deterministic offline synthetic JSONL rows."""
    if preset not in ("linear", "classification", "clusters", "rag-cases"):
        raise OfflineMLError(
            "preset must be 'linear', 'classification', 'clusters', or 'rag-cases'"
        )
    if not _is_real_int(rows) or rows < 1 or rows > MAX_SYNTH_ROWS:
        raise OfflineMLError(f"rows must be an integer between 1 and {MAX_SYNTH_ROWS}")
    if not _is_real_int(features) or features < 1 or features > MAX_SYNTH_FEATURES:
        raise OfflineMLError(
            f"features must be an integer between 1 and {MAX_SYNTH_FEATURES}"
        )
    if not _is_real_number(noise):
        raise OfflineMLError("noise must be a finite non-negative number")
    noise_f = float(noise)
    if not math.isfinite(noise_f) or noise_f < 0.0 or noise_f > MAX_SYNTH_NOISE:
        raise OfflineMLError(f"noise must be in [0, {MAX_SYNTH_NOISE:g}]")
    if not _is_real_int(seed):
        raise OfflineMLError("seed must be an integer")

    rng = random.Random(seed)
    out: list[dict[str, Any]] = []

    if preset == "linear":
        true_w = [rng.uniform(-2.5, 2.5) for _ in range(features)]
        true_b = rng.uniform(-1.5, 1.5)
        for _ in range(rows):
            x = [round(rng.uniform(-2.0, 2.0), 6) for _ in range(features)]
            y = true_b + sum(w * xi for w, xi in zip(true_w, x))
            if noise_f > 0.0:
                y += rng.gauss(0.0, noise_f)
            out.append({"x": x, "y": round(y, 6)})
    elif preset == "classification":
        true_w = [rng.uniform(-2.0, 2.0) for _ in range(features)]
        if all(abs(w) < 0.1 for w in true_w):
            true_w[0] = 1.0
        for _ in range(rows):
            x = [round(rng.gauss(0.0, 1.0), 6) for _ in range(features)]
            z = sum(w * xi for w, xi in zip(true_w, x))
            if noise_f > 0.0:
                z += rng.gauss(0.0, noise_f)
            out.append({"x": x, "y": 1 if z >= 0.0 else 0})
    elif preset == "clusters":
        k = min(3, rows)
        centers = [
            [rng.uniform(-1.0, 1.0) for _ in range(features)] for _ in range(k)
        ]
        # Push centers apart deterministically so clusters are well separated
        for c in range(k):
            centers[c][c % features] += 4.0 * (1.0 if c % 2 == 0 else -1.0)
        labels = [i % k for i in range(rows)]
        rng.shuffle(labels)
        spread = max(0.05, noise_f)
        for label in labels:
            center = centers[label]
            x = [round(center[j] + rng.gauss(0.0, spread), 6) for j in range(features)]
            out.append({"x": x, "cluster": label})
    else:  # rag-cases
        noisy_prob = min(0.8, noise_f / MAX_SYNTH_NOISE)
        for i in range(rows):
            topic, mechanism, benefit, outcome = _SYNTH_RAG_TOPICS[
                i % len(_SYNTH_RAG_TOPICS)
            ]
            query = f"How does {topic} improve inference or training behavior?"
            reference = (
                f"The {topic} uses {mechanism} to deliver {benefit}, "
                f"achieving {outcome}."
            )
            primary_ctx = (
                f"Technical note #{i + 1}: {topic.capitalize()} relies on {mechanism}. "
                f"This design provides {benefit} and {outcome}."
            )
            distractor = _SYNTH_RAG_DISTRACTORS[
                rng.randrange(len(_SYNTH_RAG_DISTRACTORS))
            ]
            contexts = [primary_ctx, distractor]
            if rng.random() < noisy_prob:
                answer = (
                    f"The {topic} is generally helpful, though external factors "
                    f"like unverified schedule rumors or generic defaults may apply."
                )
            else:
                answer = (
                    f"The {topic} applies {mechanism} to provide {benefit}, "
                    f"resulting in {outcome}."
                )
            out.append(
                {
                    "query": query,
                    "answer": answer,
                    "contexts": contexts,
                    "reference": reference,
                }
            )

    return out


def format_metrics_jsonl(metrics: Sequence[dict[str, Any]]) -> str:
    """Serialize metric records as compact, strict JSON Lines."""
    lines = [
        json.dumps(row, allow_nan=False, separators=(",", ":")) for row in metrics
    ]
    return "\n".join(lines) + ("\n" if lines else "")


def weights_to_payload(result: TrainResult) -> dict[str, Any]:
    """Convert a TrainResult into the versioned JSON weights artifact schema."""
    return {
        "version": SCHEMA_VERSION,
        "format": WEIGHTS_FORMAT,
        "task": result.task,
        "target_field": result.target_field,
        "input_sha256": result.input_sha256,
        "feature_count": result.feature_count,
        "weights": list(result.weights),
        "bias": result.bias,
        "hyperparameters": {
            "steps": result.config.steps,
            "lr": float(result.config.lr),
            "val_split": float(result.config.val_split),
            "seed": result.config.seed,
            "log_every": result.config.log_every,
        },
        "dataset": {
            "total_rows": result.total_rows,
            "train_rows": result.train_rows,
            "val_rows": result.val_rows,
        },
        "metrics": {
            "initial_loss": result.initial_loss,
            "final_step": result.final_step,
            "final_loss": result.final_loss,
            "final_val_loss": result.final_val_loss,
        },
    }


def _validate_output_path(path: str | Path) -> Path:
    raw = str(path)
    if not raw.strip():
        raise OfflineMLError("output path must not be empty")
    target = Path(raw)
    parent = target.parent
    if not parent.exists() or not parent.is_dir():
        raise OfflineMLError("output parent directory does not exist")
    if target.exists() or target.is_symlink():
        raise OfflineMLError("output file already exists; refusing to overwrite")
    return target


def write_text_no_overwrite(path: str | Path, content: str) -> Path:
    """Create a new UTF-8 file atomically; refuse to overwrite existing targets."""
    target = _validate_output_path(path)
    try:
        with target.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
    except FileExistsError as exc:
        raise OfflineMLError(
            "output file already exists; refusing to overwrite"
        ) from exc
    except IsADirectoryError as exc:
        raise OfflineMLError("output path is a directory") from exc
    except OSError as exc:
        raise OfflineMLError(f"failed to write output file: {exc}") from exc
    return target


def _parse_proc_meminfo(text: str) -> tuple[Optional[int], Optional[int]]:
    total_bytes: Optional[int] = None
    available_bytes: Optional[int] = None
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        key = key.strip()
        if key not in ("MemTotal", "MemAvailable"):
            continue
        parts = rest.strip().split()
        if not parts:
            continue
        try:
            value = int(parts[0])
        except ValueError:
            continue
        if value < 0:
            continue
        unit = parts[1].lower() if len(parts) > 1 else "kb"
        if unit in ("kb", "kib"):
            multiplier = 1024
        elif unit == "b":
            multiplier = 1
        else:
            continue
        if key == "MemTotal":
            total_bytes = value * multiplier
        else:
            available_bytes = value * multiplier
    return total_bytes, available_bytes


def _probe_memory() -> dict[str, Any]:
    if os.name == "nt":
        try:
            status = _WindowsMemoryStatusEx()
            status.dwLength = ctypes.sizeof(_WindowsMemoryStatusEx)
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            global_memory_status_ex = kernel32.GlobalMemoryStatusEx
            global_memory_status_ex.argtypes = [ctypes.POINTER(_WindowsMemoryStatusEx)]
            global_memory_status_ex.restype = ctypes.c_int
            if global_memory_status_ex(ctypes.byref(status)):
                return {
                    "total_bytes": int(status.ullTotalPhys),
                    "available_bytes": int(status.ullAvailPhys),
                    "probe": "windows.GlobalMemoryStatusEx",
                }
        except (AttributeError, OSError, ValueError):
            pass

    if os.name == "posix":
        meminfo_path = Path("/proc/meminfo")
        if meminfo_path.is_file():
            try:
                with meminfo_path.open("rb") as handle:
                    raw = handle.read(MAX_PROC_MEMINFO_BYTES)
                total_bytes, available_bytes = _parse_proc_meminfo(
                    raw.decode("utf-8", errors="replace")
                )
                if total_bytes is not None or available_bytes is not None:
                    return {
                        "total_bytes": total_bytes,
                        "available_bytes": available_bytes,
                        "probe": "proc.meminfo",
                    }
            except OSError:
                pass

    if hasattr(os, "sysconf"):
        try:
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            total_pages = int(os.sysconf("SC_PHYS_PAGES"))
            total_bytes = (
                page_size * total_pages if page_size > 0 and total_pages >= 0 else None
            )
            available_bytes = None
            try:
                avail_pages = int(os.sysconf("SC_AVPHYS_PAGES"))
                if page_size > 0 and avail_pages >= 0:
                    available_bytes = page_size * avail_pages
            except (ValueError, OSError):
                available_bytes = None
            if total_bytes is not None or available_bytes is not None:
                return {
                    "total_bytes": total_bytes,
                    "available_bytes": available_bytes,
                    "probe": "os.sysconf",
                }
        except (ValueError, OSError):
            pass

    return {
        "total_bytes": None,
        "available_bytes": None,
        "probe": "unavailable",
    }


def _probe_cpu_affinity() -> Optional[int]:
    sched_getaffinity = getattr(os, "sched_getaffinity", None)
    if sched_getaffinity is None:
        return None
    try:
        return len(sched_getaffinity(0))
    except OSError:
        return None


def _probe_module_available(name: str, find_spec: Callable[[str], Any]) -> bool:
    if not name or not isinstance(name, str):
        return False
    try:
        return find_spec(name) is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


def collect_diagnostics(
    *,
    executables: Sequence[str] = PROBED_EXECUTABLES,
    modules: Sequence[str] = PROBED_MODULES,
    which_fn: Optional[Callable[[str], Optional[str]]] = None,
    find_spec_fn: Optional[Callable[[str], Any]] = None,
    memory_probe_fn: Optional[Callable[[], dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Collect safe, stdlib-only local hardware and environment diagnostics."""
    which = which_fn if which_fn is not None else shutil.which
    find_spec = find_spec_fn if find_spec_fn is not None else importlib.util.find_spec
    memory_probe = memory_probe_fn if memory_probe_fn is not None else _probe_memory

    exec_status = {name: bool(which(name)) for name in executables}
    mod_status = {name: _probe_module_available(name, find_spec) for name in modules}
    memory = memory_probe()

    return {
        "version": SCHEMA_VERSION,
        "format": DIAGNOSTICS_FORMAT,
        "runtime": {
            "os_name": os.name,
            "sys_platform": sys.platform,
            "machine": platform.machine() or None,
            "python_implementation": platform.python_implementation(),
            "python_version": platform.python_version(),
            "python_version_info": list(sys.version_info[:3]),
        },
        "cpu": {
            "logical_count": os.cpu_count(),
            "affinity_count": _probe_cpu_affinity(),
        },
        "memory": memory,
        "executables": exec_status,
        "python_modules": mod_status,
        "capabilities": {
            "offline_linear_cpu": True,
            "numpy_discoverable": mod_status.get("numpy", False),
            "torch_discoverable": mod_status.get("torch", False),
            "onnxruntime_discoverable": mod_status.get("onnxruntime", False),
            "gpu_verified": False,
            "subprocesses_used": False,
            "network_used": False,
        },
        "notes": [
            "Executable checks report PATH presence booleans only; binaries are not executed and full paths are omitted.",
            "Python module checks use importlib.util.find_spec without importing modules or verifying versions or accelerators.",
            "Memory probes are best-effort standard-library checks and return null when unavailable.",
        ],
    }


def _add_training_arguments(parser: argparse.ArgumentParser, target_desc: str) -> None:
    parser.add_argument(
        "input",
        help=f"Path to UTF-8 JSONL file with {target_desc}, or '-' for stdin.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=50,
        help=f"Number of batch gradient descent steps (1..{MAX_STEPS}, default: 50).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.01,
        help=f"Learning rate in (0, {MAX_LR:g}] (default: 0.01).",
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.2,
        help="Fraction of rows reserved for deterministic validation in [0, 1) (default: 0.2).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic integer seed for train/validation split (default: 42).",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=1,
        help=f"Emit metrics every N steps plus final step (1..{MAX_STEPS}, default: 1).",
    )
    parser.add_argument(
        "--weights-out",
        default=None,
        help="Optional path to write trained weights JSON (refuses to overwrite existing files).",
    )
    parser.add_argument(
        "--metrics-out",
        default=None,
        help="Optional path to write JSONL metrics (refuses to overwrite). Defaults to stdout.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="offline_ml",
        description="Optional stdlib-only offline linear training and diagnostics helper for NeuralForge.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser(
        "train",
        help="Train CPU linear regression (MSE) on {'x':[numbers],'y':number} JSONL.",
    )
    _add_training_arguments(train_parser, '{"x":[numbers],"y":number}')

    distill_parser = subparsers.add_parser(
        "distill",
        help="Fit linear student on offline teacher labels {'x':[numbers],'teacher':number} JSONL.",
    )
    _add_training_arguments(distill_parser, '{"x":[numbers],"teacher":number}')

    diag_parser = subparsers.add_parser(
        "diagnostics",
        help="Print safe stdlib-only CPU, RAM, PATH, and module discoverability JSON.",
    )
    diag_parser.add_argument(
        "--pretty",
        action="store_true",
        help="Format diagnostics JSON with indentation.",
    )

    logreg_parser = subparsers.add_parser(
        "logreg",
        help="Train CPU binary logistic regression on {'x':[numbers],'y':0|1} JSONL.",
    )
    _add_training_arguments(logreg_parser, '{"x":[numbers],"y":0|1}')
    logreg_parser.add_argument(
        "--l2",
        type=float,
        default=0.0,
        help=f"L2 regularization strength in [0, {MAX_L2:g}] (default: 0.0).",
    )

    pca_parser = subparsers.add_parser(
        "pca",
        help="Compute deterministic power-iteration PCA on {'x':[numbers]} JSONL.",
    )
    pca_parser.add_argument(
        "input",
        help="Path to UTF-8 JSONL file with {'x':[numbers]}, or '-' for stdin.",
    )
    pca_parser.add_argument(
        "--components",
        type=int,
        default=2,
        help=f"Number of principal components (1..{MAX_PCA_COMPONENTS}, default: 2).",
    )
    pca_parser.add_argument(
        "--iters",
        type=int,
        default=100,
        help=f"Power-iteration steps per component (1..{MAX_PCA_ITERS}, default: 100).",
    )
    pca_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic integer seed for initial vectors (default: 42).",
    )
    pca_parser.add_argument(
        "--out",
        default=None,
        help="Optional path to write PCA JSON (refuses to overwrite). Defaults to stdout.",
    )
    pca_parser.add_argument(
        "--no-projected",
        action="store_true",
        help="Omit projected row coordinates from the output JSON.",
    )
    pca_parser.add_argument(
        "--pretty",
        action="store_true",
        help="Format PCA JSON with indentation.",
    )

    hpo_parser = subparsers.add_parser(
        "hpo-grid",
        help="Run deterministic grid search over linear or logistic regression.",
    )
    hpo_parser.add_argument(
        "input",
        help="Path to UTF-8 JSONL file with {'x':[numbers],'y':...}, or '-' for stdin.",
    )
    hpo_parser.add_argument(
        "--task",
        choices=("linear", "logreg"),
        default="linear",
        help="Model family to sweep: 'linear' or 'logreg' (default: linear).",
    )
    hpo_parser.add_argument(
        "--lrs",
        default="0.001,0.01,0.1",
        help="Comma-separated learning rates (default: 0.001,0.01,0.1).",
    )
    hpo_parser.add_argument(
        "--l2s",
        default="0,0.01,0.1",
        help="Comma-separated L2 strengths (default: 0,0.01,0.1).",
    )
    hpo_parser.add_argument(
        "--steps",
        type=int,
        default=50,
        help=f"Gradient descent steps per trial (1..{MAX_STEPS}, default: 50).",
    )
    hpo_parser.add_argument(
        "--val-split",
        type=float,
        default=0.2,
        help="Fraction of rows reserved for validation in [0, 1) (default: 0.2).",
    )
    hpo_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic integer seed for train/validation split (default: 42).",
    )
    hpo_parser.add_argument(
        "--out",
        default=None,
        help="Optional path to write JSONL trial rows (refuses to overwrite). Defaults to stdout.",
    )

    synth_parser = subparsers.add_parser(
        "synthetic-data",
        help="Generate reproducible synthetic JSONL datasets for offline experiments.",
    )
    synth_parser.add_argument(
        "--preset",
        choices=("linear", "classification", "clusters", "rag-cases"),
        required=True,
        help="Synthetic dataset preset to generate.",
    )
    synth_parser.add_argument(
        "--rows",
        type=int,
        default=100,
        help=f"Number of JSONL rows to emit (1..{MAX_SYNTH_ROWS}, default: 100).",
    )
    synth_parser.add_argument(
        "--features",
        type=int,
        default=4,
        help=f"Feature dimension for numeric presets (1..{MAX_SYNTH_FEATURES}, default: 4).",
    )
    synth_parser.add_argument(
        "--noise",
        type=float,
        default=0.1,
        help=f"Noise scale in [0, {MAX_SYNTH_NOISE:g}] (default: 0.1).",
    )
    synth_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic integer seed (default: 42).",
    )
    synth_parser.add_argument(
        "--out",
        default=None,
        help="Optional path to write JSONL rows (refuses to overwrite). Defaults to stdout.",
    )
    return parser


def _run_training_command(
    args: argparse.Namespace,
    *,
    task: str,
    target_field: str,
    out: TextIO,
) -> None:
    config = TrainConfig(
        task=task,
        steps=args.steps,
        lr=args.lr,
        val_split=args.val_split,
        seed=args.seed,
        log_every=args.log_every,
    )
    validate_train_config(config)

    weights_path: Optional[Path] = None
    metrics_path: Optional[Path] = None
    if args.weights_out is not None:
        weights_path = _validate_output_path(args.weights_out)
    if args.metrics_out is not None:
        metrics_path = _validate_output_path(args.metrics_out)
    if weights_path is not None and metrics_path is not None:
        if weights_path.resolve() == metrics_path.resolve():
            raise OfflineMLError(
                "--weights-out and --metrics-out must point to different files"
            )

    raw_bytes = read_bounded_bytes(args.input, max_bytes=MAX_INPUT_BYTES)
    dataset = parse_jsonl_dataset(raw_bytes, target_field=target_field)
    result = train_linear(dataset, config)

    metrics_text = format_metrics_jsonl(result.metrics)
    if weights_path is not None:
        weights_text = (
            json.dumps(weights_to_payload(result), indent=2, allow_nan=False) + "\n"
        )
        write_text_no_overwrite(weights_path, weights_text)

    if metrics_path is not None:
        write_text_no_overwrite(metrics_path, metrics_text)
    else:
        out.write(metrics_text)


def _run_logreg_command(args: argparse.Namespace, *, out: TextIO) -> None:
    config = TrainConfig(
        task="logreg",
        steps=args.steps,
        lr=args.lr,
        l2=args.l2,
        val_split=args.val_split,
        seed=args.seed,
        log_every=args.log_every,
    )
    validate_train_config(config)

    weights_path: Optional[Path] = None
    metrics_path: Optional[Path] = None
    if args.weights_out is not None:
        weights_path = _validate_output_path(args.weights_out)
    if args.metrics_out is not None:
        metrics_path = _validate_output_path(args.metrics_out)
    if weights_path is not None and metrics_path is not None:
        if weights_path.resolve() == metrics_path.resolve():
            raise OfflineMLError(
                "--weights-out and --metrics-out must point to different files"
            )

    raw_bytes = read_bounded_bytes(args.input, max_bytes=MAX_INPUT_BYTES)
    dataset = parse_jsonl_dataset(raw_bytes, target_field="y", binary_only=True)
    result = train_logreg(dataset, config)

    metrics_text = format_metrics_jsonl(result.metrics)
    if weights_path is not None:
        weights_text = (
            json.dumps(logreg_weights_to_payload(result), indent=2, allow_nan=False)
            + "\n"
        )
        write_text_no_overwrite(weights_path, weights_text)

    if metrics_path is not None:
        write_text_no_overwrite(metrics_path, metrics_text)
    else:
        out.write(metrics_text)


def _run_pca_command(args: argparse.Namespace, *, out: TextIO) -> None:
    out_path = _validate_output_path(args.out) if args.out is not None else None
    raw_bytes = read_bounded_bytes(args.input, max_bytes=MAX_INPUT_BYTES)
    matrix = parse_jsonl_features(raw_bytes)
    payload = compute_pca(
        matrix,
        components=args.components,
        iters=args.iters,
        seed=args.seed,
        include_projected=not args.no_projected,
    )
    if args.pretty:
        text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    else:
        text = json.dumps(payload, allow_nan=False, separators=(",", ":")) + "\n"
    if out_path is not None:
        write_text_no_overwrite(out_path, text)
    else:
        out.write(text)


def _run_hpo_grid_command(args: argparse.Namespace, *, out: TextIO) -> None:
    out_path = _validate_output_path(args.out) if args.out is not None else None
    lrs = parse_float_grid(args.lrs, name="--lrs", positive_only=True)
    l2s = parse_float_grid(args.l2s, name="--l2s", positive_only=False)
    raw_bytes = read_bounded_bytes(args.input, max_bytes=MAX_INPUT_BYTES)
    dataset = parse_jsonl_dataset(
        raw_bytes,
        target_field="y",
        binary_only=(args.task == "logreg"),
    )
    trials = run_hpo_grid(
        dataset,
        task=args.task,
        lrs=lrs,
        l2s=l2s,
        steps=args.steps,
        val_split=args.val_split,
        seed=args.seed,
    )
    text = format_metrics_jsonl(trials)
    if out_path is not None:
        write_text_no_overwrite(out_path, text)
    else:
        out.write(text)


def _run_synthetic_data_command(args: argparse.Namespace, *, out: TextIO) -> None:
    out_path = _validate_output_path(args.out) if args.out is not None else None
    rows = generate_synthetic_rows(
        preset=args.preset,
        rows=args.rows,
        features=args.features,
        noise=args.noise,
        seed=args.seed,
    )
    text = format_metrics_jsonl(rows)
    if out_path is not None:
        write_text_no_overwrite(out_path, text)
    else:
        out.write(text)


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    stdout: Optional[TextIO] = None,
    stderr: Optional[TextIO] = None,
) -> int:
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "train":
            _run_training_command(args, task="train", target_field="y", out=out)
        elif args.command == "distill":
            _run_training_command(
                args, task="distill", target_field="teacher", out=out
            )
        elif args.command == "logreg":
            _run_logreg_command(args, out=out)
        elif args.command == "pca":
            _run_pca_command(args, out=out)
        elif args.command == "hpo-grid":
            _run_hpo_grid_command(args, out=out)
        elif args.command == "synthetic-data":
            _run_synthetic_data_command(args, out=out)
        elif args.command == "diagnostics":
            report = collect_diagnostics()
            if args.pretty:
                text = json.dumps(report, indent=2, allow_nan=False) + "\n"
            else:
                text = json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n"
            out.write(text)
        else:
            raise OfflineMLError(f"unknown command: {args.command}")
    except OfflineMLError as exc:
        err.write(f"Error: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
