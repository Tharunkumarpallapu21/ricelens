"""
GrainVision Studio — Keras 3 to TensorFlow.js LayersModel Exporter.

Converts the trained sequential/functional CNN (Conv2D, MaxPooling2D,
GlobalAveragePooling2D, Dropout, Dense) directly to standard TensorFlow.js
LayersModel format (model.json + binary float32 shard) without legacy
tensorflowjs Python dependency conflicts on Python 3.12 / TF 2.22.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import tensorflow as tf


def _clean_layer_config(layer: tf.keras.layers.Layer, is_first: bool) -> Dict[str, Any]:
    cfg = layer.get_config()
    cls_name = layer.__class__.__name__

    # Remove Keras 3-specific fields that TF.js 4.x does not expect
    cfg.pop("dtype", None)
    cfg.pop("build_config", None)
    cfg.pop("module", None)
    cfg.pop("registered_name", None)
    cfg.pop("lora_rank", None)
    cfg.pop("quantization_config", None)
    cfg.pop("data_format", None)

    if cls_name == "Conv2D":
        out: Dict[str, Any] = {
            "name": cfg["name"],
            "trainable": cfg.get("trainable", True),
            "dtype": "float32",
            "filters": int(cfg["filters"]),
            "kernel_size": list(cfg["kernel_size"]),
            "strides": list(cfg["strides"]),
            "padding": cfg["padding"],
            "data_format": "channels_last",
            "dilation_rate": list(cfg.get("dilation_rate", [1, 1])),
            "groups": int(cfg.get("groups", 1)),
            "activation": cfg["activation"] if isinstance(cfg["activation"], str) else "linear",
            "use_bias": bool(cfg.get("use_bias", True)),
            "kernel_initializer": {"class_name": "GlorotUniform", "config": {"seed": None}},
            "bias_initializer": {"class_name": "Zeros", "config": {}},
            "kernel_regularizer": None,
            "bias_regularizer": None,
            "activity_regularizer": None,
            "kernel_constraint": None,
            "bias_constraint": None,
        }
        if is_first:
            in_shape = layer.batch_shape if hasattr(layer, "batch_shape") else layer.input.shape
            out["batch_input_shape"] = [None, int(in_shape[1]), int(in_shape[2]), int(in_shape[3])]
        return out

    if cls_name == "MaxPooling2D":
        return {
            "name": cfg["name"],
            "trainable": cfg.get("trainable", True),
            "dtype": "float32",
            "pool_size": list(cfg["pool_size"]),
            "padding": cfg["padding"],
            "strides": list(cfg["strides"]),
            "data_format": "channels_last",
        }

    if cls_name == "GlobalAveragePooling2D":
        return {
            "name": cfg["name"],
            "trainable": cfg.get("trainable", True),
            "dtype": "float32",
            "data_format": "channels_last",
            "keepdims": bool(cfg.get("keepdims", False)),
        }

    if cls_name == "Dropout":
        return {
            "name": cfg["name"],
            "trainable": cfg.get("trainable", True),
            "dtype": "float32",
            "rate": float(cfg["rate"]),
            "noise_shape": None,
            "seed": None,
        }

    if cls_name == "Dense":
        return {
            "name": cfg["name"],
            "trainable": cfg.get("trainable", True),
            "dtype": "float32",
            "units": int(cfg["units"]),
            "activation": cfg["activation"] if isinstance(cfg["activation"], str) else "linear",
            "use_bias": bool(cfg.get("use_bias", True)),
            "kernel_initializer": {"class_name": "GlorotUniform", "config": {"seed": None}},
            "bias_initializer": {"class_name": "Zeros", "config": {}},
            "kernel_regularizer": None,
            "bias_regularizer": None,
            "activity_regularizer": None,
            "kernel_constraint": None,
            "bias_constraint": None,
        }

    raise ValueError(f"Unsupported layer class for direct TF.js export: {cls_name}")


def export_keras_to_tfjs(keras_model_path: Path, output_dir: Path) -> str:
    """Export Keras model to TF.js LayersModel and return weights shard SHA-256."""
    model = tf.keras.models.load_model(keras_model_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Filter out explicit InputLayer; declare batch_input_shape cleanly on first functional layer
    layers = [ly for ly in model.layers if ly.__class__.__name__ != "InputLayer"]
    in_shape = model.input_shape  # (None, H, W, C)

    input_layer_name = "grain_input"
    tfjs_layers: List[Dict[str, Any]] = [
        {
            "class_name": "InputLayer",
            "config": {
                "batch_input_shape": [None, int(in_shape[1]), int(in_shape[2]), int(in_shape[3])],
                "dtype": "float32",
                "sparse": False,
                "ragged": False,
                "name": input_layer_name,
            },
        }
    ]

    weight_specs: List[Dict[str, Any]] = []
    weight_arrays: List[np.ndarray] = []

    for idx, layer in enumerate(layers):
        cls_name = layer.__class__.__name__
        cfg = _clean_layer_config(layer, is_first=(idx == 0))
        cfg.pop("batch_input_shape", None)
        tfjs_layers.append({"class_name": cls_name, "config": cfg})

        for w in layer.weights:
            arr = np.asarray(w.numpy(), dtype=np.float32)
            # Ensure standard TF.js weight name format: "<layer_name>/<weight_name>"
            w_name = w.name.split(":0")[0]
            if not w_name.startswith(layer.name + "/"):
                base = w_name.split("/")[-1]
                w_name = f"{layer.name}/{base}"
            weight_specs.append({
                "name": w_name,
                "shape": list(arr.shape),
                "dtype": "float32",
            })
            weight_arrays.append(np.ascontiguousarray(arr, dtype="<f4"))

    # Concatenate weights into a single compact shard file
    shard_name = "group1-shard1of1.bin"
    shard_path = output_dir / shard_name
    raw_bytes = b"".join(a.tobytes() for a in weight_arrays)
    shard_path.write_bytes(raw_bytes)
    weights_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    model_json = {
        "format": "layers-model",
        "generatedBy": f"grainvision-exporter (keras {tf.keras.__version__})",
        "convertedBy": "grainvision-studio/machine-learning/conversion/export_tfjs.py",
        "modelTopology": {
            "keras_version": "2.15.0",
            "backend": "tensorflow",
            "model_config": {
                "class_name": "Sequential",
                "config": {
                    "name": model.name,
                    "layers": tfjs_layers,
                },
            },
        },
        "weightsManifest": [
            {
                "paths": [shard_name],
                "weights": weight_specs,
            }
        ],
    }

    model_json_path = output_dir / "model.json"
    model_json_path.write_text(json.dumps(model_json), encoding="utf-8")

    print(
        f"Exported TF.js LayersModel -> {model_json_path} "
        f"| shard={len(raw_bytes) / (1024 * 1024):.2f} MB | sha256={weights_sha256[:16]}..."
    )
    return weights_sha256


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    export_keras_to_tfjs(
        project_root / "machine-learning" / "artifacts" / "cnn_best.keras",
        project_root / "public" / "models",
    )
