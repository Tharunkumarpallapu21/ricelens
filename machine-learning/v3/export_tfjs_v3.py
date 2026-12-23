"""Export RiceLens v3 Keras Functional models (segmenter U-Net / custom CNN) to TF.js LayersModel.

Converts Keras 3 Functional models composed of InputLayer, Conv2D, MaxPooling2D,
UpSampling2D, Concatenate, GlobalAveragePooling2D, Dropout, and Dense into standard
TensorFlow.js 4.x LayersModel format (`model.json` + float32 binary shard) without
requiring legacy `tensorflowjs` Python dependencies.

For models containing ImageNet MobileNetV3Small subgraphs, use an isolated
`tensorflowjs_converter` environment (see README.md).

Safety: Candidate exports must NEVER be written into `public/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf


def _clean_config(layer: tf.keras.layers.Layer) -> dict[str, Any]:
    cfg = layer.get_config()
    cls = layer.__class__.__name__

    if cls == "InputLayer":
        shape = layer.batch_shape
        return {
            "batch_input_shape": [None if d is None else int(d) for d in shape],
            "dtype": "float32",
            "sparse": False,
            "ragged": False,
            "name": cfg["name"],
        }

    if cls == "Conv2D":
        return {
            "name": cfg["name"],
            "trainable": bool(cfg.get("trainable", True)),
            "dtype": "float32",
            "filters": int(cfg["filters"]),
            "kernel_size": [int(v) for v in cfg["kernel_size"]],
            "strides": [int(v) for v in cfg["strides"]],
            "padding": cfg["padding"],
            "data_format": "channels_last",
            "dilation_rate": [int(v) for v in cfg.get("dilation_rate", [1, 1])],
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

    if cls == "MaxPooling2D":
        return {
            "name": cfg["name"],
            "trainable": bool(cfg.get("trainable", True)),
            "dtype": "float32",
            "pool_size": [int(v) for v in cfg["pool_size"]],
            "padding": cfg["padding"],
            "strides": [int(v) for v in cfg["strides"]],
            "data_format": "channels_last",
        }

    if cls == "UpSampling2D":
        return {
            "name": cfg["name"],
            "trainable": bool(cfg.get("trainable", True)),
            "dtype": "float32",
            "size": [int(v) for v in cfg["size"]],
            "data_format": "channels_last",
            "interpolation": cfg.get("interpolation", "nearest"),
        }

    if cls == "Concatenate":
        return {
            "name": cfg["name"],
            "trainable": bool(cfg.get("trainable", True)),
            "dtype": "float32",
            "axis": int(cfg.get("axis", -1)),
        }

    if cls == "GlobalAveragePooling2D":
        return {
            "name": cfg["name"],
            "trainable": bool(cfg.get("trainable", True)),
            "dtype": "float32",
            "data_format": "channels_last",
            "keepdims": bool(cfg.get("keepdims", False)),
        }

    if cls == "Dropout":
        return {
            "name": cfg["name"],
            "trainable": bool(cfg.get("trainable", True)),
            "dtype": "float32",
            "rate": float(cfg["rate"]),
            "noise_shape": None,
            "seed": None,
        }

    if cls == "Dense":
        return {
            "name": cfg["name"],
            "trainable": bool(cfg.get("trainable", True)),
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

    raise ValueError(
        f"Unsupported layer class '{cls}' for direct LayersModel export. "
        "For MobileNetV3Small / submodel graphs, use tensorflowjs_converter in an isolated environment."
    )


def _keras2_inbound_nodes(layer: tf.keras.layers.Layer) -> list[Any]:
    """Convert Keras 3 inbound_nodes graph wiring into Keras 2 / TF.js 4.x format."""
    if layer.__class__.__name__ == "InputLayer":
        return []
    out_nodes: list[Any] = []
    for node in getattr(layer, "_inbound_nodes", []):
        node_inputs = []
        raw_args = node.arguments.args if hasattr(node, "arguments") else ()
        # Flatten single list arg (e.g., Concatenate([a, b]))
        tensors: list[Any] = []
        for arg in raw_args:
            if isinstance(arg, (list, tuple)):
                tensors.extend(arg)
            else:
                tensors.append(arg)
        for tensor in tensors:
            hist = getattr(tensor, "_keras_history", None)
            if hist is None:
                raise ValueError(f"Missing _keras_history on input to layer {layer.name}")
            src_layer = hist.operation
            node_idx = int(hist.node_index)
            tensor_idx = int(hist.tensor_index)
            node_inputs.append([src_layer.name, node_idx, tensor_idx, {}])
        if len(node_inputs) == 1 and layer.__class__.__name__ != "Concatenate":
            out_nodes.append(node_inputs)
        else:
            # Concatenate expects a single nested list of input refs
            out_nodes.append(node_inputs)
    return out_nodes


def _keras2_io_refs(tensors: list[Any]) -> list[list[Any]]:
    refs = []
    for t in tensors:
        h = t._keras_history
        refs.append([h.operation.name, int(h.node_index), int(h.tensor_index)])
    return refs


def export_functional_to_tfjs(keras_path: Path, out_dir: Path) -> dict[str, Any]:
    out_dir = out_dir.resolve()
    if "public" in out_dir.parts:
        raise ValueError("Candidate TF.js exports must never be written into public/.")
    model = tf.keras.models.load_model(keras_path, compile=False)
    out_dir.mkdir(parents=True, exist_ok=True)

    tfjs_layers: list[dict[str, Any]] = []
    weight_specs: list[dict[str, Any]] = []
    weight_arrays: list[np.ndarray] = []

    for layer in model.layers:
        cls = layer.__class__.__name__
        cfg = _clean_config(layer)
        tfjs_layers.append(
            {
                "name": layer.name,
                "class_name": cls,
                "config": cfg,
                "inbound_nodes": _keras2_inbound_nodes(layer),
            }
        )
        for w in layer.weights:
            arr = np.asarray(w.numpy(), dtype=np.float32)
            raw_name = w.name.split(":0")[0]
            w_name = raw_name if raw_name.startswith(layer.name + "/") else f"{layer.name}/{raw_name.split('/')[-1]}"
            weight_specs.append({"name": w_name, "shape": list(arr.shape), "dtype": "float32"})
            weight_arrays.append(np.ascontiguousarray(arr, dtype="<f4"))

    shard_name = "group1-shard1of1.bin"
    raw_bytes = b"".join(a.tobytes() for a in weight_arrays)
    (out_dir / shard_name).write_bytes(raw_bytes)
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()

    model_json = {
        "format": "layers-model",
        "generatedBy": f"ricelens-v3-exporter (keras {tf.keras.__version__})",
        "convertedBy": "machine-learning/v3/export_tfjs_v3.py",
        "modelTopology": {
            "keras_version": "2.15.0",
            "backend": "tensorflow",
            "model_config": {
                "class_name": "Functional",
                "config": {
                    "name": model.name,
                    "layers": tfjs_layers,
                    "input_layers": _keras2_io_refs(list(model.inputs)),
                    "output_layers": _keras2_io_refs(list(model.outputs)),
                },
            },
        },
        "weightsManifest": [{"paths": [shard_name], "weights": weight_specs}],
    }
    (out_dir / "model.json").write_text(json.dumps(model_json), encoding="utf-8")

    # Emit deterministic parity fixture (zeros, ramp, random seeded)
    rng = np.random.default_rng(42)
    shape = tuple(int(d) for d in model.input_shape[1:])
    batch = np.stack(
        [
            np.zeros(shape, dtype=np.float32),
            np.full(shape, 0.5, dtype=np.float32),
            rng.random(shape, dtype=np.float32),
        ]
    )
    preds = model(batch, training=False).numpy().astype(np.float32)
    fixture = {
        "input_shape": list(batch.shape),
        "output_shape": list(preds.shape),
        "input_b64": None,
        "output_summary": {
            "min": float(preds.min()),
            "max": float(preds.max()),
            "mean": float(preds.mean()),
        },
    }
    np.save(out_dir / "parity_input.npy", batch)
    np.save(out_dir / "parity_expected.npy", preds)
    # Also write raw float32 binaries for zero-dep Node.js reading
    (out_dir / "parity_input.f32").write_bytes(np.ascontiguousarray(batch, dtype="<f4").tobytes())
    (out_dir / "parity_expected.f32").write_bytes(np.ascontiguousarray(preds, dtype="<f4").tobytes())
    (out_dir / "parity_meta.json").write_text(json.dumps(fixture, indent=2), encoding="utf-8")

    summary = {
        "model_name": model.name,
        "source_keras": str(keras_path),
        "output_dir": str(out_dir),
        "shard_bytes": len(raw_bytes),
        "shard_sha256": sha256_hex,
        "layers": len(tfjs_layers),
        "weights_tensors": len(weight_specs),
        "input_shape": list(batch.shape),
        "output_shape": list(preds.shape),
        "approved": False,
    }
    (out_dir / "export_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--keras", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(export_functional_to_tfjs(args.keras, args.out), indent=2))


if __name__ == "__main__":
    main()
