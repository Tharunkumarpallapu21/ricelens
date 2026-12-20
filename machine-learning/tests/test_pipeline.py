"""Unit & integrity checks for GrainVision Studio ML artifacts."""

from __future__ import annotations

import json
import math
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "machine-learning" / "artifacts"
PUBLIC_MODELS_DIR = PROJECT_ROOT / "public" / "models"
PUBLIC_RESEARCH_DIR = PROJECT_ROOT / "public" / "research"


def test_manifest_zero_leakage():
    manifest_path = ARTIFACTS_DIR / "dataset_manifest.json"
    assert manifest_path.exists(), "dataset_manifest.json missing"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["classes"] == ["Arborio", "Basmati", "Ipsala", "Jasmine", "Karacadag"]
    split_shas = {"train": set(), "val": set(), "test": set()}
    for rec in manifest["records"]:
        split_shas[rec["split"]].add(rec["sha256"])

    assert split_shas["train"].isdisjoint(split_shas["val"])
    assert split_shas["train"].isdisjoint(split_shas["test"])
    assert split_shas["val"].isdisjoint(split_shas["test"])


def test_exported_tfjs_model_integrity():
    model_json_path = PUBLIC_MODELS_DIR / "model.json"
    meta_path = PUBLIC_MODELS_DIR / "metadata.json"
    shard_path = PUBLIC_MODELS_DIR / "group1-shard1of1.bin"
    assert model_json_path.exists()
    assert meta_path.exists()
    assert shard_path.exists()

    model_json = json.loads(model_json_path.read_text(encoding="utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    assert model_json["format"] == "layers-model"
    weights = model_json["weightsManifest"][0]["weights"]
    expected_bytes = 0
    for w in weights:
        count = 1
        for dim in w["shape"]:
            count *= dim
        expected_bytes += count * 4  # float32

    assert shard_path.stat().st_size == expected_bytes
    assert meta["classes"] == ["Arborio", "Basmati", "Ipsala", "Jasmine", "Karacadag"]
    assert meta["lastConvLayerName"] == "last_conv"


def test_evaluation_metrics_consistency():
    eval_path = PUBLIC_RESEARCH_DIR / "evaluation.json"
    assert eval_path.exists()
    ev = json.loads(eval_path.read_text(encoding="utf-8"))

    cm = ev["metrics"]["confusionMatrix"]
    assert len(cm) == 5 and all(len(row) == 5 for row in cm)
    total = sum(sum(row) for row in cm)
    diag = sum(cm[i][i] for i in range(5))
    assert total == ev["metrics"]["testSampleCount"]
    assert math.isclose(diag / total, ev["metrics"]["accuracy"], abs_tol=1e-4)

    for b in ev["baselines"]:
        assert 0.0 <= b["accuracy"] <= 1.0
        assert b["testSamples"] == total
