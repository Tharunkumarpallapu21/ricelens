"""Validation-only joint threshold calibration and locked independent test scoring.

Supports four explicit decision states:
  1. Known rice variety (CLASSES)
  2. Unknown or unsupported rice variety ("unknown")
  3. Non-rice object ("non_rice")
  4. Low-confidence or unusable image ("low_confidence")
"""

from __future__ import annotations

import numpy as np

LOW_CONFIDENCE = "low_confidence"
OUTCOME_CATEGORIES = ("known_rice", "unknown_rice", "non_rice", "low_confidence")


def _validate_probs(probs) -> np.ndarray:
    arr = np.asarray(probs, dtype=np.float64)
    if (
        arr.ndim != 1
        or len(arr) == 0
        or not np.isfinite(arr).all()
        or (arr < 0).any()
        or (arr > 1).any()
        or abs(arr.sum() - 1.0) > 0.01
    ):
        raise ValueError("Invalid classifier probabilities")
    return arr


def predict_record(
    area: float,
    probs,
    area_threshold: float,
    confidence_threshold: float,
    *,
    usable: bool = True,
    quality_score: float | None = None,
    min_quality: float | None = None,
    margin_threshold: float | None = None,
) -> str:
    """Classify a single record into known class, 'unknown', 'non_rice', or 'low_confidence'.

    Fail-closed behavior:
      - Invalid area or malformed probability vector raises ValueError.
      - Unusable image / failed quality gate returns 'low_confidence' (unless area < area_threshold
        and probs is None on an otherwise usable frame? No: unusable images always yield
        'low_confidence' so blurry/dark frames are not mislabeled as empty 'non_rice').
      - Area below area_threshold returns 'non_rice'.
      - Missing classifier output when rice foreground passed area gate returns 'low_confidence'.
      - Top probability below confidence_threshold returns 'unknown'.
      - Narrow top1-top2 margin (when margin_threshold is configured) returns 'low_confidence'.
    """
    if not np.isfinite(area) or not 0.0 <= area <= 1.0:
        raise ValueError("Invalid predicted mask area")
    if not usable or (
        min_quality is not None
        and quality_score is not None
        and (not np.isfinite(quality_score) or quality_score < min_quality)
    ):
        return LOW_CONFIDENCE
    if area < area_threshold:
        return "non_rice"
    if probs is None:
        return LOW_CONFIDENCE
    arr = _validate_probs(probs)
    from dataset import CLASSES

    if len(arr) != len(CLASSES):
        raise ValueError("Invalid classifier class count")
    if float(arr.max()) < confidence_threshold:
        return "unknown"
    if margin_threshold is not None and len(arr) >= 2:
        top2 = np.sort(arr)[-2:]
        if float(top2[1] - top2[0]) < margin_threshold:
            return LOW_CONFIDENCE
    return CLASSES[int(arr.argmax())]


def outcome_category(label: str) -> str:
    """Map a fine-grained prediction label to one of the four canonical decision states."""
    from dataset import CLASSES

    if label in CLASSES:
        return "known_rice"
    if label == "unknown":
        return "unknown_rice"
    if label == "non_rice":
        return "non_rice"
    if label == LOW_CONFIDENCE:
        return "low_confidence"
    raise ValueError(f"Unknown outcome label: {label}")


def report(
    records: list[dict],
    area_threshold: float,
    confidence_threshold: float,
    *,
    margin_threshold: float | None = None,
    min_quality: float | None = None,
) -> dict:
    from dataset import CLASSES
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    labels = [*CLASSES, "unknown", "non_rice", LOW_CONFIDENCE]
    true = [r["label"] for r in records]
    pred = [
        predict_record(
            r["area"],
            r["probs"],
            area_threshold,
            confidence_threshold,
            usable=bool(r.get("usable", True)),
            quality_score=r.get("quality_score"),
            min_quality=min_quality,
            margin_threshold=margin_threshold,
        )
        for r in records
    ]

    def ratio(n: int, d: int) -> dict:
        return {"numerator": int(n), "denominator": int(d), "rate": float(n / d) if d else None}

    known = [i for i, t in enumerate(true) if t in CLASSES]
    unknown = [i for i, t in enumerate(true) if t == "unknown"]
    non = [i for i, t in enumerate(true) if t == "non_rice"]
    rice = [i for i, t in enumerate(true) if t != "non_rice"]
    accepted = [i for i in known if pred[i] in CLASSES]

    detector_far = sum(records[i]["area"] >= area_threshold for i in non)
    detector_frr = sum(records[i]["area"] < area_threshold for i in rice)
    unknown_as_known = sum(pred[i] in CLASSES for i in unknown)
    unknown_as_unknown = sum(pred[i] == "unknown" for i in unknown)
    unknown_as_non_rice = sum(pred[i] == "non_rice" for i in unknown)
    unknown_as_low_conf = sum(pred[i] == LOW_CONFIDENCE for i in unknown)
    low_conf_total = sum(p == LOW_CONFIDENCE for p in pred)

    precision, recall, f1, support = precision_recall_fscore_support(
        true, pred, labels=labels, zero_division=0
    )
    return {
        "n": len(true),
        "thresholds": {
            "area": float(area_threshold),
            "confidence": float(confidence_threshold),
            "margin": float(margin_threshold) if margin_threshold is not None else None,
            "min_quality": float(min_quality) if min_quality is not None else None,
        },
        "detector_false_acceptance": ratio(detector_far, len(non)),
        "detector_false_rejection": ratio(detector_frr, len(rice)),
        "unknown_false_identification": ratio(unknown_as_known, len(unknown)),
        "unknown_correct_rejection": ratio(unknown_as_unknown, len(unknown)),
        "unknown_rejected_as_non_rice": ratio(unknown_as_non_rice, len(unknown)),
        "unknown_low_confidence": ratio(unknown_as_low_conf, len(unknown)),
        "known_end_to_end_accuracy": ratio(sum(pred[i] == true[i] for i in known), len(known)),
        "known_coverage": ratio(len(accepted), len(known)),
        "known_selective_accuracy": ratio(sum(pred[i] == true[i] for i in accepted), len(accepted)),
        "non_rice_false_identification": ratio(sum(pred[i] in CLASSES for i in non), len(non)),
        "low_confidence_rate": ratio(low_conf_total, len(true)),
        "per_class": {
            k: {
                "precision": float(p),
                "recall": float(r),
                "f1": float(f),
                "support": int(s),
            }
            for k, p, r, f, s in zip(labels, precision, recall, f1, support)
        },
        "confusion_labels": labels,
        "confusion_matrix": confusion_matrix(true, pred, labels=labels).tolist(),
    }


def evaluate_constraints(
    records: list[dict],
    area_threshold: float,
    confidence_threshold: float,
    *,
    max_far: float = 0.05,
    max_frr: float = 0.10,
    max_unknown_accept: float = 0.10,
    min_unknown_reject: float = 0.50,
    min_known_accuracy: float = 0.50,
    min_coverage: float = 0.50,
    margin_threshold: float | None = None,
) -> dict:
    """Compute all six joint calibration metrics and check constraint satisfaction."""
    from dataset import CLASSES

    non = [i for i, r in enumerate(records) if r["label"] == "non_rice"]
    unknown = [i for i, r in enumerate(records) if r["label"] == "unknown"]
    known = [i for i, r in enumerate(records) if r["label"] in CLASSES]
    rice = [i for i, r in enumerate(records) if r["label"] != "non_rice"]
    if not non or not unknown or not known or not rice:
        raise ValueError("Calibration requires known, unknown and non-rice images")

    preds = [
        predict_record(
            r["area"],
            r["probs"],
            float(area_threshold),
            float(confidence_threshold),
            usable=bool(r.get("usable", True)),
            quality_score=r.get("quality_score"),
            margin_threshold=margin_threshold,
        )
        for r in records
    ]
    far = sum(records[i]["area"] >= area_threshold for i in non) / len(non)
    frr = sum(records[i]["area"] < area_threshold for i in rice) / len(rice)
    ua = sum(preds[i] in CLASSES for i in unknown) / len(unknown)
    ur = sum(preds[i] == "unknown" for i in unknown) / len(unknown)
    unknown_as_non_rice = sum(preds[i] == "non_rice" for i in unknown) / len(unknown)
    known_acc = sum(preds[i] == records[i]["label"] for i in known) / len(known)
    coverage = sum(preds[i] in CLASSES for i in known) / len(known)

    failed = []
    if far > max_far:
        failed.append(f"FAR={far:.3f}>{max_far:.3f}")
    if frr > max_frr:
        failed.append(f"FRR={frr:.3f}>{max_frr:.3f}")
    if ua > max_unknown_accept:
        failed.append(f"unknown_false_id={ua:.3f}>{max_unknown_accept:.3f}")
    if ur < min_unknown_reject:
        failed.append(f"unknown_correct_rej={ur:.3f}<{min_unknown_reject:.3f}")
    if known_acc < min_known_accuracy:
        failed.append(f"known_acc={known_acc:.3f}<{min_known_accuracy:.3f}")
    if coverage < min_coverage:
        failed.append(f"coverage={coverage:.3f}<{min_coverage:.3f}")

    return {
        "area": float(area_threshold),
        "confidence": float(confidence_threshold),
        "far": float(far),
        "frr": float(frr),
        "unknown_false_id": float(ua),
        "unknown_correct_rej": float(ur),
        "unknown_as_non_rice": float(unknown_as_non_rice),
        "known_acc": float(known_acc),
        "coverage": float(coverage),
        "satisfied": len(failed) == 0,
        "failed_constraints": failed,
    }


def calibrate(
    records: list[dict],
    max_far: float = 0.05,
    max_unknown_accept: float = 0.10,
    max_frr: float = 0.10,
    min_unknown_reject: float = 0.50,
    min_known_accuracy: float = 0.50,
    min_coverage: float = 0.50,
    margin_threshold: float | None = None,
) -> tuple[float, float]:
    """Select validation-only (area_threshold, confidence_threshold) jointly satisfying all gates.

    Raises RuntimeError with diagnostic details of the closest operating point if no threshold
    pair satisfies all six constraints simultaneously (fail closed; never pick silently).
    """
    best = None
    closest = None
    for area in np.linspace(0.005, 0.25, 26):
        for conf in np.linspace(0.50, 0.99, 25):
            ev = evaluate_constraints(
                records,
                float(area),
                float(conf),
                max_far=max_far,
                max_frr=max_frr,
                max_unknown_accept=max_unknown_accept,
                min_unknown_reject=min_unknown_reject,
                min_known_accuracy=min_known_accuracy,
                min_coverage=min_coverage,
                margin_threshold=margin_threshold,
            )
            if ev["satisfied"]:
                key = (
                    ev["known_acc"],
                    ev["unknown_correct_rej"],
                    ev["coverage"],
                    -ev["far"],
                    -ev["frr"],
                    -ev["unknown_false_id"],
                )
                if best is None or key > best[0]:
                    best = (key, float(area), float(conf))
            else:
                penalty = (
                    max(0.0, ev["far"] - max_far)
                    + max(0.0, ev["frr"] - max_frr)
                    + max(0.0, ev["unknown_false_id"] - max_unknown_accept)
                    + max(0.0, min_unknown_reject - ev["unknown_correct_rej"])
                    + max(0.0, min_known_accuracy - ev["known_acc"])
                    + max(0.0, min_coverage - ev["coverage"])
                )
                if closest is None or penalty < closest[0]:
                    closest = (penalty, ev)

    if best is None:
        detail = closest[1] if closest is not None else {}
        raise RuntimeError(
            "No validation operating point met the joint constraints "
            f"(failed={detail.get('failed_constraints')}, "
            f"FAR={detail.get('far', float('nan')):.3f}, "
            f"FRR={detail.get('frr', float('nan')):.3f}, "
            f"unknown_rej={detail.get('unknown_correct_rej', float('nan')):.3f}, "
            f"unknown_as_non_rice={detail.get('unknown_as_non_rice', float('nan')):.3f}, "
            f"known_acc={detail.get('known_acc', float('nan')):.3f}, "
            f"coverage={detail.get('coverage', float('nan')):.3f}). Do not deploy."
        )
    return best[1], best[2]
