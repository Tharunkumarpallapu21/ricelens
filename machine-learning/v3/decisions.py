"""Validation-only threshold selection and locked independent test scoring."""
import numpy as np

def predict_record(area, probs, area_threshold, confidence_threshold):
    if not np.isfinite(area) or not 0 <= area <= 1:
        raise ValueError("Invalid predicted mask area")
    if area < area_threshold or probs is None:
        return "non_rice"
    probs = np.asarray(probs)
    if probs.ndim != 1 or not len(probs) or not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any() or abs(probs.sum()-1) > 0.01:
        raise ValueError("Invalid classifier probabilities")
    if probs.max() < confidence_threshold:
        return "unknown"
    from dataset import CLASSES
    if len(probs) != len(CLASSES):
        raise ValueError("Invalid classifier class count")
    return CLASSES[int(probs.argmax())]

def report(records, area_threshold, confidence_threshold):
    from dataset import CLASSES
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
    labels = [*CLASSES, "unknown", "non_rice"]
    true = [r["label"] for r in records]
    pred = [predict_record(r["area"], r["probs"], area_threshold, confidence_threshold) for r in records]
    def ratio(n, d):
        return {"numerator": int(n), "denominator": int(d), "rate": float(n/d) if d else None}
    known = [i for i,t in enumerate(true) if t in CLASSES]
    unknown = [i for i,t in enumerate(true) if t == "unknown"]
    non = [i for i,t in enumerate(true) if t == "non_rice"]
    rice = [i for i,t in enumerate(true) if t != "non_rice"]
    accepted = [i for i in known if pred[i] in CLASSES]
    detector_far = sum(records[i]["area"] >= area_threshold for i in non)
    detector_frr = sum(records[i]["area"] < area_threshold for i in rice)
    precision, recall, f1, support = precision_recall_fscore_support(true,pred,labels=labels,zero_division=0)
    return {
        "n": len(true), "thresholds": {"area": area_threshold, "confidence": confidence_threshold},
        "detector_false_acceptance": ratio(detector_far,len(non)),
        "detector_false_rejection": ratio(detector_frr,len(rice)),
        "unknown_false_identification": ratio(sum(pred[i] in CLASSES for i in unknown),len(unknown)),
        "unknown_correct_rejection": ratio(sum(pred[i]=="unknown" for i in unknown),len(unknown)),
        "known_end_to_end_accuracy": ratio(sum(pred[i]==true[i] for i in known),len(known)),
        "known_coverage": ratio(len(accepted),len(known)),
        "known_selective_accuracy": ratio(sum(pred[i]==true[i] for i in accepted),len(accepted)),
        "non_rice_false_identification": ratio(sum(pred[i] in CLASSES for i in non),len(non)),
        "per_class": {k: {"precision":float(p),"recall":float(r),"f1":float(f),"support":int(s)} for k,p,r,f,s in zip(labels,precision,recall,f1,support)},
        "confusion_labels": labels,
        "confusion_matrix": confusion_matrix(true,pred,labels=labels).tolist()
    }

def calibrate(records, max_far=0.05, max_unknown_accept=0.10):
    # These are proposed validation targets, not guaranteed field performance.
    best = None
    from dataset import CLASSES
    for area in np.linspace(.005,.15,16):
        for conf in np.linspace(.50,.99,25):
            preds = [predict_record(r["area"], r["probs"], float(area), float(conf)) for r in records]
            non = [i for i,r in enumerate(records) if r["label"] == "non_rice"]
            unknown = [i for i,r in enumerate(records) if r["label"] == "unknown"]
            known = [i for i,r in enumerate(records) if r["label"] in CLASSES]
            if not non or not unknown or not known:
                raise ValueError("Calibration requires known, unknown and non-rice images")
            far = sum(records[i]["area"] >= area for i in non)/len(non)
            ua = sum(preds[i] in CLASSES for i in unknown)/len(unknown)
            correct = sum(preds[i] == records[i]["label"] for i in known)/len(known)
            if far <= max_far and ua <= max_unknown_accept and correct > 0:
                key = (correct, -far, -ua)
                if best is None or key > best[0]:
                    best = (key, float(area), float(conf))
    if best is None:
        raise RuntimeError("No validation operating point met the proposed constraints. Do not deploy.")
    return best[1:]
