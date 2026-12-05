"""COCO-style face detection metrics: IoU, precision, recall, F1, AP and mAP.

Ground truth comes from data/widerface/<split>/labels.txt, where every val/test face has
a WIDER difficulty level (see tools/reorganize_widerface.py):
    0 = Easy, 1 = Medium, 2 = Hard, 3 = in no setting.
The settings are nested, so scoring a setting grades the faces with level <= its number
and ignores the rest. Example: Medium grades levels 0 and 1. An ignored face is neither
a reward nor a penalty: missing it costs no recall, and a box on it is not a false positive.
Hard grades every face except level 3, so it doubles as the overall score.

Terms:
    IoU: overlap of two boxes, intersection area / union area. A detection finds a face
        when IoU >= a threshold, for example 0.5.
    Precision: share of kept detections that found a face.
    Recall: share of graded faces that were found.
    AP: average precision over 101 recall levels (0.00, 0.01, ..., 1.00), as COCO does.
    mAP: AP averaged over IoU thresholds 0.50, 0.55, ..., 0.95. With one class (face),
        this is COCO's main "AP@[.5:.95]" number.

Box format: xyxy (x1, y1, x2, y2) in pixels everywhere in this module.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from face_detection.processing.annotations import parse_label_file

SETTINGS = {"easy": 0, "medium": 1, "hard": 2}  # setting -> highest level it grades
IOU_THRESHOLDS = np.round(np.arange(0.5, 0.96, 0.05), 2)  # 0.50, 0.55, ..., 0.95


# ----------------------------------------------------------------------------- loading
def load_labels(label_file: str | Path):
    """Loads ground truth from a labels.txt file.

    Args:
        label_file: For example data/widerface/test/labels.txt.

    Returns:
        A dict: image stem -> (boxes, levels). boxes has shape (M, 4) xyxy; levels has
        shape (M,). Example key: "0_Parade_marchingband_1_465".
    """
    samples = parse_label_file(label_file, drop_degenerate=False)  # keep every face for counting
    return {Path(s.path).stem: (s.boxes.astype(np.float64), s.levels) for s in samples}


def load_preds(pred_dir: str | Path):
    """Loads prediction files written by metrics.ap.write_predictions.

    Each file is <image stem>.txt: the image name, the box count, then one
    "x y w h score" line per box.

    Args:
        pred_dir: Folder with one .txt per image.

    Returns:
        A dict: image stem -> array (N, 5) of x1, y1, x2, y2, score, highest score first.
    """
    preds = {}
    for f in Path(pred_dir).glob("*.txt"):
        lines = f.read_text().strip().split("\n")[2:]  # skip name and count lines
        arr = np.array([[float(v) for v in ln.split()[:5]] for ln in lines if ln.strip()]).reshape(-1, 5)
        arr[:, 2:4] += arr[:, 0:2]  # xywh -> xyxy
        preds[f.stem] = arr[np.argsort(-arr[:, 4], kind="stable")]
    return preds


# ----------------------------------------------------------------------------- matching
def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Computes the IoU between every box in a and every box in b.

    Example: two 10 x 10 boxes that overlap by half their width share 50 pixels out of
    150 in total, so IoU = 50 / 150 = 0.33.

    Args:
        a: Shape (N, 4), xyxy.
        b: Shape (M, 4), xyxy.

    Returns:
        Shape (N, M).
    """
    iw = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def match_image(dets: np.ndarray, boxes: np.ndarray, graded: np.ndarray, iou_thresh: float = 0.5):
    """Matches one image's detections to its faces, highest score first.

    Each detection takes the unmatched graded face it overlaps most. Example: with
    iou_thresh 0.5, a detection with IoU 0.7 on a graded face is a true positive; one
    with IoU 0.7 only on an ignored face is skipped; one with IoU 0.3 is a false positive.

    Args:
        dets: Shape (N, 5) as x1, y1, x2, y2, score, highest score first.
        boxes: Faces, shape (M, 4), xyxy.
        graded: Shape (M,), bool. True for faces that count; False for ignored faces.
        iou_thresh: Minimum IoU for a detection to find a face.

    Returns:
        A tuple (found, result). found has shape (M,), bool: True for graded faces that
        were found. result has shape (N,), int: 1 true positive, 0 false positive,
        -1 skipped (on an ignored face).
    """
    found = np.zeros(len(boxes), bool)
    result = np.zeros(len(dets), int)  # everything starts as a false positive
    if len(boxes) == 0 or len(dets) == 0:
        return found, result
    ov = iou(dets[:, :4], boxes)
    for d in range(len(dets)):
        o = np.where(graded & ~found, ov[d], -1)  # only unmatched graded faces are available
        j = o.argmax()
        if o[j] >= iou_thresh:
            found[j] = True
            result[d] = 1
        elif (~graded).any() and ov[d, ~graded].max() >= iou_thresh:
            result[d] = -1
    return found, result


def match(preds, labels, max_level: int, iou_thresh: float = 0.5):
    """Matches every image's detections and pools them, highest score first.

    Args:
        preds: Output of load_preds.
        labels: Output of load_labels. Only these images are scored.
        max_level: Highest level that counts, for example SETTINGS["medium"].
        iou_thresh: Minimum IoU for a detection to find a face.

    Returns:
        A tuple (scores, tp, n_pos). scores and tp cover all non-skipped detections,
        highest score first; tp is 1 for a true positive and 0 for a false positive.
        n_pos is the number of graded faces.
    """
    scores, tps, n_pos = [], [], 0
    for key, (boxes, levels) in labels.items():
        graded = levels <= max_level
        n_pos += int(graded.sum())
        dets = preds.get(key, np.zeros((0, 5)))
        _, result = match_image(dets, boxes, graded, iou_thresh)
        kept = result >= 0  # drop detections on ignored faces
        scores.append(dets[kept, 4])
        tps.append(result[kept])
    s, t = np.concatenate(scores), np.concatenate(tps)
    order = np.argsort(-s, kind="stable")
    return s[order], t[order], n_pos


# ----------------------------------------------------------------------------- metrics
def precision_recall(scores: np.ndarray, tp: np.ndarray, n_pos: int, conf: float):
    """Computes precision, recall and F1 when keeping detections with score >= conf.

    F1 is the harmonic mean of precision and recall. Example: precision 0.9 and recall
    0.6 give F1 0.72.

    Args:
        scores: Scores from match.
        tp: TP flags from match.
        n_pos: Number of graded faces.
        conf: Confidence threshold.

    Returns:
        A dict with "conf", "precision", "recall", "f1" and "confusion" (TP, FP, FN;
        TN is None because detection has no countable true negatives).
    """
    kept = scores >= conf
    TP = int(tp[kept].sum())
    FP = int(kept.sum()) - TP
    FN = n_pos - TP  # faces never found
    P = TP / (TP + FP) if TP + FP else 0.0
    R = TP / n_pos if n_pos else 0.0
    F1 = 2 * P * R / (P + R) if P + R else 0.0
    return {
        "conf": float(conf),
        "precision": P,
        "recall": R,
        "f1": F1,
        "confusion": {"TP": TP, "FP": FP, "FN": FN, "TN": None},
    }


def best_f1(scores: np.ndarray, tp: np.ndarray, n_pos: int):
    """Finds the confidence threshold with the highest F1 and returns precision_recall there.

    Args:
        scores: Scores from match, highest first.
        tp: TP flags from match.
        n_pos: Number of graded faces.

    Returns:
        The precision_recall dict at the best threshold.
    """
    ctp = np.cumsum(tp)
    P = ctp / np.arange(1, len(tp) + 1)  # precision after keeping the top k detections
    R = ctp / n_pos
    F1 = np.where(P + R > 0, 2 * P * R / np.maximum(P + R, 1e-12), 0)
    F1[:-1][scores[1:] == scores[:-1]] = -1  # only cut between distinct scores
    return precision_recall(scores, tp, n_pos, scores[int(F1.argmax())])


def pr_curve(tp: np.ndarray, n_pos: int):
    """Returns the COCO precision-recall curve at the 101 recall levels 0.00 to 1.00.

    The precision at recall r is the best precision reached at recall r or higher, so the
    curve never rises. Levels the detector never reaches get precision 0. Example: if
    recall tops out at 0.83, levels 0.84 to 1.00 have precision 0.

    Args:
        tp: TP flags from match, highest score first.
        n_pos: Number of graded faces.

    Returns:
        A tuple (recall_levels, precision), both shape (101,).
    """
    levels = np.linspace(0, 1, 101)
    if n_pos == 0 or len(tp) == 0:
        return levels, np.zeros(101)
    ctp = np.cumsum(tp)
    rec = ctp / n_pos
    prec = ctp / np.arange(1, len(tp) + 1)
    prec = np.maximum.accumulate(prec[::-1])[::-1]  # best precision at this recall or higher
    idx = np.searchsorted(rec, levels, side="left")  # first detection reaching each level
    return levels, np.where(idx < len(prec), prec[np.minimum(idx, len(prec) - 1)], 0.0)


def average_precision(tp: np.ndarray, n_pos: int) -> float:
    """Computes COCO AP: the mean precision over the 101 recall levels of pr_curve.

    Example: precision 1.0 up to recall 0.5, and never reaching higher recall, gives
    AP of about 0.5.
    """
    return float(pr_curve(tp, n_pos)[1].mean())


def mean_average_precision(preds, labels, max_level: int) -> float:
    """Computes mAP: AP averaged over IoU thresholds 0.50, 0.55, ..., 0.95.

    Args:
        preds: Output of load_preds.
        labels: Output of load_labels.
        max_level: Highest level that counts, for example SETTINGS["hard"].

    Returns:
        mAP from 0 to 1.
    """
    aps = [average_precision(*match(preds, labels, max_level, float(t))[1:]) for t in IOU_THRESHOLDS]
    return float(np.mean(aps))
