"""Quick AP for checkpoint selection during training, plus the prediction file writer.

The metrics themselves live in metrics/evaluate.py; this module only runs the model and
hands its detections over. Example: train.py calls evaluate_ap after an epoch and keeps
the checkpoint with the highest AP.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import time
import cv2
from face_detection.models.postprocess import Detector
from face_detection.processing.annotations import resolve_image_path
from face_detection.metrics.evaluate import SETTINGS, average_precision, match


def write_predictions(out_dir: str | Path, rel_path: str, dets: np.ndarray) -> None:
    """Writes one image's detections to out_dir/<image stem>.txt.

    The file has the image name, the number of boxes, then one "x y w h score" line per
    box. Example: "0_Parade_marchingband_1_465.jpg" is written to
    out_dir/0_Parade_marchingband_1_465.txt.

    Args:
        out_dir: Folder for prediction files.
        rel_path: Image path relative to the image root.
        dets: Detections of shape (N, 5+), x1, y1, x2, y2, score first.
    """
    stem = Path(rel_path).stem
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{stem}.txt", "w") as f:
        f.write(f"{stem}\n{len(dets)}\n")
        for d in dets:
            x1, y1, x2, y2, s = d[:5]
            f.write(f"{x1:.1f} {y1:.1f} {x2 - x1:.1f} {y2 - y1:.1f} {s:.5f}\n")


def evaluate_ap(model, cfg, samples, root, max_size=None, out_dir=None, conf_thresh=None, progress=False):
    """Runs the model over labelled images and returns its COCO AP at one IoU.

    Faces with level 3 (in no WIDER setting) and faces whose shorter side is below
    cfg["eval"]["min_gt_px"] are ignored. Faces without a level (custom data) count.
    Example: with 500 validation samples it returns {"ap": 0.87, "recall": 0.91, ...}.

    Args:
        model: The RetinaFace model.
        cfg: The full config. Uses the "eval" section for iou_thresh and min_gt_px.
        samples: Labelled images from parse_label_file.
        root: Image root folder.
        max_size: If set, shrink images so the long side is at most this.
        out_dir: If set, also write prediction files here.
        conf_thresh: Override for the detector's confidence threshold.
        progress: Print speed every 100 images.

    Returns:
        A dict with "ap", "recall" (the final recall), "num_gt" (faces graded) and
        "num_det" (detections counted).

    Raises:
        FileNotFoundError: If an image cannot be read.
    """
    e = cfg["eval"]
    det = Detector(model, cfg, max_size=max_size, conf_thresh=conf_thresh)
    preds, labels = {}, {}
    t0 = time.time()
    for i, s in enumerate(samples):
        img = cv2.imread(str(resolve_image_path(root, s.path)), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(resolve_image_path(root, s.path))
        out = det(img)
        out = out[np.argsort(-out[:, 4], kind="stable")]  # highest score first
        preds[s.path] = out[:, :5].astype(np.float64)
        small = np.minimum(s.boxes[:, 2] - s.boxes[:, 0], s.boxes[:, 3] - s.boxes[:, 1]) < e["min_gt_px"]
        labels[s.path] = (s.boxes.astype(np.float64), np.where(small, 3, s.levels))  # small -> ignored
        if out_dir:
            write_predictions(out_dir, s.path, out)
        if progress and (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(samples)}  {(time.time() - t0) / (i + 1) * 1000:.1f} ms/img")
    scores, tp, n_pos = match(preds, labels, SETTINGS["hard"], e["iou_thresh"])
    recall = float(tp.sum() / n_pos) if n_pos else 0.0
    return {"ap": average_precision(tp, n_pos), "recall": recall, "num_gt": n_pos, "num_det": len(tp)}
