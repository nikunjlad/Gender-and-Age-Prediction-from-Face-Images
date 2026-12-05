#!/usr/bin/env python3
"""Benchmark a model on a dataset's frozen test split and write its metrics.

Two steps:
    1. Inference: run the model on every image listed in <data>/test/labels.txt and save
       one prediction .txt per image. This step is skipped if the predictions already
       exist, so re-running only recomputes the metrics. The protocol matches biubug6's
       test_widerface.py.
    2. Metrics: compute them per setting (Easy, Medium, Hard) and save
       results/<version>/<dataset>/<name>/metrics.json, including a 101-point PR curve
       per setting. The dataset name is the --data folder name, e.g. data/mafa -> mafa.

Versions: baseline_v0 holds pretrained checkpoints evaluated as they are; v1, v2, ...
hold models from each round of retraining.

Run from face_detection/ (PYTHONPATH must include the repo root):
    python eval.py --checkpoint weights/Resnet50_Final.pth --config configs/resnet50_finetune.yaml \
        --data data/widerface --version baseline_v0 --name resnet50
    -> results/baseline_v0/widerface/resnet50/metrics.json

Metrics (COCO style, see metrics/evaluate.py):
    AP50 / AP75: AP at IoU 0.5 and at IoU 0.75.
    mAP: AP averaged over IoU 0.50 to 0.95.
    Precision / recall / F1 at IoU 0.5, at a fixed confidence (--conf-op) and at the
        confidence with the best F1. The confusion matrix is TP / FP / FN only: detection
        has no countable true negatives, because background is not a set of objects.
Easy grades faces with level 0, Medium levels 0-1, Hard levels 0-2. Hard is also the
overall score.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
import cv2
import torch
import numpy as np
from face_detection.models.checkpoint import load_for_inference
from face_detection.config import load_config
from face_detection.metrics.ap import write_predictions
from face_detection.models.postprocess import Detector
from face_detection.metrics.evaluate import (
    IOU_THRESHOLDS,
    SETTINGS,
    average_precision,
    best_f1,
    load_labels,
    load_preds,
    match,
    match_image,
    pr_curve,
    precision_recall,
)


# ----------------------------------------------------------------------------- inference
def run_inference(args, pred_dir: Path, image_list: list[str]):
    """Runs the model on every image and writes WIDER-format prediction files.

    Uses biubug6's evaluation settings: a low confidence threshold (0.02) and many
    boxes kept, because AP needs the full range of scores.

    Args:
        args: Parsed command-line arguments (checkpoint, config, device, max_size, images).
        pred_dir: Folder to write the prediction files to.
        image_list: Image paths relative to args.images.

    Raises:
        FileNotFoundError: If an image cannot be read.
    """
    cfg = load_config(args.config, []) if args.config else None
    model, cfg = load_for_inference(args.checkpoint, cfg, args.device)
    det = Detector(model, cfg, conf_thresh=0.02, nms_thresh=0.4, top_k=5000, keep_top_k=750, max_size=args.max_size)
    root = Path(args.images)
    t0 = time.time()
    with torch.inference_mode():
        for i, rel in enumerate(image_list):
            img = cv2.imread(str(root / rel), cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(root / rel)
            out = det(img)
            write_predictions(pred_dir, rel, out)
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(image_list)}  {(time.time() - t0) / (i + 1) * 1000:.1f} ms/img", flush=True)
    print(f"inference done: {len(image_list)} images in {time.time() - t0:.0f}s")


# ----------------------------------------------------------------------------- visualisation
GREEN, RED, BLUE = (0, 200, 0), (0, 0, 255), (255, 0, 0)  # BGR


def add_legend(img: np.ndarray, tp: int, fp: int, fn: int, conf: float, iou_thresh: float) -> np.ndarray:
    """Adds a white strip below the image with the colour key and this image's counts.

    The photo itself is not covered. The text is scaled to fit the image width.
    Example: an image with 2 found faces, 1 wrong box and 1 missed face gets the strip
    "■ TP 2 (found)  ■ FP 1 (false box)  ■ FN 1 (missed)   conf >= 0.5, IoU >= 0.5".

    Args:
        img: The drawn BGR image.
        tp: Number of true positives (green boxes).
        fp: Number of false positives (red boxes).
        fn: Number of missed faces (blue boxes).
        conf: The confidence threshold used.
        iou_thresh: The IoU threshold used.

    Returns:
        A new image, taller than img by the strip's height.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    items = [(GREEN, f"TP {tp} (found)"), (RED, f"FP {fp} (false box)"), (BLUE, f"FN {fn} (missed)")]
    note = f"conf >= {conf:g}, IoU >= {iou_thresh:g}"

    def layout_width(fs):  # total width of all items at font scale fs
        u = fs / 0.5  # 1.0 at the reference scale 0.5
        w = sum(14 * u + 6 * u + cv2.getTextSize(t, font, fs, 1)[0][0] + 16 * u for _, t in items)
        return w + cv2.getTextSize(note, font, fs, 1)[0][0] + 20 * u

    fs = min(1.2, 0.5 * img.shape[1] / layout_width(0.5))  # fit the width, but not huge
    u, th = fs / 0.5, max(1, round(fs * 2))
    strip = np.full((int(32 * u), img.shape[1], 3), 255, np.uint8)
    x, mid = int(10 * u), strip.shape[0] // 2
    for color, text in items:
        sq = int(14 * u)
        cv2.rectangle(strip, (x, mid - sq // 2), (x + sq, mid + sq // 2), color, -1)  # filled colour square
        x += sq + int(6 * u)
        (tw, t_h), _ = cv2.getTextSize(text, font, fs, th)
        cv2.putText(strip, text, (x, mid + t_h // 2), font, fs, (40, 40, 40), th, cv2.LINE_AA)
        x += tw + int(16 * u)
    cv2.putText(strip, note, (x, mid + t_h // 2), font, fs, (110, 110, 110), th, cv2.LINE_AA)
    return np.vstack([img, strip])


def save_visualizations(labels, preds, image_dir: Path, vis_dir: Path, image_list, conf, iou_thresh=0.5):
    """Draws the outcome of every prediction and label on each image.

    Colours:
        Green: a prediction matched to a labelled face (true positive), with its score.
        Red: a prediction that matches no face (false positive), with its score.
        Blue: the label box of a face the model missed (false negative).
    Label boxes of found faces are not drawn. Ignored faces, and predictions that land on
    them, are not drawn either, so every box matches a TP, FP or FN count in metrics.json.
    Example: an image with 3 faces where the model finds 2 and adds 1 wrong box shows
    2 green, 1 red and 1 blue box. A strip below each image (see add_legend) repeats the
    colour key with these counts.

    Args:
        labels: Output of load_labels. The Hard setting is drawn (levels 0-2 graded).
        preds: Output of load_preds.
        image_dir: Folder with the split's images.
        vis_dir: Output folder; images are saved as <vis_dir>/<image>.jpg.
        image_list: Image paths relative to image_dir.
        conf: Only predictions with score >= conf are drawn and matched.
        iou_thresh: Minimum IoU for a match.

    Raises:
        FileNotFoundError: If an image cannot be read.
    """
    for rel in image_list:
        key = Path(rel).stem
        boxes, levels = labels[key]
        graded = levels <= SETTINGS["hard"]
        p = preds.get(key, np.zeros((0, 5)))
        p = p[p[:, 4] >= conf]  # operating threshold; p is already sorted by score
        found, det = match_image(p, boxes, graded, iou_thresh)
        img = cv2.imread(str(image_dir / rel), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(image_dir / rel)
        for (x1, y1, x2, y2), g, f in zip(boxes.astype(int), graded, found):
            if g and not f:  # missed face; found and ignored faces are not drawn
                cv2.rectangle(img, (x1, y1), (x2, y2), BLUE, 2)
        for (x1, y1, x2, y2, s), d in zip(p, det):
            if d < 0:
                continue  # on an ignored face: neither TP nor FP
            color = GREEN if d == 1 else RED
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, f"{s:.2f}", (x1, max(y1 - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        n_fn = int((graded & ~found).sum())
        img = add_legend(img, int((det == 1).sum()), int((det == 0).sum()), n_fn, conf, iou_thresh)
        out = vis_dir / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), img)
    print(f"visualisations written to {vis_dir}/")


# ----------------------------------------------------------------------------- main
def main():
    """Parses arguments, runs inference if needed, computes metrics and prints a summary."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config")
    ap.add_argument("--name", required=True, help="model name, e.g. mobilenet025")
    ap.add_argument("--version", required=True, help="model version, e.g. baseline_v0 (pretrained) or v1 (retrained)")
    ap.add_argument("--data", default="data/widerface", help="dataset folder; its test/ split is evaluated")
    ap.add_argument("--out", default="results", help="results go to <out>/<version>/<dataset>/<name>/")
    ap.add_argument("--preds", help="existing WIDER-format prediction dir to reuse (skips inference if complete)")
    ap.add_argument("--max-size", type=int, default=None, help="default: original resolution (biubug6 protocol)")
    ap.add_argument("--conf-op", type=float, default=0.5, help="operating confidence for P/R/F1")
    ap.add_argument("--rerun", action="store_true", help="redo inference even if predictions exist")
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--vis", type=int, default=0, metavar="N", help="also draw N randomly sampled test images to <out>/vis/"
    )
    ap.add_argument("--vis-seed", type=int, default=0, help="seed for the --vis sample; same seed, same images")
    args = ap.parse_args()

    # ------------------------------------------------------------------ step 1: predictions
    split_dir = Path(args.data) / "test"  # always the frozen test split
    dataset = Path(args.data).resolve().name  # data/widerface -> widerface
    args.images = str(split_dir / "images")
    out_dir = Path(args.out) / args.version / dataset / args.name
    pred_dir = Path(args.preds) if args.preds else out_dir / "predictions"
    images = [  # image list for the split, e.g. "0_Parade_marchingband_1_465.jpg"
        ln[1:].strip() for ln in (split_dir / "labels.txt").read_text().splitlines() if ln.startswith("#")
    ]
    missing = [r for r in images if not (pred_dir / f"{Path(r).stem}.txt").exists()]
    if args.preds and (args.rerun or missing):
        raise SystemExit(f"--preds {pred_dir} is missing {len(missing)} images of {dataset} test")
    if args.rerun or missing:
        print(f"running inference on {len(images)} images ({args.device})")
        run_inference(args, pred_dir, images)
    else:
        print(f"using cached predictions in {pred_dir}")

    # ------------------------------------------------------------------ step 2: metrics
    labels = load_labels(split_dir / "labels.txt")
    preds = load_preds(pred_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {
        "checkpoint": args.checkpoint,
        "version": args.version,
        "dataset": dataset,
        "split": "test",
        "num_images": len(images),
        "max_size": args.max_size,
        "settings": {},
    }
    for s, max_level in SETTINGS.items():
        r, aps = {}, {}
        for t in IOU_THRESHOLDS:
            sc, tp, n_pos = match(preds, labels, max_level, float(t))
            aps[float(t)] = average_precision(tp, n_pos)
            if t == 0.5:  # P/R/F1 and the PR curve use IoU 0.5 only
                r["num_gt"] = n_pos
                r["at_conf_op"] = precision_recall(sc, tp, n_pos, args.conf_op)
                r["best_f1"] = best_f1(sc, tp, n_pos)
                rec, prec = pr_curve(tp, n_pos)
                reached = prec > 0  # drop recall levels the model never reaches
                r["pr_curve"] = {"recall": rec[reached].round(2).tolist(), "precision": prec[reached].round(4).tolist()}
        r["ap50"], r["ap75"] = aps[0.5], aps[0.75]
        r["map"] = float(np.mean(list(aps.values())))
        res["settings"][s] = r

    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2))
    if args.vis > 0:  # Hard setting, IoU 0.5, at the operating confidence
        # Seeded sample from the sorted list, so every model draws the same images.
        sample = random.Random(args.vis_seed).sample(sorted(images), min(args.vis, len(images)))
        save_visualizations(labels, preds, Path(args.images), out_dir / "vis", sample, args.conf_op)

    # ------------------------------------------------------------------ summary table
    print(f"\n== {args.version}/{args.name} on {dataset} test ({len(images)} images) ==  (IoU 0.5 for P/R/F1)")
    hdr = (
        f"{'setting':8} {'AP50':>6} {'AP75':>6} {'mAP':>6} | "
        f"{'P@'+str(args.conf_op):>7} {'R':>6} {'F1':>6} | {'bestF1':>6} {'@conf':>6}"
    )
    print(hdr)
    for s, r in res["settings"].items():
        o, b = r["at_conf_op"], r["best_f1"]
        print(
            f"{s:8} {r['ap50']:6.4f} {r['ap75']:6.4f} {r['map']:6.4f} | "
            f"{o['precision']:7.4f} {o['recall']:6.4f} {o['f1']:6.4f} | {b['f1']:6.4f} {b['conf']:6.3f}"
        )
    print("\nConfusion matrix @ conf", args.conf_op, "(TN undefined for detection)")
    for s, r in res["settings"].items():
        c = r["at_conf_op"]["confusion"]
        print(f"  {s:7}  TP={c['TP']:6d}  FP={c['FP']:6d}  FN={c['FN']:6d}   (GT faces={r['num_gt']})")
    print(f"\nwritten: {out_dir}/metrics.json")


if __name__ == "__main__":
    main()
