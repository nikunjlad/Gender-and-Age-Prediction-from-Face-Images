#!/usr/bin/env python3
"""Reorganize WIDER FACE into a flat layout: one images/ folder and one labels.txt per split.

Before (official layout, event sub-folders and .mat ground truth):
    <split>/images/0--Parade/0_Parade_marchingband_1_465.jpg
    <split>/label.txt, <split>/ground_truth/*.mat, <split>/wider_<split>.txt

After:
    <split>/images/0_Parade_marchingband_1_465.jpg
    <split>/labels.txt

labels.txt has one "# <image name>" header per image, then one line per face:
    train:     x y w h + 5 landmarks (x y flag each) + score, copied unchanged from label.txt
    val, test: x y w h level

Level comes from the official Easy/Medium/Hard lists, which are nested (every Easy face
is also Medium and Hard), so one number describes all three:
    0 = Easy (also counts in Medium and Hard)
    1 = Medium and Hard only
    2 = Hard only
    3 = in no setting (tiny or invalid; ignored when scoring)
Example: scoring Medium grades faces with level <= 1 and ignores the rest.

WIDER publishes the difficulty lists for val only, so train gets no level column.

Run from face_detection/:
    python tools/reorganize_widerface.py             # dry run: prints what would change
    python tools/reorganize_widerface.py --apply     # moves images, writes labels.txt, deletes old GT

With --apply, only the known old files are deleted (ground_truth/, label.txt,
wider_<split>.txt, split_manifest.json). Any other file is listed, not deleted.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
from scipy.io import loadmat

SETTINGS = ["easy", "medium", "hard"]


def read_train_labels(label_file: Path):
    """Reads a RetinaFace-style label.txt, keeping each face line unchanged.

    Args:
        label_file: Path to label.txt, for example data/widerface/train/label.txt.

    Returns:
        A list of (rel_path, face_lines). Example: ("0--Parade/0_Parade_Parade_0_904.jpg",
        ["449 330 122 149 488.9 ... 0.82"]).
    """
    entries = []
    for line in label_file.read_text().splitlines():
        if line.startswith("#"):
            entries.append((line[1:].strip(), []))
        elif line.strip():
            entries[-1][1].append(line.strip())
    return entries


def read_levels(gt_dir: Path, split: str):
    """Reads boxes from the .mat ground truth and gives every face a level from 0 to 3.

    Args:
        gt_dir: Folder with wider_face_<split>.mat and wider_<setting>_<split>.mat.
        split: "val" or "test", used in the file names.

    Returns:
        A list of (rel_path, face_lines), where each face line is "x y w h level".
    """
    full = loadmat(gt_dir / f"wider_face_{split}.mat")
    gt_lists = {s: loadmat(gt_dir / f"wider_{s}_{split}.mat")["gt_list"] for s in SETTINGS}
    entries = []
    for i, ev in enumerate(full["event_list"]):
        ev = str(ev[0][0])
        for j in range(len(full["file_list"][i][0])):
            name = str(full["file_list"][i][0][j][0][0])
            boxes = full["face_bbx_list"][i][0][j][0].reshape(-1, 4).astype(int)
            counts = {}  # setting -> bool mask of faces that count
            for s in SETTINGS:
                idx = gt_lists[s][i][0][j][0].reshape(-1).astype(int)
                counts[s] = np.zeros(len(boxes), bool)
                counts[s][idx - 1] = True  # .mat indices start at 1
            if (counts["easy"] & ~counts["medium"]).any() or (counts["medium"] & ~counts["hard"]).any():
                raise SystemExit(f"{ev}/{name}: settings are not nested; cannot encode one level")
            levels = 3 - (counts["easy"].astype(int) + counts["medium"] + counts["hard"])
            lines = [f"{x} {y} {w} {h} {lv}" for (x, y, w, h), lv in zip(boxes, levels)]
            entries.append((f"{ev}/{name}.jpg", lines))
    return entries


def plan_split(split_dir: Path):
    """Works out what reorganizing one split would do, without changing anything.

    Args:
        split_dir: The split folder, for example data/widerface/val.

    Returns:
        A dict with the label entries, the image moves, the old files to delete and the
        unknown files to leave alone.
    """
    split = split_dir.name
    if (split_dir / "labels.txt").exists():
        raise SystemExit(f"{split_dir}/labels.txt already exists; this split looks reorganized")
    gt_dir = split_dir / "ground_truth"
    entries = read_levels(gt_dir, split) if gt_dir.exists() else read_train_labels(split_dir / "label.txt")

    # Every labelled image must exist and land on a free name in images/.
    images = split_dir / "images"
    moves = [(images / rel, images / Path(rel).name) for rel, _ in entries]
    missing = [str(src) for src, _ in moves if not src.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} labelled images are missing, e.g. {missing[0]}")
    names = [dst.name for _, dst in moves]
    if len(set(names)) != len(names):
        raise SystemExit(f"{split}: image names repeat across events; flattening would overwrite files")
    clash = [str(dst) for src, dst in moves if src != dst and dst.exists()]
    if clash:
        raise SystemExit(f"{len(clash)} target files already exist, e.g. {clash[0]}")
    labelled = {src for src, _ in moves}
    unlabelled = [p for p in images.rglob("*.jpg") if p not in labelled]

    old = [split_dir / n for n in ["ground_truth", "label.txt", f"wider_{split}.txt", "split_manifest.json"]]
    old = [p for p in old if p.exists()]
    unknown = [p for p in split_dir.iterdir() if p.name != "images" and p not in old]
    return {"entries": entries, "moves": moves, "old": old, "unknown": unknown + unlabelled}


def apply_split(split_dir: Path, plan) -> None:
    """Writes labels.txt, moves the images up out of the event folders and deletes the old files.

    Args:
        split_dir: The split folder, for example data/widerface/val.
        plan: The dict returned by plan_split for this folder.
    """
    lines = []
    for rel, faces in plan["entries"]:
        lines.append(f"# {Path(rel).name}")
        lines += faces
    (split_dir / "labels.txt").write_text("\n".join(lines) + "\n")
    for src, dst in plan["moves"]:
        if src != dst:
            src.rename(dst)
    for d in sorted((split_dir / "images").iterdir()):
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()  # empty event folder
    for p in plan["old"]:
        if p.is_dir():
            shutil.rmtree(p)  # ground_truth/
        else:
            p.unlink()


def main():
    """Plans every split, prints a summary and, with --apply, reorganizes them."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/widerface")
    ap.add_argument("--apply", action="store_true")  # without it, only print the plan
    args = ap.parse_args()

    root = Path(args.root)
    splits = [root / s for s in ["train", "val", "test"] if (root / s).exists()]
    plans = {d: plan_split(d) for d in splits}  # check every split before changing any
    for d, p in plans.items():
        faces = [f for _, fs in p["entries"] for f in fs]
        msg = f"{d.name}: {len(p['entries'])} images, {len(faces)} faces"
        if d.name != "train":
            lv = np.bincount([int(f.split()[-1]) for f in faces], minlength=4)
            msg += ", levels 0/1/2/3 = " + "/".join(str(n) for n in lv)
        print(msg)
        print("  delete:", ", ".join(o.name for o in p["old"]) or "nothing")
        if p["unknown"]:
            print("  left alone (not touched):", ", ".join(str(u) for u in p["unknown"]))
    if not args.apply:
        print("dry run; pass --apply to change files")
        return
    for d, p in plans.items():
        apply_split(d, p)
        print(f"{d.name}: done")


if __name__ == "__main__":
    main()
