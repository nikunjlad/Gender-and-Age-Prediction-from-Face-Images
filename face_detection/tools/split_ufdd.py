#!/usr/bin/env python3
"""Split UFDD into train / val / test in the repo's flat layout, leaving the source untouched.

UFDD is released as a single evaluation set: 6,424 images in 8 condition folders, 3,450
of them "distractors" with no faces (animals, food, hands, helmets, ...). The source is
only read:
    <src>/images/<condition>/<name>.jpg     e.g. images/rain/rain_00001.jpg
    <src>/labels/UFDD_val_bbx_gt.txt        WIDER format: name, face count, one box per line

Output, the same layout as data/widerface/ (images are copied):
    <out>/<split>/images/<name>.jpg
    <out>/<split>/labels.txt

Images are split within each condition, with a fixed seed, so every condition (the
distractors too) keeps the same 70 / 10 / 20 share in each split. Example: rain's 628
images give 440 train, 63 val and 125 test. The same seed always gives the same split.

Label lines:
    train:     x y w h
    val, test: x y w h 0      (level 0 = Easy, so every face counts in Easy, Medium and Hard)
Distractor images get a "# name" line and no face lines, so they train as background-only
images (see loss.min_negatives_per_image) and count only as false positives in eval.

Run from face_detection/:
    python tools/split_ufdd.py             # dry run: prints what would be written
    python tools/split_ufdd.py --apply     # writes data/ufdd/
"""

from __future__ import annotations

import argparse
import random
import shutil
from collections import Counter
from pathlib import Path

SRC = "/mnt/data/Face_Detection/UFDD"
SPLITS = ("train", "val", "test")


def read_wider_gt(label_file: Path) -> dict[str, list[str]]:
    """Reads a WIDER-format ground-truth file: image path, face count, then one line per face.

    Some images with 0 faces are followed by a placeholder line of zeros, others are not;
    both are handled. Example: "rain/rain_00001.jpg", "1", "484 323 101 141 0 0 0 0 0"
    gives {"rain/rain_00001.jpg": ["484 323 101 141"]}.

    Args:
        label_file: The source ground-truth .txt.

    Returns:
        A dict: image path relative to images/ -> its "x y w h" face lines.
    """
    lines = [ln.strip() for ln in label_file.read_text().splitlines() if ln.strip()]
    out, i = {}, 0
    while i < len(lines):
        name, count = lines[i], int(lines[i + 1])
        i += 2
        out[name] = [" ".join(lines[i + j].split()[:4]) for j in range(count)]
        i += count
        if count == 0 and i < len(lines) and not lines[i].endswith(".jpg"):
            i += 1  # skip the placeholder line of a 0-face image
    return out


def split_names(names: list[str], fractions: tuple[float, float], rng: random.Random) -> dict[str, list[str]]:
    """Shuffles names and cuts them into train / val / test by the given fractions.

    Example: 628 names with fractions (0.7, 0.1) give 440 train, 63 val and 125 test.
    """
    names = sorted(names)
    rng.shuffle(names)
    n_train, n_val = round(len(names) * fractions[0]), round(len(names) * fractions[1])
    return {"train": names[:n_train], "val": names[n_train : n_train + n_val], "test": names[n_train + n_val :]}


def main():
    """Checks the source, splits each condition, and copies images and writes labels (with --apply)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=SRC, help="UFDD source folder with images/ and labels/ (read only)")
    ap.add_argument("--out", default="data/ufdd", help="output folder")
    ap.add_argument("--train", type=float, default=0.7, help="share of each condition's images for train")
    ap.add_argument("--val", type=float, default=0.1, help="share for val; the rest is test")
    ap.add_argument("--seed", type=int, default=42, help="seed for the split")
    ap.add_argument("--apply", action="store_true", help="write the output (default: dry run)")
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists; remove it first to rebuild")

    # Read and check the source: labels and image files must match one to one.
    gt = read_wider_gt(src / "labels" / "UFDD_val_bbx_gt.txt")
    on_disk = {p.relative_to(src / "images").as_posix() for p in (src / "images").glob("*/*.jpg")}
    if set(gt) != on_disk:
        raise SystemExit(
            f"labels and images differ: {len(set(gt) - on_disk)} labelled images missing, "
            f"{len(on_disk - set(gt))} images without labels"
        )
    flat = Counter(Path(n).name for n in gt)
    if max(flat.values()) > 1:
        raise SystemExit(f"duplicate file names across conditions, e.g. {flat.most_common(1)[0][0]}")

    # Split each condition separately, with one seeded generator.
    rng = random.Random(args.seed)
    by_cond: dict[str, list[str]] = {}
    for n in gt:
        by_cond.setdefault(n.split("/")[0], []).append(n)
    splits: dict[str, list[str]] = {s: [] for s in SPLITS}
    print(f"{'condition':13}" + "".join(f"{s:>16}" for s in SPLITS) + "   (images / faces)")
    for cond in sorted(by_cond):
        parts = split_names(by_cond[cond], (args.train, args.val), rng)
        cells = [f"{len(parts[s])} / {sum(len(gt[n]) for n in parts[s])}" for s in SPLITS]
        print(f"{cond:13}" + "".join(f"{c:>16}" for c in cells))
        for s in SPLITS:
            splits[s] += parts[s]
    totals = [f"{len(splits[s])} / {sum(len(gt[n]) for n in splits[s])}" for s in SPLITS]
    print(f"{'total':13}" + "".join(f"{c:>16}" for c in totals))
    if not args.apply:
        print(f"dry run: nothing written. Add --apply to write {out}/")
        return

    # Copy images and write one labels.txt per split.
    for s in SPLITS:
        (out / s / "images").mkdir(parents=True)
        lines = []
        for n in sorted(splits[s], key=lambda n: Path(n).name):
            shutil.copy2(src / "images" / n, out / s / "images" / Path(n).name)
            lines.append(f"# {Path(n).name}")
            lines += [f"{f} 0" if s != "train" else f for f in gt[n]]
        (out / s / "labels.txt").write_text("\n".join(lines) + "\n")

    # Check that every image and face landed exactly once.
    n_img = sum(len(list((out / s / "images").iterdir())) for s in SPLITS)
    n_face = sum(
        1 for s in SPLITS for ln in (out / s / "labels.txt").read_text().splitlines() if not ln.startswith("#")
    )
    if (n_img, n_face) != (len(gt), sum(len(v) for v in gt.values())):
        raise SystemExit(f"check failed: wrote {n_img} images and {n_face} faces")
    print(f"written: {out}/  ({n_img} images, {n_face} faces, all accounted for)")


if __name__ == "__main__":
    main()
