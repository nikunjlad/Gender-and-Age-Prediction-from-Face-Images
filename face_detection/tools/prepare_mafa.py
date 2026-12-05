#!/usr/bin/env python3
"""Prepare MAFA in the repo's flat layout, with symlinks to the original images.

The source is only read, never changed. It holds train/ and test/, each with images/
and a label.txt in "# <image>" + "x y w h" form (no landmarks, no difficulty levels):
    <src>/train/images/train_00000007.jpg, <src>/train/label.txt
    <src>/test/images/test_00000001.jpg,   <src>/test/label.txt

Output, the same layout as data/widerface/:
    <out>/train/images/<name>.jpg -> <src>/train/images/<name>.jpg   (symlink)
    <out>/val/images/<name>.jpg   -> <src>/train/images/<name>.jpg   (symlink)
    <out>/test/images/<name>.jpg  -> <src>/test/images/<name>.jpg    (symlink)
    <out>/<split>/labels.txt                                         (new file)

MAFA has no validation split, so a fixed random share of the train images (by image,
seeded) becomes val/. Example: with 3,189 train images and --val-fraction 0.1, 319 go to
val/ and 2,870 stay in train/. The same seed always gives the same split.

Label lines:
    train:     x y w h            (copied from the source)
    val, test: x y w h 0          (level 0 = Easy, so every face counts in Easy, Medium and Hard)
MAFA has no difficulty levels, so Easy, Medium and Hard scores on it are all the same,
and they mean "all faces".

The symlinks only work while the source disk is mounted at the same path. If it is not,
training and evaluation stop with FileNotFoundError on the first image.

Run from face_detection/:
    python tools/prepare_mafa.py             # dry run: prints what would be written
    python tools/prepare_mafa.py --apply     # writes data/mafa/
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

SRC = "/mnt/data/Face Detection/MAFA"


def read_labels(label_file: Path) -> dict[str, list[str]]:
    """Reads a "# <image>" + "x y w h" label file.

    Example: the lines "# a.jpg", "10 20 30 40" give {"a.jpg": ["10 20 30 40"]}.

    Args:
        label_file: The source label.txt.

    Returns:
        A dict: image name -> its face lines, in file order.

    Raises:
        ValueError: If a face line comes before any image line or does not have 4 numbers.
    """
    out: dict[str, list[str]] = {}
    cur = None
    for ln, line in enumerate(label_file.read_text().splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            cur = line[1:].strip()
            out[cur] = []
            continue
        if cur is None or len(line.split()) != 4:
            raise ValueError(f"{label_file}:{ln}: expected 'x y w h' after an image line, got {line!r}")
        out[cur].append(line)
    return out


def write_split(out_dir: Path, image_src: Path, labels: dict[str, list[str]], level: bool) -> None:
    """Writes one split: a symlink per image and a labels.txt.

    Args:
        out_dir: The split folder to create, for example data/mafa/val.
        image_src: The source images folder the symlinks point to.
        labels: Image name -> face lines, for this split only.
        level: Add level 0 to every face line (val and test).
    """
    (out_dir / "images").mkdir(parents=True)
    lines = []
    for name in sorted(labels):
        (out_dir / "images" / name).symlink_to(image_src / name)
        lines.append(f"# {name}")
        lines += [f"{f} 0" if level else f for f in labels[name]]
    (out_dir / "labels.txt").write_text("\n".join(lines) + "\n")


def main():
    """Checks the source, splits train into train/val, and writes the output (with --apply)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=SRC, help="MAFA source folder with train/ and test/ (read only)")
    ap.add_argument("--out", default="data/mafa", help="output folder")
    ap.add_argument("--val-fraction", type=float, default=0.1, help="share of train images moved to val/")
    ap.add_argument("--seed", type=int, default=42, help="seed for the train/val split")
    ap.add_argument("--apply", action="store_true", help="write the output (default: dry run)")
    args = ap.parse_args()

    src, out = Path(args.src).resolve(), Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists; remove it first to rebuild")

    # Read and check the source: every labelled image must exist.
    train = read_labels(src / "train" / "label.txt")
    test = read_labels(src / "test" / "label.txt")
    for split, labels in (("train", train), ("test", test)):
        missing = [n for n in labels if not (src / split / "images" / n).is_file()]
        if missing:
            raise SystemExit(f"{len(missing)} labelled {split} images not found, e.g. {missing[0]}")

    # Split train by image, with a fixed seed.
    names = sorted(train)
    val_names = set(random.Random(args.seed).sample(names, round(len(names) * args.val_fraction)))
    splits = {
        "train": ({n: train[n] for n in names if n not in val_names}, src / "train" / "images", False),
        "val": ({n: train[n] for n in names if n in val_names}, src / "train" / "images", True),
        "test": (test, src / "test" / "images", True),
    }

    for split, (labels, image_src, level) in splits.items():
        n_faces = sum(len(v) for v in labels.values())
        print(f"{split:5}  {len(labels):5d} images  {n_faces:5d} faces  -> {out / split}  (links to {image_src})")
    if not args.apply:
        print("dry run: nothing written. Add --apply to write.")
        return
    for split, (labels, image_src, level) in splits.items():
        write_split(out / split, image_src, labels, level)
    print(f"written: {out}/")


if __name__ == "__main__":
    main()
