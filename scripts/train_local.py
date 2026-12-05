"""Prepare the verified HaGRID 30k v5 archive and train a local gesture model."""

import argparse
import hashlib
import json
import math
import random
import shutil
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import yaml


ROOT = Path(__file__).resolve().parents[1]
CLASS_PROFILES = {
    "four": ("one", "ok", "fist", "palm"),
    "seven": ("one", "ok", "fist", "peace", "like", "dislike", "palm"),
}
SPLITS = {"train": 400, "val": 80, "test": 80}


def split_for(user_id):
    bucket = int(hashlib.sha256(user_id.encode()).hexdigest()[:8], 16) % 100
    return "train" if bucket < 70 else "val" if bucket < 85 else "test"


def prepare(archive_path, output, classes):
    examples = {(split, label): [] for split in SPLITS for label in classes}
    seen = set()
    rng = random.Random(42)
    with ZipFile(archive_path) as archive:
        members = list(map(PurePosixPath, archive.namelist()))
        for label in classes:
            annotation, = (
                name for name in members
                if name.name == f"{label}.json" and name.parent.name == "ann_train_val"
            )
            records = json.loads(archive.read(str(annotation)))
            for name in sorted(members):
                if name.parent.name != f"train_val_{label}" or name.suffix != ".jpg":
                    continue
                record = records.get(name.stem)
                if record is None or name.stem in seen or not record.get("user_id"):
                    continue
                boxes, labels = record["bboxes"], record["labels"]
                if len(boxes) != len(labels):
                    continue
                lines = []
                for box, box_label in zip(boxes, labels):
                    if box_label not in classes:
                        continue
                    x, y, w, h = box
                    if not all(map(math.isfinite, box)):
                        continue
                    x1, y1 = max(0, x), max(0, y)
                    x2, y2 = min(1, x + w), min(1, y + h)
                    if x2 <= x1 or y2 <= y1:
                        continue
                    lines.append(
                        f"{classes.index(box_label)} {(x1+x2)/2:.6f} {(y1+y2)/2:.6f} "
                        f"{x2-x1:.6f} {y2-y1:.6f}"
                    )
                if not any(line.startswith(f"{classes.index(label)} ") for line in lines):
                    continue
                user = record["user_id"]
                seen.add(name.stem)
                examples[split_for(user), label].append((name, user, lines))
        if output.exists():
            raise FileExistsError(f"Dataset folder already exists: {output}. Choose a new --data path.")
        shortages = {str(key): len(items) for key, items in examples.items() if len(items) < SPLITS[key[0]]}
        if shortages:
            raise ValueError(f"Insufficient annotated images: {shortages}")
        manifest = []
        for (split, label), items in examples.items():
            rng.shuffle(items)
            image_dir = output / "images" / split
            label_dir = output / "labels" / split
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)
            for name, user, lines in items[:SPLITS[split]]:
                (image_dir / name.name).write_bytes(archive.read(str(name)))
                (label_dir / f"{name.stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                manifest.append({"split": split, "label": label, "image": name.name, "user_id": user})
            print(f"{split:5} {label:5} {SPLITS[split]} selected from {len(items)}", flush=True)
    metadata = {"path": str(output), **{s: f"images/{s}" for s in SPLITS}, "names": list(classes)}
    (output / "dataset.yaml").write_text(yaml.safe_dump(metadata, sort_keys=False), encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def train(args, output):
    from ultralytics import YOLO

    run_root = ROOT / "runs"
    data_yaml = output / "dataset.yaml"
    names = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))["names"]
    if tuple(names) != CLASS_PROFILES[args.profile]:
        raise ValueError("Dataset classes do not match the requested profile.")
    model = YOLO(str(args.initial))
    model.train(
        data=str(output / "dataset.yaml"), imgsz=args.imgsz, epochs=args.epochs,
        batch=args.batch, workers=0, device=0, project=str(run_root), name=args.run,
        seed=42, amp=args.amp, plots=True,
    )
    run = Path(model.trainer.save_dir)
    model = YOLO(str(run / "weights" / "best.pt"))
    exported = Path(model.export(format="onnx", imgsz=args.imgsz, dynamic=False, simplify=False, opset=12))
    metrics = model.val(data=str(output / "dataset.yaml"), split="test", imgsz=args.imgsz, batch=16,
                        workers=0, device=0, project=str(run), name="independent-test")
    (run / "test_metrics.json").write_text(
        json.dumps({key: float(value) for key, value in metrics.results_dict.items()}, indent=2),
        encoding="utf-8",
    )
    shutil.copy2(exported, ROOT / "weights" / f"{args.run}.onnx")
    print(f"Model and test metrics: {run}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train"))
    parser.add_argument("--archive", type=Path, default=ROOT / "data/hagrid-30k-v5.zip")
    parser.add_argument("--profile", choices=CLASS_PROFILES, default="four")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--initial", type=Path, default=ROOT / "weights/yolo11n.pt")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--run")
    args = parser.parse_args()
    output = (args.data or ROOT / f"data/hagrid-{args.profile}").resolve()
    args.run = args.run or ("gesture-v2" if args.profile == "seven" else "gesture-v1")
    if args.stage == "prepare":
        prepare(args.archive, output, CLASS_PROFILES[args.profile])
    else:
        train(args, output)


if __name__ == "__main__":
    main()
