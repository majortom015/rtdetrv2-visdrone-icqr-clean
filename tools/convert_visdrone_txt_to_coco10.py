"""Convert VisDrone DET txt annotations to a 10-class COCO json.

The VisDrone DET category ids are:
0 ignored regions, 1 pedestrian, 2 people, 3 bicycle, 4 car, 5 van,
6 truck, 7 tricycle, 8 awning-tricycle, 9 bus, 10 motor, 11 others.

This script keeps categories 1..10 and drops 0/11, matching the common
10-class VisDrone object detection setting.
"""

import argparse
import json
from pathlib import Path

from PIL import Image


CATEGORIES = [
    {"id": 1, "name": "pedestrian"},
    {"id": 2, "name": "people"},
    {"id": 3, "name": "bicycle"},
    {"id": 4, "name": "car"},
    {"id": 5, "name": "van"},
    {"id": 6, "name": "truck"},
    {"id": 7, "name": "tricycle"},
    {"id": 8, "name": "awning-tricycle"},
    {"id": 9, "name": "bus"},
    {"id": 10, "name": "motor"},
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", required=True, type=Path)
    parser.add_argument("--ann-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    return parser.parse_args()


def load_image_size(path: Path):
    with Image.open(path) as image:
        width, height = image.size
    return width, height


def convert_split(image_dir: Path, ann_dir: Path):
    images = []
    annotations = []
    category_counts = {cat["id"]: 0 for cat in CATEGORIES}
    skipped_counts = {"ignored_or_others": 0, "invalid_box": 0, "missing_txt": 0}
    ann_id = 1

    image_paths = sorted(
        list(image_dir.glob("*.jpg"))
        + list(image_dir.glob("*.jpeg"))
        + list(image_dir.glob("*.png"))
    )

    for image_id, image_path in enumerate(image_paths, start=1):
        width, height = load_image_size(image_path)
        images.append(
            {
                "file_name": image_path.name,
                "height": height,
                "width": width,
                "id": image_id,
            }
        )

        txt_path = ann_dir / f"{image_path.stem}.txt"
        if not txt_path.exists():
            skipped_counts["missing_txt"] += 1
            continue

        for line in txt_path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue

            fields = line.split(",")
            if len(fields) < 6:
                skipped_counts["invalid_box"] += 1
                continue

            x, y, box_w, box_h = [float(v) for v in fields[:4]]
            category_id = int(float(fields[5]))
            if category_id < 1 or category_id > 10:
                skipped_counts["ignored_or_others"] += 1
                continue

            x1 = max(0.0, min(x, float(width)))
            y1 = max(0.0, min(y, float(height)))
            x2 = max(0.0, min(x + box_w, float(width)))
            y2 = max(0.0, min(y + box_h, float(height)))
            box_w = x2 - x1
            box_h = y2 - y1
            if box_w <= 0 or box_h <= 0:
                skipped_counts["invalid_box"] += 1
                continue

            annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": category_id,
                    "bbox": [x1, y1, box_w, box_h],
                    "area": box_w * box_h,
                    "iscrowd": 0,
                }
            )
            category_counts[category_id] += 1
            ann_id += 1

    dataset = {
        "images": images,
        "annotations": annotations,
        "categories": CATEGORIES,
    }
    return dataset, category_counts, skipped_counts


def main():
    args = parse_args()
    dataset, category_counts, skipped_counts = convert_split(args.image_dir, args.ann_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dataset, ensure_ascii=False), encoding="utf-8")

    print(f"wrote: {args.out}")
    print(f"images: {len(dataset['images'])}")
    print(f"annotations: {len(dataset['annotations'])}")
    print("category counts:")
    for cat in CATEGORIES:
        print(f"  {cat['id']:>2} {cat['name']:<16} {category_counts[cat['id']]}")
    print(f"skipped: {skipped_counts}")


if __name__ == "__main__":
    main()
