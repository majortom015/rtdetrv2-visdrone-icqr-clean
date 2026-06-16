import argparse
import csv
import json
from pathlib import Path


COCO_KEYS = [
    "AP",
    "AP50",
    "AP75",
    "AP_small",
    "AP_medium",
    "AP_large",
    "AR_1",
    "AR_10",
    "AR_100",
    "AR_small",
    "AR_medium",
    "AR_large",
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    return parser.parse_args()


def read_log(path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def flatten_row(row):
    out = dict(row)
    coco = out.pop("test_coco_eval_bbox", None)
    if coco is not None:
        for key, value in zip(COCO_KEYS, coco):
            out[key] = value
    return out


def write_csv(rows, path):
    flat = [flatten_row(row) for row in rows]
    keys = []
    for row in flat:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(flat)


def write_summary(rows, path):
    flat = [flatten_row(row) for row in rows]
    best = max(flat, key=lambda row: row["AP"])
    last = flat[-1]
    lines = [
        "# RT-DETRv2 VisDrone10 Baseline Summary",
        "",
        f"- epochs: {len(flat)}",
        f"- best_epoch: {best['epoch']}",
        f"- best_AP: {best['AP']:.6f}",
        f"- best_AP50: {best['AP50']:.6f}",
        f"- best_AP75: {best['AP75']:.6f}",
        f"- best_AP_small: {best['AP_small']:.6f}",
        f"- best_AR_100: {best['AR_100']:.6f}",
        f"- last_epoch: {last['epoch']}",
        f"- last_AP: {last['AP']:.6f}",
        f"- last_AP50: {last['AP50']:.6f}",
        f"- last_train_loss: {last['train_loss']:.6f}",
        "",
        "COCO metric order: AP, AP50, AP75, AP_small, AP_medium, AP_large, AR_1, AR_10, AR_100, AR_small, AR_medium, AR_large.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_plots(rows, path):
    import matplotlib.pyplot as plt

    flat = [flatten_row(row) for row in rows]
    epochs = [row["epoch"] for row in flat]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=160)
    axes = axes.ravel()

    axes[0].plot(epochs, [row["train_loss"] for row in flat], label="train_loss")
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, [row["AP"] for row in flat], label="AP")
    axes[1].plot(epochs, [row["AP50"] for row in flat], label="AP50")
    axes[1].plot(epochs, [row["AP75"] for row in flat], label="AP75")
    axes[1].set_title("COCO AP")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(epochs, [row["AP_small"] for row in flat], label="AP_small")
    axes[2].plot(epochs, [row["AP_medium"] for row in flat], label="AP_medium")
    axes[2].plot(epochs, [row["AP_large"] for row in flat], label="AP_large")
    axes[2].set_title("AP by Object Scale")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    axes[3].plot(epochs, [row["AR_100"] for row in flat], label="AR_100")
    axes[3].plot(epochs, [row["AR_small"] for row in flat], label="AR_small")
    axes[3].plot(epochs, [row["AR_medium"] for row in flat], label="AR_medium")
    axes[3].plot(epochs, [row["AR_large"] for row in flat], label="AR_large")
    axes[3].set_title("Recall")
    axes[3].set_xlabel("Epoch")
    axes[3].legend()
    axes[3].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_log(args.log)
    write_csv(rows, args.out_dir / "metrics.csv")
    write_summary(rows, args.out_dir / "summary.md")
    write_plots(rows, args.out_dir / "training_curves.png")
    print(f"epochs: {len(rows)}")
    print(f"wrote: {args.out_dir}")


if __name__ == "__main__":
    main()
