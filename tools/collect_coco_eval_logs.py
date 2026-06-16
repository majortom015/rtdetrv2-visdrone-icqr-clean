import argparse
import csv
import re
from pathlib import Path


DEFAULT_METRIC_KEYS = [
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

METRIC_RE = re.compile(
    r"Average\s+(Precision|Recall)\s+\((AP|AR)\)\s+@\[\s*"
    r"IoU=([^|]+)\|\s*area=\s*([^|]+)\|\s*maxDets=\s*(\d+).*"
    r"\]\s*=\s*([-+]?\d+(?:\.\d+)?)\s*$"
)
CHECKPOINT_RE = re.compile(r"checkpoint(\d+)$")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Collect COCO AP/AR metrics from RT-DETR test-only logs."
    )
    parser.add_argument("--log-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    return parser.parse_args()


def checkpoint_epoch_index(name):
    match = CHECKPOINT_RE.fullmatch(name)
    if match:
        return int(match.group(1))
    if name == "last":
        return 119
    if name == "best":
        return -1
    return None


def parse_log(path):
    metrics = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        match = METRIC_RE.search(line)
        if not match:
            continue

        _, metric_type, iou_text, area_text, max_dets_text, value_text = match.groups()
        iou_text = iou_text.strip()
        area_text = area_text.strip()
        max_dets = int(max_dets_text)
        value = float(value_text)

        key = metric_key(metric_type, iou_text, area_text, max_dets)
        if key is not None:
            metrics[key] = value

    if not metrics:
        raise ValueError(f"{path} has no COCO metrics")

    name = path.stem
    row = {
        "checkpoint": name,
        "epoch_index": checkpoint_epoch_index(name),
        "log_file": str(path),
    }
    row["epoch_number"] = None if row["epoch_index"] is None else row["epoch_index"] + 1
    row.update(metrics)
    return row


def metric_key(metric_type, iou_text, area_text, max_dets):
    area_text = area_text.strip()
    compact_area = area_text.replace("-", "_").replace(" ", "_")

    if metric_type == "AP":
        if area_text == "all" and max_dets == 100:
            if iou_text == "0.50:0.95":
                return "AP"
            if iou_text == "0.50":
                return "AP50"
            if iou_text == "0.75":
                return "AP75"
        if iou_text == "0.50:0.95" and max_dets == 100 and area_text != "all":
            return f"AP_{compact_area}"

    if metric_type == "AR":
        if area_text == "all" and iou_text == "0.50:0.95":
            if max_dets == 1:
                return "AR_1"
            if max_dets == 10:
                return "AR_10"
            if max_dets == 100:
                return "AR_100"
        if iou_text == "0.50:0.95" and max_dets == 100 and area_text != "all":
            return f"AR_{compact_area}"
        if area_text == "all" and max_dets == 100:
            if iou_text == "0.50":
                return "AR50"
            if iou_text == "0.75":
                return "AR75"

    return None


def sort_key(row):
    epoch_index = row["epoch_index"]
    return 10**9 if epoch_index is None else epoch_index


def write_csv(rows, path):
    metric_fields = []
    for key in DEFAULT_METRIC_KEYS:
        if any(key in row for row in rows):
            metric_fields.append(key)

    discovered = []
    for row in rows:
        for key in row:
            if key.startswith(("AP_", "AR_", "AR50", "AR75")) and key not in metric_fields:
                discovered.append(key)

    for key in sorted(set(discovered), key=metric_sort_key):
        metric_fields.append(key)

    fields = ["checkpoint", "epoch_index", "epoch_number", "AP", "AP50", "AP75"]
    fields += [key for key in metric_fields if key not in fields]
    fields += ["log_file"]

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def metric_sort_key(key):
    order = {
        "AP_vt": 10,
        "AP_t": 11,
        "AP_s": 12,
        "AP_m": 13,
        "AP_small": 14,
        "AP_medium": 15,
        "AP_large": 16,
        "AR_vt": 30,
        "AR_t": 31,
        "AR_s": 32,
        "AR_m": 33,
        "AR_small": 34,
        "AR_medium": 35,
        "AR_large": 36,
        "AR50": 50,
        "AR75": 51,
    }
    return (order.get(key, 100), key)


def write_summary(rows, path):
    best = max(rows, key=lambda row: row["AP"])
    last = next((row for row in rows if row["checkpoint"] == "last"), rows[-1])
    ap_scale_keys = [
        key for key in rows[0].keys()
        if key.startswith("AP_") and key not in {"AP_50", "AP_75"}
    ]
    lines = [
        "# Corrected RT-DETRv2 VisDrone10 Evaluation",
        "",
        "- source: re-evaluated checkpoints with corrected VisDrone category mapping",
        f"- evaluated_checkpoints: {len(rows)}",
        f"- best_checkpoint: {best['checkpoint']}",
        f"- best_epoch_index: {best['epoch_index']}",
        f"- best_epoch_number: {best['epoch_number']}",
        f"- best_AP: {best['AP']:.6f}",
        f"- best_AP50: {best['AP50']:.6f}",
        f"- best_AP75: {best['AP75']:.6f}",
        f"- best_AR_100: {best['AR_100']:.6f}",
        f"- last_AP: {last['AP']:.6f}",
        f"- last_AP50: {last['AP50']:.6f}",
        f"- last_AR_100: {last['AR_100']:.6f}",
        "",
    ]
    for key in sorted(ap_scale_keys, key=metric_sort_key):
        if key in best:
            lines.insert(-1, f"- best_{key}: {best[key]:.6f}")
    lines.append("Metrics are parsed from COCO-style evaluator output. Area-range labels follow the evaluator configuration.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_plot(rows, path):
    import matplotlib.pyplot as plt

    plotted = [row for row in rows if row["epoch_number"] is not None and row["epoch_number"] > 0]
    epochs = [row["epoch_number"] for row in plotted]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=160)

    axes[0].plot(epochs, [row["AP"] for row in plotted], marker="o", label="AP")
    axes[0].plot(epochs, [row["AP50"] for row in plotted], marker="o", label="AP50")
    axes[0].plot(epochs, [row["AP75"] for row in plotted], marker="o", label="AP75")
    axes[0].set_title("Corrected COCO AP")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    ap_area_keys = sorted(
        [key for key in plotted[0] if key.startswith("AP_")],
        key=metric_sort_key,
    )
    for key in ap_area_keys:
        axes[1].plot(epochs, [row[key] for row in plotted], marker="o", label=key)
    axes[1].set_title("Corrected AP by Object Scale")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for path in sorted(args.log_dir.glob("*.log")):
        rows.append(parse_log(path))

    if not rows:
        raise SystemExit(f"No .log files found in {args.log_dir}")

    rows.sort(key=sort_key)
    write_csv(rows, args.out_dir / "metrics.csv")
    write_summary(rows, args.out_dir / "summary.md")
    try:
        write_plot(rows, args.out_dir / "corrected_eval_curves.png")
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        print("matplotlib is not installed; skipped corrected_eval_curves.png")
    print(f"evaluated checkpoints: {len(rows)}")
    print(f"wrote: {args.out_dir}")


if __name__ == "__main__":
    main()
